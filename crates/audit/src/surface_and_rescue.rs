//! Unified 3D `HSE`/`SAP`/`PROPKA-lite` Surface Audit & `PROSS`/`SERp` Construct Rescue Engine
//! (`pvault_query::service::audit::surface_and_rescue`).

use super::dto::ChainSurfaceAuditDto;
use super::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, ProtectedCoreAnchor, SignalPeptideOverride,
    SolubleCoreCropDto, compute_soluble_core_crop_ignoring_tm_with_sp,
    compute_soluble_core_crop_with_anchors_and_sp,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, Construct, FrameMask, FrameMaskRef, ModelAtom,
    PolypeptideSlice, Residue,
};
use pvault_query::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

/// Request descriptor for [`VaultService::evaluate_construct_rescue_report_for_intent`].
pub struct ClusterRescueEvalSpec<'a> {
    pub cluster_id: ClusterId,
    pub construct_residues: &'a [Residue],
    pub intent: ConstructCompartmentIntent,
    pub clade_profile: &'a CladeConservationProfile,
    pub hoisted: &'a HoistedClusterEpistasisTable,
    pub max_mutations: usize,
    pub max_patches: usize,
}

/// Request descriptor for [`VaultService::evaluate_cluster_3d_surface_and_rescue`].
pub struct Cluster3dConstructEvalRequest<'a> {
    pub cluster_id: ClusterId,
    pub construct_residues: &'a [Residue],
    pub intent: ConstructCompartmentIntent,
    pub rescue_spec: Option<(
        &'a CladeConservationProfile,
        &'a HoistedClusterEpistasisTable,
        usize,
        usize,
    )>,
}

/// Unified single-pass 3D surface, cofactor, and optional PROSS/SERp rescue bundle (`INV-AUDIT-PARITY-3`).
pub struct PreparedCluster3dConstructAudit {
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<CentroidCol0>,
    pub surface_audit: Option<ChainSurfaceAuditDto>,
    pub construct_rescue: Option<ConstructRescueReportDto>,
    pub soluble_core_crop: SolubleCoreCropDto,
}

/// Minimum effective MSA depth (`Neff >= 5.0`) required for general evolutionary conservation,
/// twilight-zone clade validation, and Goldschmidt et al. (2007) `SERp` patch conservation
/// (`DeepCladeEvidence`, `INV-W4A-7`).
pub(crate) const CLADE_MIN_NEFF: f32 = 5.0;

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
/// `SERp` across `surface_and_rescue.rs` and `composite_3d.rs` (`P1-2`).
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

/// Cohesive borrowed MSA clade-conservation context projected onto 3D atom space for gating
/// geometry-only (`Geometry3d`) metal cliques (`INV-A2-4`).
#[derive(Copy, Clone)]
pub(crate) struct MsaAtomConservationCtx<'a> {
    pub(crate) clade_profile: &'a CladeConservationProfile,
    pub(crate) aligned_query_cols: &'a [Option<CentroidCol0>],
}

/// Cohesive parameter descriptor for [`crate::AuditSvc::compute_chain_3d_surface_and_contacts_with_input`].
#[derive(Copy, Clone)]
pub(crate) struct Chain3dSurfaceEvalInput<'a> {
    pub(crate) precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) spine_core: &'a PrecomputedChainSpineCore,
    pub(crate) active_crop: &'a SolubleCoreCropDto,
    pub(crate) quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    pub(crate) interchain_disulfide_mask: FrameMaskRef<'a, Construct>,
    pub(crate) msa_conservation: Option<MsaAtomConservationCtx<'a>>,
    pub(crate) cleavage_opts: CleavageEvalOptions,
}

/// Projects clade conditional non-gap `{Cys, His}` frequencies onto `0..atoms_len` for statistically
/// powered columns (`non_gap_count >= 5`, `occupancy >= 0.50`, `M_eff = neff * occupancy >= 10.0`),
/// emitting `f32::NAN` (abstain) on unmapped or low-power columns (`INV-A2-4`).
///
/// Allocates nothing when `neff < 20.0` or when `seq_for_audit` contains zero cysteines.
pub(crate) fn project_msa_cys_his_freq_to_atoms(
    msa: MsaAtomConservationCtx<'_>,
    proj: &AtomConstructProjection,
    seq_for_audit: &[Residue],
    atoms_len: usize,
) -> Option<Vec<f32>> {
    let neff = msa.clade_profile.neff;
    if !neff.is_finite()
        || neff < pvault_3d::hse::MSA_METAL_CONSERVATION_MIN_NEFF
        || !seq_for_audit.contains(&Residue::C)
    {
        return None;
    }
    let mut freqs = vec![f32::NAN; atoms_len];
    let c_idx = Residue::C.as_usize();
    let h_idx = Residue::H.as_usize();
    for a_idx in 0..atoms_len.min(seq_for_audit.len()) {
        if !matches!(seq_for_audit[a_idx], Residue::C | Residue::H) {
            continue;
        }
        let Some(q_idx) = proj.atom_to_construct_usize(a_idx) else {
            continue;
        };
        let Some(c0) = msa.aligned_query_cols.get(q_idx).copied().flatten() else {
            continue;
        };
        let Some(col) = msa.clade_profile.columns.get(c0.as_usize()) else {
            continue;
        };
        let m_eff = neff * col.occupancy;
        if col.non_gap_count >= pvault_query::reader::MIN_VIOLATION_NON_GAP_COUNT
            && col.occupancy >= pvault_3d::hse::MSA_METAL_CONSERVATION_MIN_COL_OCC
            && m_eff >= pvault_3d::hse::MSA_METAL_CONSERVATION_MIN_COL_MEFF
        {
            freqs[a_idx] = (col.aa_frequencies[c_idx] + col.aa_frequencies[h_idx]).clamp(0.0, 1.0);
        }
    }
    Some(freqs)
}

#[derive(Default)]
pub(crate) struct Chain3dSurfaceAndContacts {
    pub(crate) surface_audit: Option<ChainSurfaceAuditDto>,
    pub(crate) domain_completeness: crate::chain_eval::DomainCompleteness,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) cropped_non_titratable_cys_masked: u16,
    pub(crate) raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    pub(crate) raw_tail_buried_free_cysteines_count: u16,
    /// Untruncated eval-frame 1-based `Cys` coordinates classified as `DisulfideBridged` or
    /// `MetalCoordinated` in `per_res` (`INV-1.3`, `INV-COF-REDOX-RECONCILE-4`).
    pub(crate) redox_occupied_cys_1based: Vec<pvault_core::types::ConstructPos1>,
    pub(crate) cached_active_hse: Option<Vec<pvault_3d::ResidueSpatialHotspot>>,
    pub(crate) construct_topo_mask: FrameMask<Construct>,
    pub(crate) atom_topo_mask: FrameMask<ModelAtom>,
    pub(crate) projection: Option<AtomConstructProjection>,
}

/// Maximum cross-knuckle $d^2(\mathbf{C}_\beta, \mathbf{C}_\beta)$ (`11.50^2 = 132.25 Å^2`) for Stage-2
/// 3D corroboration of apo-relaxed multi-knuckle `{Cys, His}` metal clusters (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
const APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ: f32 = 11.50 * 11.50;
/// Maximum pairwise $d^2(\mathbf{C}_\beta, \mathbf{C}_\beta)$ (`22.0^2 = 484.0 Å^2`) across a 4-ligand
/// mononuclear/cubane tetrad or cross-braced RING finger (`ring_finger_c3hc4`), rejecting unfolded linear rods.
const APO_METAL_TETRAD_MAX_PAIRWISE_CB_SQ: f32 = 22.0 * 22.0;
/// Maximum normalized tetrahedral edge-length variance ($\sum (`d_e` - \bar{d})^2 / \bar{d}^2$) for 4-ligand tetrads.
const APO_METAL_TETRAD_MAX_CB_VARIANCE: f32 = 0.75;
/// Maximum pairwise $d^2(\mathbf{C}_\beta, \mathbf{C}_\beta)$ (`13.50^2 = 182.25 Å^2`) across 3-ligand
/// Radical-SAM `[4Fe-4S]` cubane ligands (`radical_sam_cxxxcyyc`).
const APO_METAL_MONONUCLEAR3_MAX_CB_SQ: f32 = 13.50 * 13.50;

/// Parallel full-length AFDB/predicted 3D disorder authority track populated strictly when the
/// primary template is experimental (`is_experimental() == true`) and a homologous (`>= 85%` id,
/// `>= 50%` coverage, `PredictedPlddt`) model exists in `.p3d` (`INV-3D-DUAL-TRACK-DISORDER-2`).
#[derive(Clone)]
pub(crate) struct AfdbDisorderTrack {
    pub(crate) p3d: std::sync::Arc<PrecomputedCluster3d>,
    pub(crate) projection: AtomConstructProjection,
}

/// Cohesive parameter descriptor for dual-track primary + parallel AFDB disorder template
/// resolution shared between `audit_construct` and `evaluate_cluster_3d_surface_and_rescue`
/// (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-3D-DUAL-TRACK-DISORDER-2`, `INV-AUDIT-PARITY-3`).
pub(crate) struct DualTrackTemplateResolveSpec<'a> {
    pub(crate) header: &'a str,
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) target_cid: Option<ClusterId>,
    pub(crate) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(crate) structural_hits: &'a [pvault_storage::p3d::P3dStructuralSearchHitDto],
}

/// Dual-track 3D resolution output separating the primary experimental-preferred structural
/// template from the optional parallel AFDB pLDDT disorder authority track.
pub(crate) struct ResolvedDualTrackTemplates {
    pub(crate) primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
}

/// Cohesive parameter bundle for [`PrecomputedChainSpineCore::build_with_spec`].
pub(crate) struct SpineCoreBuildSpec<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) curated_stored_tm_helices: Option<u8>,
    pub(crate) propagated_metal_cys_construct_indices: &'a [usize],
    pub(crate) vetted_cofactor_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    pub(crate) vetted_primary_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<'a>,
    pub(crate) direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
}

#[derive(Clone)]
pub(crate) struct PrecomputedChainSpineCore {
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) curated_stored_tm_helices: Option<u8>,
    pub(crate) projection: Option<AtomConstructProjection>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) owned_atom_seq: Option<Vec<Residue>>,
    pub(crate) motif_metal_ligand_mask: Vec<bool>,
    pub(crate) motif_binuclear_ligand_mask: Vec<bool>,
    pub(crate) refuted_3d_metal_spans: Vec<(&'static str, [u16; 2])>,
    pub(crate) verified_3d_hx3h_spans: Vec<[u16; 2]>,
    pub(crate) anchors: Vec<ProtectedCoreAnchor>,
    pub(crate) soluble_core_crop: SolubleCoreCropDto,
    pub(crate) tm_refuted: bool,
}

struct SpineMetalDisulfidePrep {
    motif_metal_ligand_mask: Vec<bool>,
    motif_binuclear_ligand_mask: Vec<bool>,
    refuted_3d_metal_spans: Vec<(&'static str, [u16; 2])>,
    verified_3d_hx3h_spans: Vec<[u16; 2]>,
    anchors: Vec<ProtectedCoreAnchor>,
}

fn apply_propagated_metal_cys_to_masks(
    proj: &AtomConstructProjection,
    propagated_metal_cys_construct_indices: &[usize],
    seq_len_u16: u16,
    motif_metal_ligand_mask: &mut [bool],
    motif_binuclear_ligand_mask: &mut [bool],
    anchors: &mut Vec<ProtectedCoreAnchor>,
) {
    if propagated_metal_cys_construct_indices.is_empty() {
        return;
    }
    let mark_binuclear = propagated_metal_cys_construct_indices.len() >= 4;
    let mut prop_q_positions_1b: Vec<u16> =
        Vec::with_capacity(propagated_metal_cys_construct_indices.len());
    for &q_idx in propagated_metal_cys_construct_indices {
        if let Some(a_idx) = proj.construct_to_atom_usize(q_idx) {
            if let Some(slot) = motif_metal_ligand_mask.get_mut(a_idx) {
                *slot = true;
            }
            if mark_binuclear && let Some(slot) = motif_binuclear_ligand_mask.get_mut(a_idx) {
                *slot = true;
            }
        }
        if let Ok(q1) = u16::try_from(q_idx + 1) {
            prop_q_positions_1b.push(q1);
        }
    }
    for [s1, e1] in pvault_3d::partition_metal_positions_into_knuckle_spans(&prop_q_positions_1b) {
        anchors.push(ProtectedCoreAnchor::metal_cluster(s1, e1, seq_len_u16));
    }
}

struct SpineMetalDisulfideInput<'a> {
    p3d_ctx: &'a PrecomputedCluster3d,
    construct_residues: &'a [Residue],
    seq_for_audit: &'a [Residue],
    metal_spans: &'a [pvault_core::prosite::StructuralMetalMotifSpan],
    proj: &'a AtomConstructProjection,
    seq_len_u16: u16,
    propagated_metal_cys_construct_indices: &'a [usize],
    vetted_primary_atom_contacts: crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<'a>,
    direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
}

struct Cluster3dRescueArgs<'a> {
    req: &'a Cluster3dConstructEvalRequest<'a>,
    construct_slice: PolypeptideSlice<'a>,
    p3d_ctx: &'a PrecomputedCluster3d,
    spine_core: &'a PrecomputedChainSpineCore,
    surf_ctx: &'a Chain3dSurfaceAndContacts,
    soluble_core_crop: &'a SolubleCoreCropDto,
    cc_mask: &'a [bool],
    cofactor_pocket_mask: &'a [bool],
}

fn detect_spine_sg_disulfides_and_corroborate_apo_metals(
    inp: &SpineMetalDisulfideInput<'_>,
    apo_mode: pvault_3d::hse::ApoMetalTrilaterationMode,
    prep: &mut SpineMetalDisulfidePrep,
) {
    let atoms0 = &inp.p3d_ctx.atoms0;
    let gap_runs = inp.p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let refutation_only =
        apo_mode == pvault_3d::hse::ApoMetalTrilaterationMode::DisabledExperimentalHolo;
    // Step 2 (`INV-A2-1`): Chain-wide oxidized covalent SG-SG disulfide mask (excluding verified
    // PV3DCOF1 holo ligands, respecting `native_residues`) guards 1D apo metal motif corroboration
    // against stealing interleaved cross-partner disulfides (e.g. EGF/TNFR ladders).
    let native_res = (!inp.proj.is_identity).then_some(inp.p3d_ctx.active_3d_residues());
    let sg_disulfide_cys_mask = pvault_3d::hse::detect_covalent_sg_disulfide_cys_mask(
        &pvault_3d::HseSapInput {
            residues: Some(inp.seq_for_audit),
            polymer_gap_runs: gap_runs,
            chi_frame: Some(&inp.p3d_ctx.resolved_3d.ensemble.state0),
            native_residues: native_res,
            apo_metal_trilateration_mode: apo_mode,
            ..pvault_3d::HseSapInput::new(atoms0)
        },
        Some(&prep.motif_metal_ligand_mask),
    );
    corroborate_3d_apo_metal_spans(
        inp.construct_residues,
        inp.metal_spans,
        inp.proj,
        atoms0,
        inp.seq_len_u16,
        refutation_only,
        &mut ApoMetalCorroborationOut {
            sg_disulfide_cys_mask: &sg_disulfide_cys_mask,
            motif_metal_ligand_mask: &mut prep.motif_metal_ligand_mask,
            motif_binuclear_ligand_mask: &mut prep.motif_binuclear_ligand_mask,
            refuted_3d_metal_spans: &mut prep.refuted_3d_metal_spans,
            anchors: &mut prep.anchors,
        },
    );
    if !refutation_only {
        let is_exp_non_metal = inp
            .p3d_ctx
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental);
        corroborate_3d_hx3h_metal_spans(
            inp.construct_residues,
            inp.seq_for_audit,
            inp.proj,
            (atoms0, gap_runs),
            inp.seq_len_u16,
            is_exp_non_metal,
            &mut Hx3hCorroborationOut {
                sg_disulfide_cys_mask: &sg_disulfide_cys_mask,
                motif_metal_ligand_mask: &mut prep.motif_metal_ligand_mask,
                verified_3d_hx3h_spans: &mut prep.verified_3d_hx3h_spans,
                anchors: &mut prep.anchors,
            },
        );
    }
}

fn collect_3d_spine_metal_and_disulfide_masks(
    inp: &SpineMetalDisulfideInput<'_>,
) -> SpineMetalDisulfidePrep {
    let atoms0 = &inp.p3d_ctx.atoms0;
    let mut prep = SpineMetalDisulfidePrep {
        motif_metal_ligand_mask: vec![false; atoms0.len()],
        motif_binuclear_ligand_mask: vec![false; atoms0.len()],
        refuted_3d_metal_spans: Vec::new(),
        verified_3d_hx3h_spans: Vec::new(),
        anchors: Vec::with_capacity(inp.metal_spans.len() + 4),
    };

    // Step 1 (`INV-A2-1`, `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`, `INV-COF-SSOT-1`):
    // Verified PV3DCOF1 PDB holo metal ligands (direct `primary_3d` via `VettedPrimaryAtomContacts`
    // and propagated `pdb100` templates) take strict precedence BEFORE covalent disulfide pairing
    // (`sg_disulfide_cys_mask`) and apo motif corroboration.
    corroborate_3d_holo_cofactor_metal_masks(
        &DirectHoloMetalCorroborationInput {
            p3d_ctx: inp.p3d_ctx,
            seq_for_audit: inp.seq_for_audit,
            proj: inp.proj,
            seq_len_u16: inp.seq_len_u16,
            vetted_primary_atom_contacts: inp.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: inp.direct_primary_verified_cofactors,
        },
        &mut HoloCofactorCorroborationOut {
            motif_metal_ligand_mask: &mut prep.motif_metal_ligand_mask,
            motif_binuclear_ligand_mask: &mut prep.motif_binuclear_ligand_mask,
            anchors: &mut prep.anchors,
        },
    );
    apply_propagated_metal_cys_to_masks(
        inp.proj,
        inp.propagated_metal_cys_construct_indices,
        inp.seq_len_u16,
        &mut prep.motif_metal_ligand_mask,
        &mut prep.motif_binuclear_ligand_mask,
        &mut prep.anchors,
    );
    let apo_mode = pvault_3d::hse::ApoMetalTrilaterationMode::from_experimental_and_cofactors(
        inp.p3d_ctx
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental),
        &inp.p3d_ctx.resolved_3d.bound_cofactors,
    );
    detect_spine_sg_disulfides_and_corroborate_apo_metals(inp, apo_mode, &mut prep);
    append_3d_holo_metal_and_disulfide_anchors(
        inp.p3d_ctx,
        inp.seq_for_audit,
        (
            &prep.motif_metal_ligand_mask,
            &prep.motif_binuclear_ligand_mask,
        ),
        inp.proj,
        inp.seq_len_u16,
        apo_mode,
        &mut prep.anchors,
    );
    prep
}

impl PrecomputedChainSpineCore {
    /// Returns the active [`crate::crop_3d::DisorderTemplateTrack`] for 3D disorder refutation,
    /// Type-I intracellular fold checks, `Confirmed3d` disorder synthesis, and 4-layer terminal IDR
    /// cropping (`INV-3D-DUAL-TRACK-DISORDER-2`, `INV-3D-DUAL-TRACK-COFACTOR-PROJECTION-3`).
    ///
    /// Prefers `afdb_disorder_track` when populated (carrying primary experimental template
    /// reference for cross-frame cofactor protection and reconciled `GlobularFoldAuthority`),
    /// falling back cleanly to `(primary, self.projection)` when absent.
    #[must_use]
    pub(crate) fn disorder_track<'a>(
        &'a self,
        primary: Option<&'a PrecomputedCluster3d>,
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    ) -> Option<super::crop_3d::DisorderTemplateTrack<'a>> {
        if let Some(ref track) = self.afdb_disorder_track {
            let primary_for_reconcile = primary
                .zip(self.projection.as_ref())
                .map(|(p3d_ctx, proj)| super::crop_3d::PrimaryCofactorRef { p3d_ctx, proj });
            return Some(super::crop_3d::DisorderTemplateTrack {
                disorder_p3d: track.p3d.as_ref(),
                disorder_proj: &track.projection,
                primary_for_reconcile,
                vetted_cofactor_contacts,
            });
        }
        let (p3d_ctx, proj) = primary.zip(self.projection.as_ref())?;
        Some(
            super::crop_3d::DisorderTemplateTrack::single_track(p3d_ctx, proj)
                .with_vetted_cofactors(vetted_cofactor_contacts),
        )
    }

    pub(crate) fn empty_short_circuit() -> Self {
        Self {
            sp_override: SignalPeptideOverride::Predicted,
            curated_stored_tm_helices: None,
            projection: None,
            afdb_disorder_track: None,
            owned_atom_seq: None,
            motif_metal_ligand_mask: Vec::new(),
            motif_binuclear_ligand_mask: Vec::new(),
            refuted_3d_metal_spans: Vec::new(),
            verified_3d_hx3h_spans: Vec::new(),
            anchors: Vec::new(),
            soluble_core_crop: pvault_core::biophysics::compute_soluble_core_crop(
                PolypeptideSlice::full_length(&[]),
            ),
            tm_refuted: false,
        }
    }

    pub(crate) fn build(
        construct_slice: PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
    ) -> Self {
        Self::build_with_sp(
            construct_slice,
            pre_resolved_3d,
            SignalPeptideOverride::Predicted,
            None,
        )
    }

    fn build_without_3d(
        construct_slice: PolypeptideSlice<'_>,
        metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
        seq_len_u16: u16,
        sp_override: SignalPeptideOverride,
        curated_stored_tm_helices: Option<u8>,
    ) -> Self {
        let anchors: Vec<ProtectedCoreAnchor> = metal_spans
            .iter()
            .map(|s| ProtectedCoreAnchor::metal_cluster(s.start_pos, s.end_pos, seq_len_u16))
            .collect();
        let soluble_core_crop =
            compute_soluble_core_crop_with_anchors_and_sp(construct_slice, &anchors, sp_override);
        Self {
            sp_override,
            curated_stored_tm_helices,
            projection: None,
            afdb_disorder_track: None,
            owned_atom_seq: None,
            motif_metal_ligand_mask: Vec::new(),
            motif_binuclear_ligand_mask: Vec::new(),
            refuted_3d_metal_spans: Vec::new(),
            verified_3d_hx3h_spans: Vec::new(),
            anchors,
            soluble_core_crop,
            tm_refuted: false,
        }
    }

    pub(crate) fn build_with_sp(
        construct_slice: PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        sp_override: SignalPeptideOverride,
        curated_stored_tm_helices: Option<u8>,
    ) -> Self {
        Self::build_with_sp_and_propagated_metal(
            construct_slice,
            pre_resolved_3d,
            sp_override,
            curated_stored_tm_helices,
            &[],
        )
    }

    pub(crate) fn build_with_sp_and_propagated_metal(
        construct_slice: PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        sp_override: SignalPeptideOverride,
        curated_stored_tm_helices: Option<u8>,
        propagated_metal_cys_construct_indices: &[usize],
    ) -> Self {
        let direct_holo = pre_resolved_3d.map(|p3d_ctx| {
            crate::chain_eval::holo_propagate::validate_holo_chain_cofactors(
                p3d_ctx,
                construct_slice.residues(),
                false,
            )
        });
        Self::build_with_spec(SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d,
            afdb_disorder_track: None,
            sp_override,
            curated_stored_tm_helices,
            propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts: direct_holo.as_ref().map_or(
                crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
                |h| h.vetted_construct_contacts.as_ref(),
            ),
            vetted_primary_atom_contacts: direct_holo.as_ref().map_or(
                crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
                |h| h.vetted_primary_atom_contacts.as_ref(),
            ),
            direct_primary_verified_cofactors: direct_holo
                .as_ref()
                .map_or(&[][..], |h| h.direct_primary_verified_cofactors.as_slice()),
        })
    }

    pub(crate) fn build_with_spec(spec: SpineCoreBuildSpec<'_>) -> Self {
        let SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d,
            afdb_disorder_track,
            sp_override,
            curated_stored_tm_helices,
            propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts,
            vetted_primary_atom_contacts,
            direct_primary_verified_cofactors,
        } = spec;
        let construct_residues = construct_slice.residues();
        let seq_len_u16 = u16::try_from(construct_residues.len()).unwrap_or(u16::MAX);
        let metal_spans =
            pvault_core::prosite::extract_curated_structural_metal_clusters(construct_residues);
        let Some(p3d_ctx) = pre_resolved_3d else {
            return Self::build_without_3d(
                construct_slice,
                &metal_spans,
                seq_len_u16,
                sp_override,
                curated_stored_tm_helices,
            );
        };

        let atoms0 = &p3d_ctx.atoms0;
        let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
        let proj = AtomConstructProjection::build(p3d_ctx, construct_residues);
        let owned_atom_seq = (!proj.is_identity)
            .then(|| build_overlaid_atom_residues(p3d_ctx, &proj, construct_residues));
        let seq_for_audit = owned_atom_seq.as_deref().unwrap_or(construct_residues);

        let SpineMetalDisulfidePrep {
            motif_metal_ligand_mask,
            motif_binuclear_ligand_mask,
            refuted_3d_metal_spans,
            verified_3d_hx3h_spans,
            anchors,
        } = collect_3d_spine_metal_and_disulfide_masks(&SpineMetalDisulfideInput {
            p3d_ctx,
            construct_residues,
            seq_for_audit,
            metal_spans: &metal_spans,
            proj: &proj,
            seq_len_u16,
            propagated_metal_cys_construct_indices,
            vetted_primary_atom_contacts,
            direct_primary_verified_cofactors,
        });

        let (mut soluble_core_crop, tm_refuted) = build_spine_crop_with_3d_tm_guard(
            construct_slice,
            &anchors,
            (atoms0, gap_runs),
            &proj,
            sp_override,
        );
        let disorder_track = if let Some(ref afdb) = afdb_disorder_track {
            super::crop_3d::DisorderTemplateTrack {
                disorder_p3d: afdb.p3d.as_ref(),
                disorder_proj: &afdb.projection,
                primary_for_reconcile: Some(super::crop_3d::PrimaryCofactorRef {
                    p3d_ctx,
                    proj: &proj,
                }),
                vetted_cofactor_contacts,
            }
        } else {
            super::crop_3d::DisorderTemplateTrack::single_track(p3d_ctx, &proj)
                .with_vetted_cofactors(vetted_cofactor_contacts)
        };
        super::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            &mut soluble_core_crop,
            construct_residues.len(),
            disorder_track,
            &anchors,
            None,
        );
        Self {
            sp_override,
            curated_stored_tm_helices,
            projection: Some(proj),
            afdb_disorder_track,
            owned_atom_seq,
            motif_metal_ligand_mask,
            motif_binuclear_ligand_mask,
            refuted_3d_metal_spans,
            verified_3d_hx3h_spans,
            anchors,
            soluble_core_crop,
            tm_refuted,
        }
    }
}

pub(crate) struct Window3dMetalMasksAndSeq {
    pub(crate) owned_atom_seq: Option<Vec<Residue>>,
    pub(crate) motif_metal_ligand_mask: Vec<bool>,
    pub(crate) motif_binuclear_ligand_mask: Vec<bool>,
}

/// Cohesive input bundle for [`build_window_3d_metal_masks_and_atom_seq`] (`INV-COF-SSOT-1`).
pub(crate) struct Window3dMetalMasksInput<'a> {
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) win_residues: &'a [Residue],
    pub(crate) proj: &'a AtomConstructProjection,
    pub(crate) propagated_metal_cys_construct_indices: &'a [usize],
    pub(crate) vetted_primary_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<'a>,
    pub(crate) direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
}

/// Builds overlaid atom residues and 3D holo/apo/Hx3H metal masks directly from an already-aligned
/// [`AtomConstructProjection`], avoiding redundant DP alignment and discarded 1D/3D crop scans on
/// composite multi-domain chimera windows (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`, `INV-COF-SSOT-1`).
pub(crate) fn build_window_3d_metal_masks_and_atom_seq(
    inp: &Window3dMetalMasksInput<'_>,
) -> Window3dMetalMasksAndSeq {
    let seq_len_u16 = u16::try_from(inp.win_residues.len()).unwrap_or(u16::MAX);
    let metal_spans =
        pvault_core::prosite::extract_curated_structural_metal_clusters(inp.win_residues);
    let owned_atom_seq = (!inp.proj.is_identity)
        .then(|| build_overlaid_atom_residues(inp.p3d_ctx, inp.proj, inp.win_residues));
    let seq_for_audit = owned_atom_seq.as_deref().unwrap_or(inp.win_residues);
    let prep = collect_3d_spine_metal_and_disulfide_masks(&SpineMetalDisulfideInput {
        p3d_ctx: inp.p3d_ctx,
        construct_residues: inp.win_residues,
        seq_for_audit,
        metal_spans: &metal_spans,
        proj: inp.proj,
        seq_len_u16,
        propagated_metal_cys_construct_indices: inp.propagated_metal_cys_construct_indices,
        vetted_primary_atom_contacts: inp.vetted_primary_atom_contacts,
        direct_primary_verified_cofactors: inp.direct_primary_verified_cofactors,
    });
    Window3dMetalMasksAndSeq {
        owned_atom_seq,
        motif_metal_ligand_mask: prep.motif_metal_ligand_mask,
        motif_binuclear_ligand_mask: prep.motif_binuclear_ligand_mask,
    }
}

fn build_overlaid_atom_residues(
    p3d_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_residues: &[Residue],
) -> Vec<Residue> {
    let active_full = p3d_ctx.active_3d_residues();
    let mut overlaid = active_full[..p3d_ctx.atoms0.len().min(active_full.len())].to_vec();
    for (a_idx, &opt_q) in proj.atom_to_construct.iter().enumerate() {
        if let Some(q0) = opt_q
            && let (Some(dst), Some(&src)) = (
                overlaid.get_mut(a_idx),
                construct_residues.get(q0.as_usize()),
            )
        {
            *dst = src;
        }
    }
    overlaid
}

pub(super) fn single_non_signal_tm_span(crop: &SolubleCoreCropDto) -> Option<[u16; 2]> {
    let mut found: Option<[u16; 2]> = None;
    for s in &crop.topology_spans {
        match s.kind {
            pvault_core::biophysics::TopologySpanKind::SignalPeptide => return None,
            pvault_core::biophysics::TopologySpanKind::TransmembraneHelix => {
                if found.is_some() {
                    return None;
                }
                found = Some([s.span.start_1based(), s.span.end_1based()]);
            }
            pvault_core::biophysics::TopologySpanKind::CoiledCoil
            | pvault_core::biophysics::TopologySpanKind::LowComplexityIdr => {}
        }
    }
    found
}

#[expect(
    clippy::cast_precision_loss,
    reason = "19-aa TM span atom count fits exactly in f32 mantissa"
)]
pub(super) fn is_single_internal_tm_buried_in_globular_3d(
    seq_len: usize,
    tm_span_1based: [u16; 2],
    (atoms, gap_runs): (
        &[pvault_3d::nerf::BackboneResidueAtoms],
        &[pvault_3d::PolymerGapRun],
    ),
    proj: &AtomConstructProjection,
) -> bool {
    let [tm_s, tm_e] = tm_span_1based;
    if tm_s <= 35 || usize::from(tm_e).saturating_add(15) >= seq_len || atoms.len() < 40 {
        return false;
    }
    let span_len = usize::from(tm_e.saturating_sub(tm_s)) + 1;
    let mut mapped_atoms = Vec::with_capacity(span_len);
    for pos_1b in tm_s..=tm_e {
        if let Some(a_idx) = proj.construct_to_atom_usize(usize::from(pos_1b.saturating_sub(1)))
            && a_idx < atoms.len()
        {
            mapped_atoms.push(a_idx);
        }
    }
    if mapped_atoms.len() * 10 < span_len * 7 {
        return false;
    }
    let mut total_neighbors = 0usize;
    for &a_i in &mapped_atoms {
        let ca_i = atoms[a_i].ca;
        for (a_j, atom_j) in atoms.iter().enumerate() {
            if pvault_core::types::polymer_sep_slice(gap_runs, a_i.min(a_j), a_i.max(a_j)) <= 2 {
                continue;
            }
            let dx = atom_j.ca[0] - ca_i[0];
            let dy = atom_j.ca[1] - ca_i[1];
            let dz = atom_j.ca[2] - ca_i[2];
            if dx * dx + dy * dy + dz * dz <= 100.0 {
                total_neighbors += 1;
            }
        }
    }
    (total_neighbors as f32) / (mapped_atoms.len() as f32) >= 14.0
}

pub(crate) fn build_spine_crop_with_3d_tm_guard(
    construct_slice: PolypeptideSlice<'_>,
    anchors: &[ProtectedCoreAnchor],
    atoms_and_gaps: (
        &[pvault_3d::nerf::BackboneResidueAtoms],
        &[pvault_3d::PolymerGapRun],
    ),
    proj: &AtomConstructProjection,
    sp_override: SignalPeptideOverride,
) -> (SolubleCoreCropDto, bool) {
    let construct_residues = construct_slice.residues();
    let crop = compute_soluble_core_crop_with_anchors_and_sp(construct_slice, anchors, sp_override);
    // Strong canonical Hessa TM helices (ΔG_app <= -2.50 kcal/mol, peak_score >= 2.50) are never
    // refuted as buried globular soluble artifacts; only borderline single-TM candidates are checked.
    if let Some(tm_span) = single_non_signal_tm_span(&crop)
        && crop.primary_tm_peak_score().is_some_and(|s| s < 2.50)
        && is_single_internal_tm_buried_in_globular_3d(
            construct_residues.len(),
            tm_span,
            atoms_and_gaps,
            proj,
        )
    {
        return (
            compute_soluble_core_crop_ignoring_tm_with_sp(construct_slice, anchors, sp_override),
            true,
        );
    }
    (crop, false)
}

struct Hx3hCorroborationOut<'a> {
    sg_disulfide_cys_mask: &'a [bool],
    motif_metal_ligand_mask: &'a mut [bool],
    verified_3d_hx3h_spans: &'a mut Vec<[u16; 2]>,
    anchors: &'a mut Vec<ProtectedCoreAnchor>,
}

fn unmapped_atom_exclude_mask(
    proj: &AtomConstructProjection,
    atom_len: usize,
    construct_len: usize,
) -> Option<Vec<bool>> {
    (!proj.is_identity || construct_len < atom_len).then(|| {
        (0..atom_len)
            .map(|a| proj.atom_to_construct_usize(a).is_none())
            .collect()
    })
}

fn corroborate_3d_hx3h_metal_spans(
    construct_residues: &[Residue],
    seq_for_audit: &[Residue],
    proj: &AtomConstructProjection,
    (atoms0, gap_runs): (
        &[pvault_3d::nerf::BackboneResidueAtoms],
        &[pvault_3d::PolymerGapRun],
    ),
    seq_len_u16: u16,
    is_exp_non_metal: bool,
    out: &mut Hx3hCorroborationOut<'_>,
) {
    let unmapped_mask = unmapped_atom_exclude_mask(proj, atoms0.len(), construct_residues.len());
    for (q_h0, w) in construct_residues.windows(5).enumerate() {
        if w[0] != Residue::H || w[4] != Residue::H {
            continue;
        }
        let (Some(a_h0), Some(a_h4)) = (
            proj.construct_to_atom_usize(q_h0),
            proj.construct_to_atom_usize(q_h0 + 4),
        ) else {
            continue;
        };
        if a_h4 != a_h0 + 4 || a_h4 >= atoms0.len() {
            continue;
        }
        let Some(a_third) = pvault_3d::find_3d_third_metal_ligand_near_hx3h_with_gaps(
            atoms0,
            seq_for_audit,
            a_h0,
            unmapped_mask.as_deref(),
            gap_runs,
        ) else {
            continue;
        };
        if seq_for_audit.get(a_third).copied() == Some(Residue::C)
            && out
                .sg_disulfide_cys_mask
                .get(a_third)
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
        let (Ok(s_1b), Some(t_1b)) = (
            u16::try_from(q_h0 + 1),
            proj.atom_to_construct_usize(a_third)
                .and_then(|q| u16::try_from(q + 1).ok()),
        ) else {
            continue;
        };
        for a in [a_h0, a_h4, a_third] {
            if let Some(slot) = out.motif_metal_ligand_mask.get_mut(a) {
                *slot = true;
            }
        }
        let e_1b = s_1b.saturating_add(4);
        out.verified_3d_hx3h_spans.push([s_1b, e_1b]);
        let make_anchor = |s: u16, e: u16| {
            if is_exp_non_metal {
                ProtectedCoreAnchor::putative_pocket(s, e, seq_len_u16)
            } else {
                ProtectedCoreAnchor::metal_cluster(s, e, seq_len_u16)
            }
        };
        let anchor_s = s_1b.min(t_1b);
        let anchor_e = e_1b.max(t_1b);
        if anchor_e.saturating_sub(anchor_s) <= 25 {
            out.anchors.push(make_anchor(anchor_s, anchor_e));
        } else {
            out.anchors.push(make_anchor(s_1b, e_1b));
            out.anchors.push(make_anchor(t_1b, t_1b));
        }
    }
}

struct ApoMetalCorroborationOut<'a> {
    sg_disulfide_cys_mask: &'a [bool],
    motif_metal_ligand_mask: &'a mut [bool],
    motif_binuclear_ligand_mask: &'a mut [bool],
    refuted_3d_metal_spans: &'a mut Vec<(&'static str, [u16; 2])>,
    anchors: &'a mut Vec<ProtectedCoreAnchor>,
}

enum MetalSpan3dSelection {
    Corroborated(Vec<usize>),
    Refuted,
    UnmodeledFallback(Vec<usize>),
}

fn map_construct_positions_to_atoms(
    positions: &[u16],
    proj: &AtomConstructProjection,
    atoms_len: usize,
) -> Vec<(u16, usize)> {
    positions
        .iter()
        .filter_map(|&pos| {
            let a = proj.construct_to_atom_usize(usize::from(pos.saturating_sub(1)))?;
            (a < atoms_len).then_some((pos, a))
        })
        .collect()
}

fn valid_tetrad_cb_variance(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    tet: [usize; 4],
) -> Option<f32> {
    let cbs = tet.map(|a| pvault_3d::state3di::resolve_residue_cb(&atoms0[a]));
    let mut edges = [0.0f32; 6];
    let mut max_sq = 0.0f32;
    let mut k = 0usize;
    for u in 0..4 {
        for v in (u + 1)..4 {
            let dx = cbs[v][0] - cbs[u][0];
            let dy = cbs[v][1] - cbs[u][1];
            let dz = cbs[v][2] - cbs[u][2];
            let sq = dx * dx + dy * dy + dz * dz;
            max_sq = max_sq.max(sq);
            edges[k] = sq.sqrt();
            k += 1;
        }
    }
    if max_sq > APO_METAL_TETRAD_MAX_PAIRWISE_CB_SQ {
        return None;
    }
    let mean = edges.iter().sum::<f32>() / 6.0;
    if mean <= 1.0e-4 {
        return None;
    }
    let sq_dev: f32 = edges.iter().map(|&d| (d - mean) * (d - mean)).sum();
    let var = sq_dev / (mean * mean);
    (var <= APO_METAL_TETRAD_MAX_CB_VARIANCE).then_some(var)
}

fn max_pairwise_cb_dist_sq(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    mapped: &[usize],
) -> f32 {
    let mut max_sq = 0.0f32;
    for (i, &a) in mapped.iter().enumerate() {
        let cb_a = pvault_3d::state3di::resolve_residue_cb(&atoms0[a]);
        for &b in &mapped[(i + 1)..] {
            let cb_b = pvault_3d::state3di::resolve_residue_cb(&atoms0[b]);
            let dx = cb_b[0] - cb_a[0];
            let dy = cb_b[1] - cb_a[1];
            let dz = cb_b[2] - cb_a[2];
            max_sq = max_sq.max(dx * dx + dy * dy + dz * dz);
        }
    }
    max_sq
}

fn select_symmetric_tetrad_atoms(
    cand_n: &[(u16, usize)],
    cand_c: &[(u16, usize)],
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> MetalSpan3dSelection {
    let mut best: Option<(f32, usize, [usize; 4])> = None;
    for i1 in 0..cand_n.len() {
        for i2 in (i1 + 1)..cand_n.len() {
            let (p_n1, a_n1) = cand_n[i1];
            let (p_n2, a_n2) = cand_n[i2];
            if p_n2 < p_n1.saturating_add(2) {
                continue;
            }
            for j1 in 0..cand_c.len() {
                let (p_c1, a_c1) = cand_c[j1];
                if p_c1 < p_n2.saturating_add(2) {
                    continue;
                }
                for &(p_c2, a_c2) in &cand_c[(j1 + 1)..] {
                    if p_c2 < p_c1.saturating_add(2) {
                        continue;
                    }
                    if min_cross_knuckle_cb_dist_sq(atoms0, &[a_n1, a_n2], &[a_c1, a_c2])
                        > APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ
                    {
                        continue;
                    }
                    let Some(var) = valid_tetrad_cb_variance(atoms0, [a_n1, a_n2, a_c1, a_c2])
                    else {
                        continue;
                    };
                    let cx2c = usize::from(p_n2 - p_n1 == 3) + usize::from(p_c2 - p_c1 == 3);
                    let take = best.is_none_or(|(b_var, b_cx2c, _)| {
                        if (var - b_var).abs() <= 1.0e-5 {
                            cx2c > b_cx2c
                        } else {
                            var < b_var
                        }
                    });
                    if take {
                        best = Some((var, cx2c, [a_n1, a_n2, a_c1, a_c2]));
                    }
                }
            }
        }
    }
    best.map_or(MetalSpan3dSelection::Refuted, |(_, _, tet)| {
        MetalSpan3dSelection::Corroborated(tet.to_vec())
    })
}

fn select_nifq_tetrad_atoms(
    construct_residues: &[Residue],
    cand_n: &[(u16, usize)],
    cand_c: &[(u16, usize)],
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> Option<MetalSpan3dSelection> {
    let mut any_grammar = false;
    let mut best: Option<(f32, [usize; 4])> = None;
    for i1 in 0..cand_n.len() {
        for i2 in (i1 + 1)..cand_n.len() {
            for i3 in (i2 + 1)..cand_n.len() {
                let (n1, n2, n3) = (cand_n[i1], cand_n[i2], cand_n[i3]);
                if n2.0 < n1.0.saturating_add(2) || n3.0 < n2.0.saturating_add(2) {
                    continue;
                }
                for &c1 in cand_c {
                    if c1.0 < n3.0.saturating_add(2)
                        || !pvault_core::prosite::StructuralMetalMotifSpan::is_valid_nifq_tetrad(
                            construct_residues,
                            [n1.0, n2.0, n3.0, c1.0],
                        )
                    {
                        continue;
                    }
                    any_grammar = true;
                    if min_cross_knuckle_cb_dist_sq(atoms0, &[n1.1, n2.1, n3.1], &[c1.1])
                        > APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ
                    {
                        continue;
                    }
                    let Some(var) = valid_tetrad_cb_variance(atoms0, [n1.1, n2.1, n3.1, c1.1])
                    else {
                        continue;
                    };
                    if best.is_none_or(|(b_var, _)| var < b_var) {
                        best = Some((var, [n1.1, n2.1, n3.1, c1.1]));
                    }
                }
            }
        }
    }
    if let Some((_, tet)) = best {
        Some(MetalSpan3dSelection::Corroborated(tet.to_vec()))
    } else if any_grammar {
        Some(MetalSpan3dSelection::Refuted)
    } else {
        None
    }
}

fn select_phd_hexad_atoms(
    construct_residues: &[Residue],
    cand_n: &[(u16, usize)],
    cand_c: &[(u16, usize)],
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> Option<MetalSpan3dSelection> {
    let mut any_grammar = false;
    let mut best: Option<(f32, [usize; 6])> = None;
    for i1 in 0..cand_n.len() {
        for i2 in (i1 + 1)..cand_n.len() {
            let (n1, n2) = (cand_n[i1], cand_n[i2]);
            for j1 in 0..cand_c.len() {
                for j2 in (j1 + 1)..cand_c.len() {
                    for j3 in (j2 + 1)..cand_c.len() {
                        for &c6 in &cand_c[(j3 + 1)..] {
                            let (c3, c4, h5) = (cand_c[j1], cand_c[j2], cand_c[j3]);
                            if !pvault_core::prosite::StructuralMetalMotifSpan::is_valid_phd_hexad(
                                construct_residues,
                                [n1.0, n2.0, c3.0, c4.0, h5.0, c6.0],
                            ) {
                                continue;
                            }
                            any_grammar = true;
                            if min_cross_knuckle_cb_dist_sq(
                                atoms0,
                                &[n1.1, n2.1],
                                &[c3.1, c4.1, h5.1, c6.1],
                            ) > APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ
                            {
                                continue;
                            }
                            let Some(var) =
                                valid_tetrad_cb_variance(atoms0, [n1.1, n2.1, h5.1, c6.1])
                            else {
                                continue;
                            };
                            if best.is_none_or(|(b_var, _)| var < b_var) {
                                best = Some((var, [n1.1, n2.1, c3.1, c4.1, h5.1, c6.1]));
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some((_, hex)) = best {
        Some(MetalSpan3dSelection::Corroborated(hex.to_vec()))
    } else if any_grammar {
        Some(MetalSpan3dSelection::Refuted)
    } else {
        None
    }
}

fn select_span_3d_metal_atoms(
    construct_residues: &[Residue],
    span: &pvault_core::prosite::StructuralMetalMotifSpan,
    proj: &AtomConstructProjection,
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> MetalSpan3dSelection {
    use pvault_core::prosite::MetalClusterStoichiometry;

    let cand_n = map_construct_positions_to_atoms(&span.n_knuckle_candidates, proj, atoms0.len());
    let cand_c = map_construct_positions_to_atoms(&span.c_knuckle_candidates, proj, atoms0.len());

    match span.stoichiometry {
        MetalClusterStoichiometry::Mononuclear4Symmetric
            if cand_n.len() >= 2 && cand_c.len() >= 2 =>
        {
            return select_symmetric_tetrad_atoms(&cand_n, &cand_c, atoms0);
        }
        MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1
            if cand_n.len() >= 3 && !cand_c.is_empty() =>
        {
            if let Some(sel) =
                select_nifq_tetrad_atoms(construct_residues, &cand_n, &cand_c, atoms0)
            {
                return sel;
            }
        }
        MetalClusterStoichiometry::Binuclear8
            if span.motif_id == "phd_zinc_finger" && cand_n.len() >= 2 && cand_c.len() >= 4 =>
        {
            if let Some(sel) = select_phd_hexad_atoms(construct_residues, &cand_n, &cand_c, atoms0)
            {
                return sel;
            }
        }
        _ => {}
    }

    let mut def_n: Vec<usize> =
        map_construct_positions_to_atoms(&span.n_knuckle_ligands, proj, atoms0.len())
            .into_iter()
            .map(|(_, a)| a)
            .collect();
    let def_c: Vec<usize> =
        map_construct_positions_to_atoms(&span.c_knuckle_ligands, proj, atoms0.len())
            .into_iter()
            .map(|(_, a)| a)
            .collect();
    if !def_n.is_empty() && !def_c.is_empty() {
        let min_cb_sq = min_cross_knuckle_cb_dist_sq(atoms0, &def_n, &def_c);
        def_n.extend_from_slice(&def_c);
        let max_reach_sq = match span.stoichiometry {
            MetalClusterStoichiometry::Mononuclear3 => APO_METAL_MONONUCLEAR3_MAX_CB_SQ,
            MetalClusterStoichiometry::Mononuclear4Symmetric
            | MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1
            | MetalClusterStoichiometry::Binuclear8 => APO_METAL_TETRAD_MAX_PAIRWISE_CB_SQ,
        };
        if min_cb_sq <= APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ
            && max_pairwise_cb_dist_sq(atoms0, &def_n) <= max_reach_sq
        {
            MetalSpan3dSelection::Corroborated(def_n)
        } else {
            MetalSpan3dSelection::Refuted
        }
    } else {
        def_n.extend_from_slice(&def_c);
        MetalSpan3dSelection::UnmodeledFallback(def_n)
    }
}

fn any_atom_is_covalent_sg_disulfide(atoms: &[usize], sg_disulfide_cys_mask: &[bool]) -> bool {
    atoms
        .iter()
        .any(|&a| sg_disulfide_cys_mask.get(a).copied().unwrap_or(false))
}

fn corroborate_3d_apo_metal_spans(
    construct_residues: &[Residue],
    metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
    proj: &AtomConstructProjection,
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    seq_len_u16: u16,
    refutation_only: bool,
    out: &mut ApoMetalCorroborationOut<'_>,
) {
    for span in metal_spans {
        match select_span_3d_metal_atoms(construct_residues, span, proj, atoms0) {
            MetalSpan3dSelection::Corroborated(chosen_atoms) => {
                if any_atom_is_covalent_sg_disulfide(&chosen_atoms, out.sg_disulfide_cys_mask) {
                    out.refuted_3d_metal_spans
                        .push((span.motif_id, [span.start_pos, span.end_pos]));
                    continue;
                }
                if refutation_only {
                    continue;
                }
                let is_binuc = span.is_binuclear();
                for a in chosen_atoms {
                    if let Some(slot) = out.motif_metal_ligand_mask.get_mut(a) {
                        *slot = true;
                    }
                    if is_binuc && let Some(bslot) = out.motif_binuclear_ligand_mask.get_mut(a) {
                        *bslot = true;
                    }
                }
                out.anchors.push(ProtectedCoreAnchor::metal_cluster(
                    span.start_pos,
                    span.end_pos,
                    seq_len_u16,
                ));
            }
            MetalSpan3dSelection::Refuted => {
                out.refuted_3d_metal_spans
                    .push((span.motif_id, [span.start_pos, span.end_pos]));
            }
            MetalSpan3dSelection::UnmodeledFallback(mapped_partial) => {
                if any_atom_is_covalent_sg_disulfide(&mapped_partial, out.sg_disulfide_cys_mask) {
                    out.refuted_3d_metal_spans
                        .push((span.motif_id, [span.start_pos, span.end_pos]));
                    continue;
                }
                if refutation_only {
                    continue;
                }
                let is_binuc = span.is_binuclear();
                for a in mapped_partial {
                    if let Some(slot) = out.motif_metal_ligand_mask.get_mut(a) {
                        *slot = true;
                    }
                    if is_binuc && let Some(bslot) = out.motif_binuclear_ligand_mask.get_mut(a) {
                        *bslot = true;
                    }
                }
                out.anchors.push(ProtectedCoreAnchor::metal_cluster(
                    span.start_pos,
                    span.end_pos,
                    seq_len_u16,
                ));
            }
        }
    }
}

fn min_cross_knuckle_cb_dist_sq(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    mapped_n: &[usize],
    mapped_c: &[usize],
) -> f32 {
    let mut min_sq = f32::INFINITY;
    for &a in mapped_n {
        let cb_a = pvault_3d::state3di::resolve_residue_cb(&atoms0[a]);
        for &b in mapped_c {
            let cb_b = pvault_3d::state3di::resolve_residue_cb(&atoms0[b]);
            let dx = cb_b[0] - cb_a[0];
            let dy = cb_b[1] - cb_a[1];
            let dz = cb_b[2] - cb_a[2];
            min_sq = min_sq.min(dx * dx + dy * dy + dz * dz);
        }
    }
    min_sq
}

struct HoloCofactorCorroborationOut<'a> {
    motif_metal_ligand_mask: &'a mut [bool],
    motif_binuclear_ligand_mask: &'a mut [bool],
    anchors: &'a mut Vec<ProtectedCoreAnchor>,
}

struct DirectHoloMetalCorroborationInput<'a> {
    p3d_ctx: &'a PrecomputedCluster3d,
    seq_for_audit: &'a [Residue],
    proj: &'a AtomConstructProjection,
    seq_len_u16: u16,
    vetted_primary_atom_contacts: crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<'a>,
    direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
}

fn corroborate_3d_holo_cofactor_metal_masks(
    inp: &DirectHoloMetalCorroborationInput<'_>,
    out: &mut HoloCofactorCorroborationOut<'_>,
) {
    if inp.vetted_primary_atom_contacts.is_empty()
        || inp.direct_primary_verified_cofactors.is_empty()
    {
        return;
    }
    // INV-COF-SSOT-1 + INV-3D-HOLO-COFACTOR-METAL-MASK-5: retain all direct-primary-verified
    // coordinating metals, porphyrin hemes (`HEM`/`HEC`/`SRM`), `MN`/`MN3`, Fe-S clusters, and
    // exotic metalloclusters (`is_coordinating_metal_or_cluster`), preserving non-coordinating
    // organic ligands from `p3d_ctx.resolved_3d.bound_cofactors` strictly when >= 1 coordinating
    // code is verified so mixed-cofactor 6.80 A / 8.20 A subcore isolation remains active while
    // pure inhibitor-only templates short-circuit cleanly.
    let mut mask_bound_cofactors: Vec<pvault_core::types::CofactorCode> = inp
        .direct_primary_verified_cofactors
        .iter()
        .copied()
        .filter(pvault_core::types::CofactorCode::is_coordinating_metal_or_cluster)
        .collect();
    if mask_bound_cofactors.is_empty() {
        return;
    }
    for &code in &inp.p3d_ctx.resolved_3d.bound_cofactors {
        if !code.is_coordinating_metal_or_cluster() && !mask_bound_cofactors.contains(&code) {
            mask_bound_cofactors.push(code);
        }
    }
    let p3d_ctx = inp.p3d_ctx;
    let proj = inp.proj;
    let seq_len_u16 = inp.seq_len_u16;
    let atoms0 = &p3d_ctx.atoms0;
    let active_template = p3d_ctx.active_3d_residues();
    let template_slice = &active_template[..atoms0.len().min(active_template.len())];
    let unmapped_mask = unmapped_atom_exclude_mask(proj, atoms0.len(), usize::from(seq_len_u16));
    let holo_masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: atoms0,
            template_residues: template_slice,
            construct_atom_residues: Some(inp.seq_for_audit),
            unmapped_atom_exclude_mask: unmapped_mask.as_deref(),
            polymer_gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
            bound_cofactors: &mask_bound_cofactors,
            raw_cofactor_contacts_0based: inp.vetted_primary_atom_contacts.as_slice(),
        });
    if holo_masks.verified_atom_indices.is_empty() {
        return;
    }
    let mut mapped_construct_pos_1based =
        Vec::with_capacity(holo_masks.verified_atom_indices.len());
    for &a_idx in &holo_masks.verified_atom_indices {
        if let Some(slot) = out.motif_metal_ligand_mask.get_mut(a_idx) {
            *slot = true;
        }
        if let Some(bslot) = out.motif_binuclear_ligand_mask.get_mut(a_idx) {
            *bslot = true;
        }
        if let Some(q_idx) = proj.atom_to_construct_usize(a_idx)
            && let Ok(pos_1b) = u16::try_from(q_idx.saturating_add(1))
        {
            mapped_construct_pos_1based.push(pos_1b);
        }
    }
    for [s_1b, e_1b] in
        pvault_3d::partition_metal_positions_into_knuckle_spans(&mapped_construct_pos_1based)
    {
        out.anchors
            .push(ProtectedCoreAnchor::metal_cluster(s_1b, e_1b, seq_len_u16));
    }
}

fn append_3d_holo_metal_and_disulfide_anchors(
    p3d_ctx: &PrecomputedCluster3d,
    seq_for_audit: &[Residue],
    (motif_metal_ligand_mask, motif_binuclear_ligand_mask): (&[bool], &[bool]),
    proj: &AtomConstructProjection,
    seq_len_u16: u16,
    apo_mode: pvault_3d::hse::ApoMetalTrilaterationMode,
    anchors: &mut Vec<ProtectedCoreAnchor>,
) {
    let atoms0 = &p3d_ctx.atoms0;
    let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let unmapped_mask = unmapped_atom_exclude_mask(proj, atoms0.len(), usize::from(seq_len_u16));
    let native_res = (!proj.is_identity).then_some(p3d_ctx.active_3d_residues());
    let (holo_metal_spans, disulfide_spans) =
        pvault_3d::hse::detect_3d_metal_and_disulfide_anchor_spans_with_input(
            &pvault_3d::HseSapInput {
                residues: Some(seq_for_audit),
                topology_exclude_mask: unmapped_mask.as_deref(),
                motif_metal_ligand_mask: Some(motif_metal_ligand_mask),
                motif_binuclear_ligand_mask: Some(motif_binuclear_ligand_mask),
                polymer_gap_runs: gap_runs,
                chi_frame: Some(&p3d_ctx.resolved_3d.ensemble.state0),
                native_residues: native_res,
                apo_metal_trilateration_mode: apo_mode,
                ..pvault_3d::HseSapInput::new(atoms0)
            },
        );
    let map_atom_1based = |a_pos: u16| -> Option<u16> {
        let q_idx = proj.atom_to_construct_usize(usize::from(a_pos.saturating_sub(1)))?;
        u16::try_from(q_idx.saturating_add(1)).ok()
    };
    for [a_s, a_e] in holo_metal_spans {
        if let (Some(q_s), Some(q_e)) = (map_atom_1based(a_s), map_atom_1based(a_e)) {
            let lo = q_s.min(q_e);
            let hi = q_s.max(q_e);
            if hi.saturating_sub(lo) <= 25 {
                anchors.push(ProtectedCoreAnchor::metal_cluster(lo, hi, seq_len_u16));
            } else {
                anchors.push(ProtectedCoreAnchor::metal_cluster(lo, lo, seq_len_u16));
                anchors.push(ProtectedCoreAnchor::metal_cluster(hi, hi, seq_len_u16));
            }
        }
    }
    for [a_i, a_j] in disulfide_spans {
        if let (Some(q_i), Some(q_j)) = (map_atom_1based(a_i), map_atom_1based(a_j)) {
            anchors.push(ProtectedCoreAnchor::disulfide_bridge(
                q_i.min(q_j),
                q_i.max(q_j),
                seq_len_u16,
            ));
        }
    }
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

    fn resolve_cluster_construct_slice(
        self,
        cluster_id: ClusterId,
        construct_residues: &[Residue],
    ) -> PolypeptideSlice<'_> {
        let is_centroid = self
            .reader()
            .unpack_centroid_profile(cluster_id)
            .is_ok_and(|cp| cp.residues == construct_residues);
        let termini = if is_centroid {
            self.reader().cluster_centroid_termini(cluster_id)
        } else {
            pvault_core::types::SequenceTermini::BOTH_INTACT
        };
        PolypeptideSlice::with_termini(construct_residues, termini)
    }

    /// Executes a unified single-pass 3D surface, cofactor, and optional PROSS/SERp rescue evaluation
    /// for a cluster-scoped construct (`INV-AUDIT-PARITY-3`), eliminating duplicate `NeRF` + HSE/SAP passes.
    #[must_use]
    pub(crate) fn evaluate_cluster_3d_surface_and_rescue(
        self,
        req: &Cluster3dConstructEvalRequest<'_>,
    ) -> PreparedCluster3dConstructAudit {
        let construct_slice =
            self.resolve_cluster_construct_slice(req.cluster_id, req.construct_residues);
        let resolved_templates =
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: "",
                construct_slice,
                sp_override: SignalPeptideOverride::Predicted,
                target_cid: Some(req.cluster_id),
                exact_member_anchor: None,
                structural_hits: &[],
            });
        let Some(p3d_ctx_arc) = resolved_templates.primary_3d else {
            return build_no_3d_cluster_construct_audit(req, construct_slice);
        };
        let p3d_ctx = p3d_ctx_arc.as_ref();
        let has_sp = pvault_core::biophysics::resolve_signal_peptide_residues(
            construct_slice,
            SignalPeptideOverride::Predicted,
        )
        .has_signal_peptide;
        let redox_ctx =
            crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                has_sp,
            );
        let afdb_disorder_3d = resolved_templates
            .afdb_disorder_track
            .as_ref()
            .map(|t| t.p3d.as_ref());
        let holo = self.resolve_validated_chain_holo_cofactors(
            req.construct_residues,
            Some(p3d_ctx),
            afdb_disorder_3d,
            &[],
            redox_ctx,
        );
        let spine_core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d: Some(p3d_ctx),
            afdb_disorder_track: resolved_templates.afdb_disorder_track,
            sp_override: SignalPeptideOverride::Predicted,
            curated_stored_tm_helices: None,
            propagated_metal_cys_construct_indices: &holo.propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts: holo.vetted_construct_contacts.as_ref(),
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        let soluble_core_crop = spine_core.soluble_core_crop.clone();
        let mut cc_mask = vec![false; req.construct_residues.len()];
        soluble_core_crop
            .mark_canonical_coiled_coil_heptad_mask(req.construct_residues, &mut cc_mask);
        let surf_ctx = Self::compute_chain_3d_surface_and_contacts_with_spine_and_crop(
            Some(p3d_ctx),
            construct_slice,
            req.intent,
            &spine_core,
            &soluble_core_crop,
            &cc_mask,
        );
        let projected_contacts = self.project_cluster_vetted_contacts(
            req,
            p3d_ctx,
            holo.vetted_construct_contacts.as_ref(),
            holo.vetted_primary_atom_contacts.as_ref(),
        );
        let construct_rescue = self.evaluate_cluster_3d_rescue_if_requested(&Cluster3dRescueArgs {
            req,
            construct_slice,
            p3d_ctx,
            spine_core: &spine_core,
            surf_ctx: &surf_ctx,
            soluble_core_crop: &soluble_core_crop,
            cc_mask: &cc_mask,
            cofactor_pocket_mask: &holo.cofactor_pocket_mask,
        });
        PreparedCluster3dConstructAudit {
            bound_cofactors: holo.verified_cofactors,
            cofactor_contact_positions: projected_contacts,
            surface_audit: surf_ctx.surface_audit,
            construct_rescue,
            soluble_core_crop,
        }
    }

    fn evaluate_cluster_3d_rescue_if_requested(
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

    fn project_cluster_vetted_contacts(
        self,
        req: &Cluster3dConstructEvalRequest<'_>,
        p3d_ctx: &PrecomputedCluster3d,
        vetted_construct_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'_>,
        vetted_primary_atom_contacts: crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<
            '_,
        >,
    ) -> Vec<pvault_core::types::CentroidCol0> {
        if vetted_construct_contacts.is_empty() && vetted_primary_atom_contacts.is_empty() {
            return Vec::new();
        }
        let owned_centroid;
        let centroid_residues: &[Residue] = if let Some((_, hoisted, _, _)) = req.rescue_spec {
            &hoisted.centroid_residues
        } else if let Ok(cp) = self.reader().unpack_centroid_profile(req.cluster_id) {
            owned_centroid = cp.residues;
            &owned_centroid
        } else {
            return Vec::new();
        };
        let mut out = pvault_query::reader::project_model_atom_contacts_to_centroid_cols(
            req.construct_residues,
            centroid_residues,
            vetted_construct_contacts.as_slice(),
        );
        if !vetted_primary_atom_contacts.is_empty() {
            let p3d_res = p3d_ctx.active_3d_residues();
            let p3d_contacts = vetted_primary_atom_contacts.as_slice();
            if p3d_res != req.construct_residues
                || p3d_contacts != vetted_construct_contacts.as_slice()
            {
                out.extend(
                    pvault_query::reader::project_model_atom_contacts_to_centroid_cols(
                        p3d_res,
                        centroid_residues,
                        p3d_contacts,
                    ),
                );
                out.sort_unstable();
                out.dedup();
            }
        }
        out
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
        construct_offset0: 0,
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

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn compute_chain_3d_surface_and_contacts(
        precomputed_3d: Option<&PrecomputedCluster3d>,
        construct_slice: PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let spine_core = PrecomputedChainSpineCore::build(construct_slice, Some(p3d_ctx));
        Self::compute_chain_3d_surface_and_contacts_with_spine(
            Some(p3d_ctx),
            construct_slice,
            intent,
            &spine_core,
            quaternary_interface_mask,
        )
    }

    pub(crate) fn compute_chain_3d_surface_and_contacts_with_spine(
        precomputed_3d: Option<&PrecomputedCluster3d>,
        construct_slice: PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        spine_core: &PrecomputedChainSpineCore,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        Self::compute_chain_3d_surface_and_contacts_with_spine_and_crop(
            precomputed_3d,
            construct_slice,
            intent,
            spine_core,
            &spine_core.soluble_core_crop,
            quaternary_interface_mask,
        )
    }

    pub(crate) fn compute_chain_3d_surface_and_contacts_with_spine_and_crop(
        precomputed_3d: Option<&PrecomputedCluster3d>,
        construct_slice: PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        spine_core: &PrecomputedChainSpineCore,
        active_crop: &SolubleCoreCropDto,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        Self::compute_chain_3d_surface_and_contacts_with_input(&Chain3dSurfaceEvalInput {
            precomputed_3d,
            construct_slice,
            intent,
            spine_core,
            active_crop,
            quaternary_interface_mask: FrameMaskRef::new(quaternary_interface_mask),
            interchain_disulfide_mask: FrameMaskRef::new(&[]),
            msa_conservation: None,
            cleavage_opts: CleavageEvalOptions {
                sp_override: spine_core.sp_override,
                ..CleavageEvalOptions::default()
            },
        })
    }

    pub(crate) fn compute_chain_3d_surface_and_contacts_with_input(
        eval_in: &Chain3dSurfaceEvalInput<'_>,
    ) -> Chain3dSurfaceAndContacts {
        let Some(p3d_ctx) = eval_in.precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let construct_slice = eval_in.construct_slice;
        let intent = eval_in.intent;
        let spine_core = eval_in.spine_core;
        let active_crop = eval_in.active_crop;
        let quaternary_interface_mask = eval_in.quaternary_interface_mask;
        let construct_residues = construct_slice.residues();
        let atoms0 = &p3d_ctx.atoms0;
        let proj = spine_core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_ctx, construct_residues));
        if !proj.has_sufficient_surface_3d_coverage(p3d_ctx, construct_residues) {
            return Chain3dSurfaceAndContacts::default();
        }
        let (construct_topo_vec, construct_dipole_vec) = active_crop
            .build_compartment_surface_and_dipole_masks(construct_residues.len(), intent);
        let construct_topo_mask = FrameMask::<Construct>::from_vec(construct_topo_vec);
        let construct_dipole_mask = FrameMask::<Construct>::from_vec(construct_dipole_vec);
        let atom_interface_mask =
            proj.project_construct_mask_to_atoms(quaternary_interface_mask, false);
        let atom_interchain_ss_mask = (!eval_in.interchain_disulfide_mask.is_empty()).then(|| {
            proj.project_construct_mask_to_atoms(eval_in.interchain_disulfide_mask, false)
        });
        let atom_topo_mask =
            proj.project_construct_mask_to_atoms(construct_topo_mask.as_ref(), true);
        let atom_dipole_mask =
            proj.project_construct_mask_to_atoms(construct_dipole_mask.as_ref(), true);

        let seq_for_audit: &[Residue] = spine_core
            .owned_atom_seq
            .as_deref()
            .unwrap_or(construct_residues);

        let motif_metal_mask = (!spine_core.motif_metal_ligand_mask.is_empty())
            .then_some(spine_core.motif_metal_ligand_mask.as_slice());
        let motif_binuclear_mask = (!spine_core.motif_binuclear_ligand_mask.is_empty())
            .then_some(spine_core.motif_binuclear_ligand_mask.as_slice());

        let msa_cys_his_freqs = eval_in.msa_conservation.and_then(|msa| {
            project_msa_cys_his_freq_to_atoms(msa, &proj, seq_for_audit, atoms0.len())
        });
        let msa_metal_ligand_conservation = msa_cys_his_freqs.as_deref().and_then(|freqs| {
            eval_in
                .msa_conservation
                .map(|msa| pvault_3d::hse::MsaMetalLigandConservation {
                    neff: msa.clade_profile.neff,
                    cys_his_freq_per_atom: freqs,
                })
        });

        let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
        let native_res = (!proj.is_identity).then_some(p3d_ctx.active_3d_residues());
        let apo_mode = pvault_3d::hse::ApoMetalTrilaterationMode::from_experimental_and_cofactors(
            p3d_ctx
                .resolved_3d
                .structure_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental),
            &p3d_ctx.resolved_3d.bound_cofactors,
        );
        let (per_res, s) = pvault_3d::compute_spatial_conservation_hse_sap_in::<
            pvault_core::types::ModelAtom,
        >(&pvault_3d::HseSapInput {
            atoms: atoms0,
            residues: Some(seq_for_audit),
            col_entropies: None,
            quality_track: p3d_ctx.quality_track(),
            quaternary_interface_mask: Some(atom_interface_mask.as_bool_slice()),
            topology_exclude_mask: Some(atom_topo_mask.as_bool_slice()),
            dipole_exclude_mask: Some(atom_dipole_mask.as_bool_slice()),
            motif_metal_ligand_mask: motif_metal_mask,
            motif_binuclear_ligand_mask: motif_binuclear_mask,
            polymer_gap_runs: gap_runs,
            coord_mode: pvault_3d::HseCoordinateMode::DenseModelAtom1Based,
            chi_frame: Some(&p3d_ctx.resolved_3d.ensemble.state0),
            native_residues: native_res,
            msa_metal_ligand_conservation,
            interchain_disulfide_mask: atom_interchain_ss_mask
                .as_ref()
                .map(FrameMask::as_bool_slice),
            apo_metal_trilateration_mode: apo_mode,
        });
        finalize_cys_tail_and_surface_assembly(
            eval_in,
            p3d_ctx,
            proj,
            per_res,
            s,
            construct_topo_mask,
            atom_topo_mask,
        )
    }
}

fn finalize_cys_tail_and_surface_assembly(
    eval_in: &Chain3dSurfaceEvalInput<'_>,
    p3d_ctx: &PrecomputedCluster3d,
    proj: AtomConstructProjection,
    per_res: Vec<pvault_3d::ResidueSpatialHotspot>,
    summary: pvault_3d::SpatialConservationSummaryDto<pvault_core::types::ModelAtom>,
    construct_topo_mask: FrameMask<Construct>,
    atom_topo_mask: FrameMask<ModelAtom>,
) -> Chain3dSurfaceAndContacts {
    let raw_non_titratable_cys_masked = count_non_titratable_cys_in_mature_slice(
        eval_in.construct_slice,
        0,
        eval_in.intent,
        eval_in.cleavage_opts,
        &proj,
        &per_res,
    );
    let cropped_non_titratable_cys_masked = count_non_titratable_cys_in_cropped_slice(
        eval_in.construct_slice,
        eval_in.active_crop,
        eval_in.intent,
        eval_in.cleavage_opts,
        &proj,
        &per_res,
    );
    let (raw_tail_exposed_free_cysteines, raw_tail_buried_free_cysteines_count) =
        collect_raw_tail_free_cysteines(
            eval_in.construct_slice,
            eval_in.intent,
            eval_in.cleavage_opts,
            eval_in.active_crop,
            eval_in.quaternary_interface_mask.as_bool_slice(),
            &proj,
            &per_res,
        );
    let construct_len = eval_in.construct_slice.len();
    let mut domain_completeness = crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(
        p3d_ctx,
        &proj,
        construct_len,
    );
    // Split-PDB fragment guard (`INV-W4A-5`): if primary experimental crystal structure is a
    // fragment (e.g., split-GFP 1..117), verify completeness against the already-resolved parallel
    // full-length AFDB disorder track at zero extra `.p3d` lookup cost.
    if !matches!(
        domain_completeness,
        crate::chain_eval::DomainCompleteness::TruncatedFold { .. }
    ) && let Some(afdb) = eval_in.spine_core.afdb_disorder_track.as_ref()
    {
        let afdb_comp = crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(
            afdb.p3d.as_ref(),
            &afdb.projection,
            construct_len,
        );
        if matches!(
            afdb_comp,
            crate::chain_eval::DomainCompleteness::TruncatedFold { .. }
        ) {
            domain_completeness = afdb_comp;
        }
    }
    assemble_chain_3d_surface_and_contacts(SurfaceAssemblyInputs {
        p3d_ctx,
        construct_residues: eval_in.construct_slice.residues(),
        proj,
        domain_completeness,
        per_res,
        summary,
        raw_non_titratable_cys_masked,
        cropped_non_titratable_cys_masked,
        raw_tail_exposed_free_cysteines,
        raw_tail_buried_free_cysteines_count,
        construct_topo_mask,
        atom_topo_mask,
    })
}

struct SurfaceAssemblyInputs<'a> {
    p3d_ctx: &'a PrecomputedCluster3d,
    construct_residues: &'a [Residue],
    proj: AtomConstructProjection,
    domain_completeness: crate::chain_eval::DomainCompleteness,
    per_res: Vec<pvault_3d::ResidueSpatialHotspot>,
    summary: pvault_3d::SpatialConservationSummaryDto<pvault_core::types::ModelAtom>,
    raw_non_titratable_cys_masked: u16,
    cropped_non_titratable_cys_masked: u16,
    raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    raw_tail_buried_free_cysteines_count: u16,
    construct_topo_mask: FrameMask<Construct>,
    atom_topo_mask: FrameMask<ModelAtom>,
}

/// Collects untruncated 1-based construct coordinates of every `Cys` classified as
/// `DisulfideBridged` or `MetalCoordinated` in `per_res` (`INV-1.3`, `INV-COF-REDOX-RECONCILE-4`).
pub(crate) fn collect_untruncated_3d_redox_occupied_cys(
    construct_residues: &[Residue],
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    offset0: usize,
) -> Vec<pvault_core::types::ConstructPos1> {
    let mut out = Vec::new();
    for (local_q, &res) in construct_residues.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        if let Some(a_idx) = proj.construct_to_atom_usize(local_q)
            && let Some(spot) = per_res.get(a_idx)
            && matches!(
                spot.cys_redox_state,
                Some(
                    pvault_3d::CysRedoxState::DisulfideBridged
                        | pvault_3d::CysRedoxState::MetalCoordinated
                )
            )
            && let Some(pos1) = offset0
                .checked_add(local_q)
                .and_then(|q| q.checked_add(1))
                .and_then(pvault_core::types::ConstructPos1::try_from_usize)
        {
            out.push(pos1);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn assemble_chain_3d_surface_and_contacts(
    inputs: SurfaceAssemblyInputs<'_>,
) -> Chain3dSurfaceAndContacts {
    let SurfaceAssemblyInputs {
        p3d_ctx,
        construct_residues,
        proj,
        domain_completeness,
        per_res,
        summary: s,
        raw_non_titratable_cys_masked,
        cropped_non_titratable_cys_masked,
        raw_tail_exposed_free_cysteines,
        raw_tail_buried_free_cysteines_count,
        construct_topo_mask,
        atom_topo_mask,
    } = inputs;
    let redox_occupied_cys_1based =
        collect_untruncated_3d_redox_occupied_cys(construct_residues, &proj, &per_res, 0);
    let mut surf = proj.project_surface_summary(s, construct_residues);
    surf.template_accession
        .clone_from(&p3d_ctx.resolved_3d.primary_accession);
    surf.template_source = p3d_ctx.resolved_3d.structure_source;
    Chain3dSurfaceAndContacts {
        surface_audit: Some(surf),
        domain_completeness,
        raw_non_titratable_cys_masked,
        cropped_non_titratable_cys_masked,
        raw_tail_exposed_free_cysteines,
        raw_tail_buried_free_cysteines_count,
        redox_occupied_cys_1based,
        cached_active_hse: Some(per_res),
        construct_topo_mask,
        atom_topo_mask,
        projection: Some(proj),
    }
}

/// Counts untruncated non-titratable `Cys` residues (`DisulfideBridged | MetalCoordinated`)
/// directly from `per_res` within the active post-cleavage mature slice (`MatureRaw` or `CroppedCore`),
/// avoiding any truncation from the 16-entry `disulfide_pairs` DTO (`INV-1.3`).
fn count_non_titratable_cys_in_mature_slice(
    slice_poly: PolypeptideSlice<'_>,
    slice_offset0: usize,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> u16 {
    let slice_residues = slice_poly.residues();
    if slice_residues.is_empty() || per_res.is_empty() {
        return 0;
    }
    let cleavage =
        evaluate_cleavage_and_mature_profile_with_options(slice_poly, intent, cleavage_opts);
    let m_start = cleavage
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(slice_residues.len());
    let m_end = cleavage
        .mature_span
        .map_or(0, |s| usize::from(s.end_1based()))
        .min(slice_residues.len())
        .max(m_start);
    let (m_lo, m_hi) = if m_end > m_start {
        (m_start, m_end)
    } else {
        (0, slice_residues.len())
    };
    let mut masked = 0u16;
    for (rel_q, &res) in slice_residues.iter().enumerate().take(m_hi).skip(m_lo) {
        if res != Residue::C {
            continue;
        }
        let full_q = slice_offset0 + rel_q;
        if let Some(a_idx) = proj.construct_to_atom_usize(full_q)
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

fn count_non_titratable_cys_in_cropped_slice(
    construct_slice: PolypeptideSlice<'_>,
    active_crop: &SolubleCoreCropDto,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> u16 {
    let construct_residues = construct_slice.residues();
    let Some(rec_span) = active_crop.recommended_span else {
        return 0;
    };
    if !active_crop.crop_applied || construct_residues.is_empty() || per_res.is_empty() {
        return 0;
    }
    let s0 = usize::from(rec_span.start_1based() - 1).min(construct_residues.len());
    let e0 = usize::from(rec_span.end_1based())
        .min(construct_residues.len())
        .max(s0);
    if e0 <= s0 {
        return 0;
    }
    let Some(sub_poly) = construct_slice.subslice(s0..e0) else {
        return 0;
    };
    let sub_opts = cleavage_opts.for_cropped_slice(s0, e0, construct_residues.len(), 0);
    count_non_titratable_cys_in_mature_slice(sub_poly, s0, intent, sub_opts, proj, per_res)
}

fn collect_raw_tail_free_cysteines(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    active_crop: &SolubleCoreCropDto,
    quaternary_interface_mask: &[bool],
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> (Vec<pvault_3d::ExposedFreeCysDto>, u16) {
    let construct_residues = construct_slice.residues();
    let Some(rec_span) = active_crop.recommended_span else {
        return (Vec::new(), 0);
    };
    if !active_crop.crop_applied
        || intent == ConstructCompartmentIntent::Membrane
        || active_crop.has_any_transmembrane_span()
        || construct_residues.is_empty()
    {
        return (Vec::new(), 0);
    }
    let cleavage =
        evaluate_cleavage_and_mature_profile_with_options(construct_slice, intent, cleavage_opts);
    let core_s0 = cleavage
        .target_core_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(construct_residues.len());
    let core_e0 = cleavage
        .target_core_span
        .map_or(0, |s| usize::from(s.end_1based()))
        .min(construct_residues.len())
        .max(core_s0);
    let crop_s0 = usize::from(rec_span.start_1based() - 1).min(construct_residues.len());
    let crop_e0 = usize::from(rec_span.end_1based())
        .min(construct_residues.len())
        .max(crop_s0);
    let (sp_tm_mask, _) =
        active_crop.build_surface_and_dipole_exclusion_masks(construct_residues.len());

    let mut exposed = Vec::new();
    let mut buried = 0u16;
    for (q_idx, &res) in construct_residues
        .iter()
        .enumerate()
        .take(core_e0)
        .skip(core_s0)
    {
        if (crop_s0..crop_e0).contains(&q_idx)
            || res != Residue::C
            || sp_tm_mask.get(q_idx).copied().unwrap_or(false)
        {
            continue;
        }
        let Some(a_idx) = proj.construct_to_atom_usize(q_idx) else {
            continue;
        };
        let Some(spot) = per_res.get(a_idx) else {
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
        let in_iface = quaternary_interface_mask
            .get(q_idx)
            .copied()
            .unwrap_or(false);
        if !in_iface
            && spot.hse_up <= pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX
            && let Some(residue_1based) =
                pvault_core::types::ConstructPos1::try_from_usize(q_idx + 1)
        {
            exposed.push(pvault_3d::ExposedFreeCysDto {
                residue_1based,
                hse_up: spot.hse_up,
                coord_8a: spot.coord_8a,
            });
        } else {
            buried = buried.saturating_add(1);
        }
    }
    (exposed, buried)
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

fn no_3d_rescue_report() -> ConstructRescueReportDto {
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

/// Shared stack-allocated Bjellqvist (1993) pH 7.40 colloidal charge guard applied cumulatively
/// across both `PROSS` point mutations and `SERp` crystallization patches (`Derewenda 2004`,
/// `Goldschmidt 2007`, `Trevino 2007`; `INV-D2-PROSS-COLLOIDAL-GUARD-6`, `INV-W1B-COLLOIDAL-SHARED-6`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ColloidalChargeGuard {
    cur_comp: pvault_core::biophysics::AaComposition,
    masked_cys: u16,
    wt_crashes: bool,
    wt_verdict: pvault_core::biophysics::BufferZoneVerdict,
    wt_abs_z: f32,
    wt_pi_dist: f32,
}

impl ColloidalChargeGuard {
    /// Initializes a guard from wild-type `wt_slice` and verified `masked_cys` count, returning
    /// `None` on empty slices.
    #[must_use]
    pub(crate) fn new(wt_slice: &[Residue], masked_cys: u16) -> Option<Self> {
        if wt_slice.is_empty() {
            return None;
        }
        let cur_comp = pvault_core::biophysics::AaComposition::from_residues(wt_slice);
        let (wt_crashes, wt_pi, wt_z74) = evaluate_bjellqvist_ph74_state(cur_comp, masked_cys);
        let wt_verdict = pvault_core::biophysics::classify_buffer_zone_ph74(wt_pi, wt_z74);
        Some(Self {
            cur_comp,
            masked_cys,
            wt_crashes,
            wt_verdict,
            wt_abs_z: wt_z74.abs(),
            wt_pi_dist: (wt_pi - 7.40).abs(),
        })
    }

    /// Tentatively evaluates the combined effect of `subs` on a stack copy of `cur_comp` without
    /// mutating state, returning `Some(next_comp)` iff the candidate neither:
    /// 1. crosses a non-`IsoelectricCrash` baseline (`Safe` or `LowNetChargeOnly`) into
    ///    `BufferZoneVerdict::IsoelectricCrash` (`|7.40 - pI| <= 0.50` or non-finite), nor
    /// 2. pushes a pH 7.40-safe wild-type into the precipitation/low-charge zone, nor
    /// 3. reduces `|Z(7.40)|` or `|pI - 7.40|` by `> 0.01` when wild-type already lies in the zone.
    #[must_use]
    pub(crate) fn can_accept_substitutions(
        &self,
        subs: &[(Residue, Residue)],
    ) -> Option<pvault_core::biophysics::AaComposition> {
        if subs.is_empty() {
            return None;
        }
        let next_comp = subs
            .iter()
            .fold(self.cur_comp, |c, &(wt, tgt)| c.with_substitution(wt, tgt));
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

    /// Atomically evaluates and commits `subs` on `cur_comp`.
    #[cfg(test)]
    pub(crate) fn try_accept_substitutions(&mut self, subs: &[(Residue, Residue)]) -> bool {
        if let Some(next_comp) = self.can_accept_substitutions(subs) {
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
    crate::chain_eval::ChainTopologyClass::classify(tm_count, false, &[])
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
        primary_slice: &[Residue],
        secondary_slice: Option<&[Residue]>,
        masked_cys: u16,
    ) -> Option<Self> {
        let primary = ColloidalChargeGuard::new(primary_slice, masked_cys)?;
        let secondary = match secondary_slice {
            Some(sec) => Some(ColloidalChargeGuard::new(sec, masked_cys)?),
            None => None,
        };
        Some(Self { primary, secondary })
    }

    /// Commits `subs` to all active frame guards if and only if EVERY active guard accepts them.
    pub(crate) fn try_accept_substitutions(&mut self, subs: &[(Residue, Residue)]) -> bool {
        let Some(next_primary) = self.primary.can_accept_substitutions(subs) else {
            return false;
        };
        let next_secondary = match self.secondary.as_ref() {
            Some(sec) => {
                let Some(next_sec) = sec.can_accept_substitutions(subs) else {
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

/// Cumulatively filters ranked `PROSS` mutation candidates against Bjellqvist (1993) colloidal
/// pH 7.40 precipitation/net-charge safety across `primary_slice` and optional `secondary_slice`
/// in lockstep ($O(1)$ per candidate).
pub(crate) fn filter_pross_proposals_colloidal_safe_dual(
    primary_slice: &[Residue],
    secondary_slice: Option<&[Residue]>,
    masked_cys: u16,
    ranked_proposals: &[pvault_3d::ProssRescueMutationDto],
    max_mutations: usize,
) -> Vec<pvault_3d::ProssRescueMutationDto> {
    if ranked_proposals.is_empty() || max_mutations == 0 {
        return Vec::new();
    }
    let Some(mut guard) = DualSpanColloidalGuard::new(primary_slice, secondary_slice, masked_cys)
    else {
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
        if guard.try_accept_substitutions(&[(wt_res, tgt_res)]) {
            accepted.push(*prop);
        }
    }
    accepted
}

/// Cumulatively filters ranked `PROSS` mutation candidates against Bjellqvist (1993) colloidal
/// pH 7.40 precipitation/net-charge safety (`INV-D2-PROSS-COLLOIDAL-GUARD-6`,
/// `INV-W1B-COLLOIDAL-SHARED-6`, `INV-PI-BINARY-CYS-MASK-1`) in $O(1)$ per candidate.
pub(crate) fn filter_pross_proposals_colloidal_safe(
    wt_slice: &[Residue],
    masked_cys: u16,
    ranked_proposals: &[pvault_3d::ProssRescueMutationDto],
    max_mutations: usize,
) -> Vec<pvault_3d::ProssRescueMutationDto> {
    filter_pross_proposals_colloidal_safe_dual(
        wt_slice,
        None,
        masked_cys,
        ranked_proposals,
        max_mutations,
    )
}

fn parse_serp_patch_substitutions(
    patch: &pvault_3d::SerpPatchDto,
) -> Option<([(Residue, Residue); 8], usize)> {
    let mut subs = [(Residue::A, Residue::A); 8];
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
        subs[count] = (wt_res, tgt_res);
        count += 1;
    }
    (count > 0).then_some((subs, count))
}

/// Cumulatively filters ranked `SERp` crystallization patches through lockstep
/// [`DualSpanColloidalGuard`] across `primary_slice` and optional `secondary_slice`.
pub(crate) fn filter_serp_patches_colloidal_safe_dual(
    primary_slice: &[Residue],
    secondary_slice: Option<&[Residue]>,
    masked_cys: u16,
    ranked_patches: &[pvault_3d::SerpPatchDto],
    max_patches: usize,
) -> (Vec<pvault_3d::SerpPatchDto>, bool) {
    if ranked_patches.is_empty() || max_patches == 0 {
        return (Vec::new(), false);
    }
    let Some(mut guard) = DualSpanColloidalGuard::new(primary_slice, secondary_slice, masked_cys)
    else {
        return (Vec::new(), false);
    };
    let mut accepted = Vec::with_capacity(max_patches.min(ranked_patches.len()));
    for patch in ranked_patches {
        if accepted.len() >= max_patches {
            break;
        }
        if let Some((subs, n)) = parse_serp_patch_substitutions(patch)
            && guard.try_accept_substitutions(&subs[..n])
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
    filter_serp_patches_colloidal_safe_dual(wt_slice, None, masked_cys, ranked_patches, max_patches)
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
    let raw_patches = pvault_3d::detect_serp_crystallization_patches_with_gaps(
        inp.atoms0,
        inp.hse_sap_slice,
        inp.priors,
        inp.quality_track,
        inp.gap_runs,
    );
    let (filtered, all_blocked) = filter_serp_patches_colloidal_safe(
        inp.construct_residues,
        inp.raw_non_titratable_cys_masked,
        &raw_patches,
        inp.max_patches,
    );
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

pub(super) struct StandaloneRescueInput<'a> {
    pub(super) construct_residues: &'a [Residue],
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    pub(super) antibody_ig_v: bool,
    pub(super) topology_class: crate::chain_eval::ChainTopologyClass,
    pub(super) precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub(super) surf_ctx: &'a Chain3dSurfaceAndContacts,
    pub(super) quaternary_interface_mask: &'a [bool],
    pub(super) cofactor_pocket_mask: &'a [bool],
    pub(super) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

#[cfg(test)]
pub(super) fn evaluate_standalone_3d_rescue_without_cluster(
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
        construct_offset0: 0,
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

pub(super) fn evaluate_standalone_3d_rescue_without_cluster_with_abstention(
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

fn build_no_3d_cluster_construct_audit(
    req: &Cluster3dConstructEvalRequest<'_>,
    construct_slice: PolypeptideSlice<'_>,
) -> PreparedCluster3dConstructAudit {
    let soluble_core_crop =
        PrecomputedChainSpineCore::build(construct_slice, None).soluble_core_crop;
    let construct_rescue = req.rescue_spec.map(|_| no_3d_rescue_report());
    PreparedCluster3dConstructAudit {
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
        surface_audit: None,
        construct_rescue,
        soluble_core_crop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::ClusterId;
    use pvault_query::reader::{ColumnConservationStats, FoldabilityTier};

    fn make_col(
        col_idx: u16,
        non_gap_count: u32,
        occupancy: f32,
        p_c: f32,
        p_h: f32,
    ) -> ColumnConservationStats {
        let mut aa_frequencies = [0.0f32; 20];
        aa_frequencies[Residue::C.as_usize()] = p_c;
        aa_frequencies[Residue::H.as_usize()] = p_h;
        let rem = (1.0 - p_c - p_h).max(0.0);
        aa_frequencies[Residue::A.as_usize()] = rem;
        ColumnConservationStats {
            col_idx: CentroidCol0::new(col_idx).expect("col_idx"),
            dominant_residue: if p_c >= p_h { Residue::C } else { Residue::H },
            non_gap_count,
            occupancy,
            shannon_entropy_bits: 0.0,
            smoothed_entropy_bits: 0.0,
            info_content_bits: 4.0,
            top_residues: [pvault_core::types::LogoResidueCount {
                residue: Residue::A,
                count: 0,
            }; 4],
            aa_frequencies,
            dms_delta_e: [0.0; 20],
        }
    }

    #[test]
    fn test_msa_cys_his_conservation_monotonicity_and_multidomain_coverage() {
        let seq = [Residue::C, Residue::C, Residue::H, Residue::A];
        let proj = AtomConstructProjection::<pvault_core::types::Construct>::identity(4);
        let aligned: Vec<Option<CentroidCol0>> = (0..4).map(CentroidCol0::new).collect();

        // 1. Adding conserved Cys homologs across non_gap_count (4 -> 5) and occupancy (0.45 -> 0.55)
        //    at Neff = 30.0 must NEVER flip an accepted site to rejected!
        for (ng, occ) in [
            (4u32, 0.02f32),
            (5, 0.025),
            (10, 0.45),
            (20, 0.55),
            (60, 0.60),
        ] {
            let profile = CladeConservationProfile {
                cluster_id: ClusterId::new(1).expect("cid"),
                matched_seq_count: 200,
                total_cluster_seqs: 200,
                neff: 30.0,
                neff_per_sqrt_len: 15.0,
                foldability_tier: FoldabilityTier::ModerateConfidence,
                centroid_residues: seq.to_vec(),
                columns: vec![
                    make_col(0, ng, occ, 1.0, 0.0),
                    make_col(1, ng, occ, 1.0, 0.0),
                    make_col(2, ng, occ, 0.0, 1.0),
                    make_col(3, 100, 0.9, 0.0, 0.0),
                ],
            };
            let freqs = project_msa_cys_his_freq_to_atoms(
                MsaAtomConservationCtx {
                    clade_profile: &profile,
                    aligned_query_cols: &aligned,
                },
                &proj,
                &seq,
                4,
            )
            .expect("neff >= 20 with Cys");
            let cons = pvault_3d::hse::MsaMetalLigandConservation {
                neff: profile.neff,
                cys_his_freq_per_atom: &freqs,
            };
            assert!(
                cons.accepts_geometry3d_ligand(0)
                    && cons.accepts_geometry3d_ligand(1)
                    && cons.accepts_geometry3d_ligand(2),
                "Monotonicity violated for ng={ng}, occ={occ}: freqs={freqs:?}"
            );
            // Low-coverage columns abstain (NaN), well-covered 60% multi-domain zinc finger emits 1.0
            if occ < 0.50 {
                assert!(freqs[0].is_nan());
            } else {
                assert!((freqs[0] - 1.0).abs() < 1e-6);
            }
        }

        // 2. Well-covered unconserved surface Cys (occ = 0.80, p_C + p_H = 0.25 < 0.80) is rejected
        let unconserved = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            matched_seq_count: 200,
            total_cluster_seqs: 200,
            neff: 40.0,
            neff_per_sqrt_len: 20.0,
            foldability_tier: FoldabilityTier::ModerateConfidence,
            centroid_residues: seq.to_vec(),
            columns: vec![
                make_col(0, 160, 0.80, 0.20, 0.05),
                make_col(1, 160, 0.80, 0.95, 0.0),
                make_col(2, 160, 0.80, 0.0, 0.95),
                make_col(3, 160, 0.80, 0.0, 0.0),
            ],
        };
        let freqs = project_msa_cys_his_freq_to_atoms(
            MsaAtomConservationCtx {
                clade_profile: &unconserved,
                aligned_query_cols: &aligned,
            },
            &proj,
            &seq,
            4,
        )
        .expect("freqs");
        let cons = pvault_3d::hse::MsaMetalLigandConservation {
            neff: unconserved.neff,
            cys_his_freq_per_atom: &freqs,
        };
        assert!(!cons.accepts_geometry3d_ligand(0));
        assert!(cons.accepts_geometry3d_ligand(1));
        assert!(cons.accepts_geometry3d_ligand(2));
    }

    #[test]
    fn test_whole_chain_sg_disulfide_guard_refutes_interleaved_apo_metal_motif() {
        // Interleaved EGF/TNFR-like disulfide topology where C1-C3 and C2-C4 form covalent SG-SG
        // bonds, while a 1D apo motif tries to select (C1, C2) as a metal knuckle.
        let mut sg_mask = vec![false; 20];
        sg_mask[2] = true;
        sg_mask[10] = true;
        sg_mask[5] = true;
        sg_mask[14] = true;
        assert!(any_atom_is_covalent_sg_disulfide(&[2, 5, 16, 19], &sg_mask));
        assert!(!any_atom_is_covalent_sg_disulfide(
            &[16, 17, 18, 19],
            &sg_mask
        ));
    }

    #[test]
    fn protect_camelid_vhh_fr2_hallmark_priors_marks_tetrad_without_touching_human_vh() {
        let vhh: Vec<Residue> = "AASGFWFRQAPGKEREFVAAIS"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let mut priors: Vec<pvault_3d::ResidueEvolutionaryPrior> = vhh
            .iter()
            .enumerate()
            .map(|(i, &r)| pvault_3d::ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::new(
                    u16::try_from(i + 1).expect("pos"),
                ),
                wt_residue: r,
                shannon_entropy_bits: 1.5,
                ..pvault_3d::ResidueEvolutionaryPrior::default()
            })
            .collect();
        protect_camelid_vhh_fr2_hallmark_priors(&vhh, &mut priors);
        for &idx in &[6usize, 13, 14, 16] {
            assert!(
                priors[idx].is_protected_site,
                "VHH FR2 hallmark prior at idx {idx} must be protected"
            );
        }
        assert!(!priors[12].is_protected_site);

        let human_vh: Vec<Residue> = "AASGFWVRQAPGKGLEWVAAIS"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let mut hpriors: Vec<pvault_3d::ResidueEvolutionaryPrior> = human_vh
            .iter()
            .enumerate()
            .map(|(i, &r)| pvault_3d::ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::new(
                    u16::try_from(i + 1).expect("pos"),
                ),
                wt_residue: r,
                shannon_entropy_bits: 1.5,
                ..pvault_3d::ResidueEvolutionaryPrior::default()
            })
            .collect();
        protect_camelid_vhh_fr2_hallmark_priors(&human_vh, &mut hpriors);
        assert!(hpriors.iter().all(|p| !p.is_protected_site));
    }
}
