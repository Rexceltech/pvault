//! Unified 3D `HSE`/`SAP`/`PROPKA-lite` Surface Audit & Spine 3D Metal/Disulfide Corroboration
//! (`pvault_audit::surface_and_rescue`).
//!
//! The `PROSS` / `SolubleMPNN` & `SERp` rescue subsystem resides in [`crate::rescue`].

use super::dto::{ChainSurfaceAuditDto, ProjectedDomainTemplateDto};
use super::projection::AtomConstructProjection;
use crate::chain_eval::holo_propagate::{
    VerifiedHoloCofactor, VettedCofactorContactsBuf, sort_and_dedup_verified_holo_cofactors,
    upsert_verified_holo_cofactor_span,
};
use crate::chain_eval::{
    ChainTopologyClass, DomainCompleteness, PrecomputedChainSpine, RescueReportMeta,
    RescueTrackOutcome, Structural3dRegime, SurfaceEvalBounds,
};
use crate::crop_3d::{GlobularFoldAuthority, classify_effective_3d_fold_authority};
pub(crate) use crate::rescue::{ProssRescueAbstention, SerpRescueAbstention};
use crate::rescue::{
    UnifiedRescueCtx, classify_crop_tm_topology, evaluate_unified_domains_rescue_tracks,
    no_3d_rescue_report, rescue_outcomes_to_report_dto,
};
use crate::structural_model::{
    AdmittedDomainTemplate, ChainStructuralModel, DomainEvoView, DomainResidueMap,
    DomainTopologySpan, ProjectedDomain3d, WindowHoloVetting,
};
use pvault_core::biophysics::{
    CleavageEvalOptions, CleavageMatureProfileDto, ConstructCompartmentIntent, CoreAnchorKind,
    ProtectedCoreAnchor, SignalPeptideOverride, SolubleCoreCropDto,
    compute_soluble_core_crop_ignoring_tm_with_sp, compute_soluble_core_crop_with_anchors_and_sp,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask,
    FrameMaskRef, ModelAtom, PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use std::sync::Arc;

#[cfg(test)]
pub(crate) use crate::rescue::{
    MIN_PROSS_MSA_NEFF, RescueEval3dContext, build_single_sequence_clade_and_hoisted,
    evaluate_standalone_3d_rescue_without_cluster, filter_pross_proposals_colloidal_safe,
    filter_serp_patches_colloidal_safe,
};

#[cfg(test)]
pub(crate) fn clone_p3d_for_test(p: &PrecomputedCluster3d) -> Arc<PrecomputedCluster3d> {
    Arc::new(PrecomputedCluster3d {
        rep_residues: p.rep_residues.clone(),
        resolved_3d: p.resolved_3d.clone(),
        atoms0: p.atoms0.clone(),
    })
}

/// Request descriptor for [`crate::VaultAuditExt::evaluate_cluster_3d_surface_and_rescue`].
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

/// Cohesive borrowed MSA clade-conservation context projected onto 3D atom space for gating
/// geometry-only (`Geometry3d`) metal cliques (`INV-A2-4`).
#[derive(Copy, Clone)]
pub(crate) struct MsaAtomConservationCtx<'a> {
    pub(crate) clade_profile: &'a CladeConservationProfile,
    pub(crate) aligned_query_cols: &'a [Option<CentroidCol0>],
}

/// Putative conserved intrachain disulfide pair detected on a lower-resolution (`> 2.2 Å`) or
/// homolog (`< 98%` ID) 3D template (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
///
/// Never fabricated into `ChainSurfaceAuditDto::disulfide_pairs` or `non_titratable_cys_masked`;
/// used strictly to suppress false-positive `EXPOSED_FREE_CYSTEINE_3D` / `cys_scrubbed` mutations
/// and emit `Info: PUTATIVE_CONSERVED_DISULFIDE_LOWRES`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct PutativeConservedDisulfidePair {
    pub(crate) res_i_1based: ConstructPos1,
    pub(crate) res_j_1based: ConstructPos1,
    pub(crate) ca_dist_a: f32,
    pub(crate) cb_dist_a: f32,
    pub(crate) res_i_exposed: bool,
    pub(crate) res_j_exposed: bool,
}

impl PutativeConservedDisulfidePair {
    #[inline]
    #[must_use]
    pub(crate) fn contains(self, pos: ConstructPos1) -> bool {
        self.res_i_1based == pos || self.res_j_1based == pos
    }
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

#[cfg(test)]
#[derive(Default)]
pub(crate) struct Chain3dSurfaceAndContacts {
    pub(crate) surface_audit: Option<ChainSurfaceAuditDto>,
    pub(crate) domain_completeness: crate::chain_eval::DomainCompleteness,
    pub(crate) raw_non_titratable_cys_masked: u16,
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

/// Parallel qualifying experimental mature-3D PDB reference (`>= 80%` 1D identity, `>= 40` aligned
/// pairs) populated strictly when `primary_3d` is non-experimental (e.g., full-length AFDB
/// outranking a mature-only PDB crystal on precursor constructs with organelle transit peptides)
/// so Stage-3/4 organelle overhang corroboration has the exact experimental mature boundary
/// (`AUDIT-KI-06`).
#[derive(Clone)]
pub(crate) struct SecondaryExperimentalRef {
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
    pub(crate) monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
}

/// Dual-track 3D resolution output separating the primary experimental-preferred structural
/// template from the optional parallel AFDB pLDDT disorder track (when primary is experimental)
/// or secondary mature experimental PDB reference (when primary is non-experimental, `AUDIT-KI-06`).
pub(crate) struct ResolvedDualTrackTemplates {
    pub(crate) primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) secondary_experimental_ref: Option<SecondaryExperimentalRef>,
}

/// Cohesive parameter bundle for [`PrecomputedChainSpineCore::build_with_spec`].
pub(crate) struct SpineCoreBuildSpec<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) propagated_metal_cys_construct_indices: &'a [usize],
    pub(crate) vetted_cofactor_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    pub(crate) vetted_primary_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts<'a>,
    pub(crate) direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
}

/// Closed 1-byte outcome of Stage-1 per-span 3D globular-burial TM refutation (`RW-6`,
/// `size_of::<Option<Tm3dRefutationOutcome>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Tm3dRefutationOutcome {
    /// Zero candidate TM spans were refuted by 3D globular burial.
    #[default]
    None = 0,
    /// A strict non-empty subset of candidate TM spans was refuted (`0 < kept < initial`);
    /// downstream corroboration, Type-I cropping, and homolog refutation must continue on `kept`.
    Partial = 1,
    /// All candidate TM spans were refuted (`kept.is_empty()`); `bio.tm_helices = 0`.
    All = 2,
}

const _: () = assert!(core::mem::size_of::<Tm3dRefutationOutcome>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Tm3dRefutationOutcome>>() == 1);

#[derive(Clone)]
pub(crate) struct PrecomputedChainSpineCore {
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) projection: Option<AtomConstructProjection>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) owned_atom_seq: Option<Vec<Residue>>,
    pub(crate) motif_metal_ligand_mask: Vec<bool>,
    pub(crate) motif_binuclear_ligand_mask: Vec<bool>,
    pub(crate) refuted_3d_metal_spans: Vec<(&'static str, ConstructSpan1)>,
    #[cfg(test)]
    pub(crate) verified_3d_hx3h_spans: Vec<ConstructSpan1>,
    pub(crate) anchors: Vec<ProtectedCoreAnchor>,
    pub(crate) soluble_core_crop: SolubleCoreCropDto,
    pub(crate) tm_refutation: Tm3dRefutationOutcome,
    pub(crate) membrane_slabs_3d: super::crop_3d::DualTrackMembraneSlabs3d,
}

struct SpineMetalDisulfidePrep {
    motif_metal_ligand_mask: Vec<bool>,
    motif_binuclear_ligand_mask: Vec<bool>,
    refuted_3d_metal_spans: Vec<(&'static str, ConstructSpan1)>,
    #[cfg(test)]
    verified_3d_hx3h_spans: Vec<ConstructSpan1>,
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
    disulfide_register_untrusted_mask: Option<&'a [bool]>,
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
    // PV3DCOF1 holo ligands, respecting `native_residues` and local-register confidence) guards 1D
    // apo metal motif corroboration against stealing interleaved cross-partner disulfides.
    let native_res = (!inp.proj.is_identity).then_some(inp.p3d_ctx.active_3d_residues());
    let sg_disulfide_cys_mask = pvault_3d::hse::detect_covalent_sg_disulfide_cys_mask(
        &pvault_3d::HseSapInput {
            residues: Some(inp.seq_for_audit),
            polymer_gap_runs: gap_runs,
            chi_frame: Some(&inp.p3d_ctx.resolved_3d.ensemble.state0),
            native_residues: native_res,
            disulfide_register_untrusted_mask: inp.disulfide_register_untrusted_mask,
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
                #[cfg(test)]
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
        #[cfg(test)]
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
    append_3d_holo_metal_and_disulfide_anchors(inp, apo_mode, &mut prep);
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
            projection: None,
            afdb_disorder_track: None,
            owned_atom_seq: None,
            motif_metal_ligand_mask: Vec::new(),
            motif_binuclear_ligand_mask: Vec::new(),
            refuted_3d_metal_spans: Vec::new(),
            #[cfg(test)]
            verified_3d_hx3h_spans: Vec::new(),
            anchors: Vec::new(),
            soluble_core_crop: pvault_core::biophysics::compute_soluble_core_crop(
                PolypeptideSlice::full_length(&[]),
            ),
            tm_refutation: Tm3dRefutationOutcome::None,
            membrane_slabs_3d: super::crop_3d::DualTrackMembraneSlabs3d::default(),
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
        )
    }

    fn build_without_3d(
        construct_slice: PolypeptideSlice<'_>,
        metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
        seq_len_u16: u16,
        sp_override: SignalPeptideOverride,
    ) -> Self {
        let anchors: Vec<ProtectedCoreAnchor> = metal_spans
            .iter()
            .map(|s| ProtectedCoreAnchor::metal_cluster(s.start_pos, s.end_pos, seq_len_u16))
            .collect();
        let soluble_core_crop =
            compute_soluble_core_crop_with_anchors_and_sp(construct_slice, &anchors, sp_override);
        Self {
            sp_override,
            projection: None,
            afdb_disorder_track: None,
            owned_atom_seq: None,
            motif_metal_ligand_mask: Vec::new(),
            motif_binuclear_ligand_mask: Vec::new(),
            refuted_3d_metal_spans: Vec::new(),
            #[cfg(test)]
            verified_3d_hx3h_spans: Vec::new(),
            anchors,
            soluble_core_crop,
            tm_refutation: Tm3dRefutationOutcome::None,
            membrane_slabs_3d: super::crop_3d::DualTrackMembraneSlabs3d::default(),
        }
    }

    pub(crate) fn build_with_sp(
        construct_slice: PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        sp_override: SignalPeptideOverride,
    ) -> Self {
        Self::build_with_sp_and_propagated_metal(construct_slice, pre_resolved_3d, sp_override, &[])
    }

    pub(crate) fn build_with_sp_and_propagated_metal(
        construct_slice: PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        sp_override: SignalPeptideOverride,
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
            return Self::build_without_3d(construct_slice, &metal_spans, seq_len_u16, sp_override);
        };

        let atoms0 = &p3d_ctx.atoms0;
        let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
        let proj = AtomConstructProjection::build(p3d_ctx, construct_residues);
        let owned_atom_seq = (!proj.is_identity)
            .then(|| build_overlaid_atom_residues(p3d_ctx, &proj, construct_residues));
        let seq_for_audit = owned_atom_seq.as_deref().unwrap_or(construct_residues);

        let disulfide_register_untrusted =
            proj.build_disulfide_register_untrusted_atom_mask(p3d_ctx, construct_residues, None);
        let SpineMetalDisulfidePrep {
            motif_metal_ligand_mask,
            motif_binuclear_ligand_mask,
            refuted_3d_metal_spans,
            #[cfg(test)]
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
            disulfide_register_untrusted_mask: disulfide_register_untrusted.as_deref(),
        });

        let primary_tm_track = super::crop_3d::Tm3dTemplateTrack {
            p3d_ctx,
            proj: &proj,
        };
        let afdb_tm_track =
            afdb_disorder_track
                .as_ref()
                .map(|afdb| super::crop_3d::Tm3dTemplateTrack {
                    p3d_ctx: afdb.p3d.as_ref(),
                    proj: &afdb.projection,
                });
        let membrane_slabs_3d = super::crop_3d::DualTrackMembraneSlabs3d::build(
            Some((primary_tm_track, Some(seq_for_audit))),
            afdb_tm_track.map(|t| (t, None)),
        );

        let (mut soluble_core_crop, tm_refutation) = build_spine_crop_with_3d_tm_guard(
            construct_slice,
            &anchors,
            (atoms0, gap_runs),
            &proj,
            (&membrane_slabs_3d, Some(primary_tm_track)),
            sp_override,
        );
        let disorder_track = build_spine_disorder_track(
            p3d_ctx,
            &proj,
            afdb_disorder_track.as_ref(),
            vetted_cofactor_contacts,
        );
        super::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            &mut soluble_core_crop,
            construct_residues.len(),
            disorder_track,
            &anchors,
            None,
        );
        Self {
            sp_override,
            projection: Some(proj),
            afdb_disorder_track,
            owned_atom_seq,
            motif_metal_ligand_mask,
            motif_binuclear_ligand_mask,
            refuted_3d_metal_spans,
            #[cfg(test)]
            verified_3d_hx3h_spans,
            anchors,
            soluble_core_crop,
            tm_refutation,
            membrane_slabs_3d,
        }
    }
}

fn build_spine_disorder_track<'a>(
    p3d_ctx: &'a PrecomputedCluster3d,
    proj: &'a AtomConstructProjection,
    afdb_disorder_track: Option<&'a AfdbDisorderTrack>,
    vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
) -> super::crop_3d::DisorderTemplateTrack<'a> {
    if let Some(afdb) = afdb_disorder_track {
        super::crop_3d::DisorderTemplateTrack {
            disorder_p3d: afdb.p3d.as_ref(),
            disorder_proj: &afdb.projection,
            primary_for_reconcile: Some(super::crop_3d::PrimaryCofactorRef { p3d_ctx, proj }),
            vetted_cofactor_contacts,
        }
    } else {
        super::crop_3d::DisorderTemplateTrack::single_track(p3d_ctx, proj)
            .with_vetted_cofactors(vetted_cofactor_contacts)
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
    pub(crate) disulfide_register_untrusted_mask: Option<&'a [bool]>,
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
        disulfide_register_untrusted_mask: inp.disulfide_register_untrusted_mask,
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

/// Maximum candidate TM span count supported by the 1-byte `atom_tm_owner` mask (`0..254`,
/// reserving `u8::MAX` as `NON_TM_ATOM`); chains exceeding 254 TM spans abstain cleanly.
const MAX_3D_TM_BURIAL_SPANS: usize = 254;
const NON_TM_ATOM_OWNER: u8 = u8::MAX;

/// Collects all candidate `TransmembraneHelix` spans from `crop.topology_spans` sorted by start,
/// strictly abstaining (returning empty) whenever any `SignalPeptide` span is present so Type-I
/// secreted membrane receptors are never falsely refuted (`RW-6`).
pub(super) fn collect_non_signal_tm_spans(
    crop: &SolubleCoreCropDto,
) -> Vec<pvault_core::biophysics::TopologySpanDto> {
    let mut out = Vec::new();
    for &s in &crop.topology_spans {
        match s.kind {
            pvault_core::biophysics::TopologySpanKind::SignalPeptide => return Vec::new(),
            pvault_core::biophysics::TopologySpanKind::TransmembraneHelix => out.push(s),
            pvault_core::biophysics::TopologySpanKind::CoiledCoil
            | pvault_core::biophysics::TopologySpanKind::LowComplexityIdr => {}
        }
    }
    out.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    out
}

fn collect_mapped_span_atoms(
    span_1based: ConstructSpan1,
    atom_count: usize,
    proj: &AtomConstructProjection,
) -> Vec<usize> {
    let tm_s = span_1based.start_1based();
    let tm_e = span_1based.end_1based();
    let span_len = usize::from(tm_e.saturating_sub(tm_s)) + 1;
    let mut mapped = Vec::with_capacity(span_len);
    for pos_1b in tm_s..=tm_e {
        if let Some(a_idx) = proj.construct_to_atom_usize(usize::from(pos_1b.saturating_sub(1)))
            && a_idx < atom_count
        {
            mapped.push(a_idx);
        }
    }
    mapped
}

/// Evaluates whether candidate TM span `tm_idx` is a buried soluble-core internal helix rather
/// than a genuine transmembrane helix (`RW-6`, `INV-AUDIT-3D-SLAB-SSOT-3`):
/// - Refutes spans contradicted by a confirmed 3D `BetaOmp` β-barrel.
/// - Unconditionally protects spans corroborated by the single `pvault-3d::membrane_slab` SSOT
///   (`AlphaTm` bilayer slab).
/// - Requires internal position (`start > 35`, `end + 15 < seq_len`, `atoms.len() >= 40`),
///   borderline Hessa energy (`peak_score < 2.50`), and `>= 70%` 3D atom mapping.
/// - Counts 10.0 A Ca neighbors (`polymer_sep > 2`) across non-TM soluble atoms AND span
///   `tm_idx`'s own intra-helix atoms (`atom_tm_owner[a_j] == NON_TM_ATOM_OWNER || == tm_idx`),
///   strictly excluding OTHER TM spans so `tm == 1` preserves bit-identical `>= 14.0` calibration
///   while multi-pass TM bundles never inflate soluble-core burial density.
#[expect(
    clippy::cast_precision_loss,
    reason = "19-aa TM span atom count fits exactly in f32 mantissa"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "caller guarantees tm_idx < tm_spans.len() <= MAX_3D_TM_BURIAL_SPANS (254) < u8::MAX"
)]
fn is_internal_tm_span_buried_in_globular_3d(
    seq_len: usize,
    tm_idx: usize,
    span: pvault_core::biophysics::TopologySpanDto,
    mapped_atoms: &[usize],
    atom_tm_owner: &[u8],
    (atoms, gap_runs): (
        &[pvault_3d::nerf::BackboneResidueAtoms],
        &[pvault_3d::PolymerGapRun],
    ),
) -> bool {
    let tm_s = span.span.start_1based();
    let tm_e = span.span.end_1based();
    if span.peak_score >= 2.50
        || tm_s <= 35
        || usize::from(tm_e).saturating_add(15) >= seq_len
        || atoms.len() < 40
    {
        return false;
    }
    let span_len = usize::from(tm_e.saturating_sub(tm_s)) + 1;
    if mapped_atoms.len().saturating_mul(10) < span_len.saturating_mul(7) {
        return false;
    }
    let self_owner = tm_idx as u8;
    let mut total_neighbors = 0usize;
    for &a_i in mapped_atoms {
        let ca_i = atoms[a_i].ca;
        for (a_j, atom_j) in atoms.iter().enumerate() {
            let owner = atom_tm_owner[a_j];
            if owner != NON_TM_ATOM_OWNER && owner != self_owner {
                continue;
            }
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
    slab_ctx: (
        &super::crop_3d::DualTrackMembraneSlabs3d,
        Option<super::crop_3d::Tm3dTemplateTrack<'_>>,
    ),
    sp_override: SignalPeptideOverride,
) -> (SolubleCoreCropDto, Tm3dRefutationOutcome) {
    let (membrane_slabs, primary_track) = slab_ctx;
    let construct_residues = construct_slice.residues();
    let crop = compute_soluble_core_crop_with_anchors_and_sp(construct_slice, anchors, sp_override);
    let tm_spans = collect_non_signal_tm_spans(&crop);
    if tm_spans.is_empty() || tm_spans.len() > MAX_3D_TM_BURIAL_SPANS {
        return (crop, Tm3dRefutationOutcome::None);
    }
    let atoms = atoms_and_gaps.0;
    let mapped_spans: Vec<Vec<usize>> = tm_spans
        .iter()
        .map(|s| collect_mapped_span_atoms(s.span, atoms.len(), proj))
        .collect();
    let mut atom_tm_owner = vec![NON_TM_ATOM_OWNER; atoms.len()];
    for (idx, mapped) in mapped_spans.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "guarded above: tm_spans.len() <= MAX_3D_TM_BURIAL_SPANS (254) < u8::MAX"
        )]
        let owner_tag = idx as u8;
        for &a_idx in mapped {
            if a_idx < atom_tm_owner.len() {
                atom_tm_owner[a_idx] = owner_tag;
            }
        }
    }
    let mut kept: Vec<pvault_core::biophysics::TopologySpanDto> =
        Vec::with_capacity(tm_spans.len());
    for (idx, &span) in tm_spans.iter().enumerate() {
        if membrane_slabs.span_contradicted_by_beta_barrel(span.span) {
            continue;
        }
        let slab_corroborated =
            membrane_slabs.span_corroborated_by_alpha_slab(span.span, primary_track);
        if slab_corroborated
            || !is_internal_tm_span_buried_in_globular_3d(
                construct_residues.len(),
                idx,
                span,
                &mapped_spans[idx],
                &atom_tm_owner,
                atoms_and_gaps,
            )
        {
            kept.push(span);
        }
    }
    if kept.len() == tm_spans.len() {
        (crop, Tm3dRefutationOutcome::None)
    } else if kept.is_empty() {
        (
            compute_soluble_core_crop_ignoring_tm_with_sp(construct_slice, anchors, sp_override),
            Tm3dRefutationOutcome::All,
        )
    } else {
        let rebuilt = pvault_core::biophysics::compute_soluble_core_crop_with_request(
            &pvault_core::biophysics::SolubleCoreCropRequest {
                slice: construct_slice,
                explicit_anchors: anchors,
                sp_override,
                intent: ConstructCompartmentIntent::Cytosolic,
                tm_override: pvault_core::biophysics::TmSpanOverride::Corroborated3d(&kept),
            },
        );
        (rebuilt, Tm3dRefutationOutcome::Partial)
    }
}

struct Hx3hCorroborationOut<'a> {
    sg_disulfide_cys_mask: &'a [bool],
    motif_metal_ligand_mask: &'a mut [bool],
    #[cfg(test)]
    verified_3d_hx3h_spans: &'a mut Vec<ConstructSpan1>,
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
        #[cfg(test)]
        if let Some(sp) = ConstructSpan1::from_raw_1based(s_1b, e_1b) {
            out.verified_3d_hx3h_spans.push(sp);
        }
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
    refuted_3d_metal_spans: &'a mut Vec<(&'static str, ConstructSpan1)>,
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

pub(crate) fn any_atom_is_covalent_sg_disulfide(
    atoms: &[usize],
    sg_disulfide_cys_mask: &[bool],
) -> bool {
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
        let span1 = ConstructSpan1::from_raw_1based(span.start_pos, span.end_pos);
        match select_span_3d_metal_atoms(construct_residues, span, proj, atoms0) {
            MetalSpan3dSelection::Corroborated(chosen_atoms) => {
                if any_atom_is_covalent_sg_disulfide(&chosen_atoms, out.sg_disulfide_cys_mask) {
                    if let Some(sp) = span1 {
                        out.refuted_3d_metal_spans.push((span.motif_id, sp));
                    }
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
                if let Some(sp) = span1 {
                    out.refuted_3d_metal_spans.push((span.motif_id, sp));
                }
            }
            MetalSpan3dSelection::UnmodeledFallback(mapped_partial) => {
                if any_atom_is_covalent_sg_disulfide(&mapped_partial, out.sg_disulfide_cys_mask) {
                    if let Some(sp) = span1 {
                        out.refuted_3d_metal_spans.push((span.motif_id, sp));
                    }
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
    inp: &SpineMetalDisulfideInput<'_>,
    apo_mode: pvault_3d::hse::ApoMetalTrilaterationMode,
    prep: &mut SpineMetalDisulfidePrep,
) {
    let p3d_ctx = inp.p3d_ctx;
    let proj = inp.proj;
    let seq_len_u16 = inp.seq_len_u16;
    let atoms0 = &p3d_ctx.atoms0;
    let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let unmapped_mask = unmapped_atom_exclude_mask(proj, atoms0.len(), usize::from(seq_len_u16));
    let native_res = (!proj.is_identity).then_some(p3d_ctx.active_3d_residues());
    let (holo_metal_spans, disulfide_spans) =
        pvault_3d::hse::detect_3d_metal_and_disulfide_anchor_spans_with_input(
            &pvault_3d::HseSapInput {
                residues: Some(inp.seq_for_audit),
                topology_exclude_mask: unmapped_mask.as_deref(),
                motif_metal_ligand_mask: Some(&prep.motif_metal_ligand_mask),
                motif_binuclear_ligand_mask: Some(&prep.motif_binuclear_ligand_mask),
                polymer_gap_runs: gap_runs,
                chi_frame: Some(&p3d_ctx.resolved_3d.ensemble.state0),
                native_residues: native_res,
                disulfide_register_untrusted_mask: inp.disulfide_register_untrusted_mask,
                apo_metal_trilateration_mode: apo_mode,
                ..pvault_3d::HseSapInput::new(atoms0)
            },
        );
    let anchors = &mut prep.anchors;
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

    fn build_cluster_spine_and_admitted<'a>(
        self,
        req: &Cluster3dConstructEvalRequest<'a>,
        construct_slice: PolypeptideSlice<'_>,
        p3d_ctx_arc: Arc<PrecomputedCluster3d>,
        afdb_disorder_track: Option<AfdbDisorderTrack>,
        has_sp: bool,
    ) -> (
        PrecomputedChainSpine,
        Vec<AdmittedDomainTemplate<'a>>,
        Vec<pvault_core::types::CentroidCol0>,
    ) {
        let p3d_ctx = p3d_ctx_arc.as_ref();
        let seq_len = req.construct_residues.len();
        let holo = self.resolve_validated_chain_holo_cofactors(
            req.construct_residues,
            Some(p3d_ctx),
            afdb_disorder_track.as_ref().map(|t| t.p3d.as_ref()),
            &[],
            crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                has_sp,
            ),
        );
        let spine_core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d: Some(p3d_ctx),
            afdb_disorder_track,
            sp_override: SignalPeptideOverride::Predicted,
            propagated_metal_cys_construct_indices: &holo.propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts: holo.vetted_construct_contacts.as_ref(),
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        let mut cc_mask = vec![false; seq_len];
        spine_core
            .soluble_core_crop
            .mark_canonical_coiled_coil_heptad_mask(req.construct_residues, &mut cc_mask);
        let projected_contacts = self.project_cluster_vetted_contacts(
            req,
            p3d_ctx,
            holo.vetted_construct_contacts.as_ref(),
            holo.vetted_primary_atom_contacts.as_ref(),
        );
        let proj = spine_core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_ctx, req.construct_residues));
        let surface_eligible =
            proj.has_sufficient_surface_3d_coverage(p3d_ctx, req.construct_residues);
        let admitted = DomainTopologySpan::from_segments_0based(&[(0, seq_len)], seq_len)
            .into_iter()
            .map(|topology| AdmittedDomainTemplate {
                topology,
                residue_map: DomainResidueMap::identity(seq_len),
                p3d: Arc::clone(&p3d_ctx_arc),
                proj: proj.clone(),
                afdb_disorder_track: spine_core.afdb_disorder_track.clone(),
                holo: None,
                provenance_segments: Vec::new(),
                evo: req.rescue_spec.map(|(cp, h, ..)| DomainEvoView {
                    clade_profile: cp,
                    hoisted: h,
                    aligned_cols: None,
                }),
                surface_eligible,
                from_primary_spine: true,
            })
            .collect();
        let spine = PrecomputedChainSpine {
            matched_motifs: Vec::new(),
            pre_resolved_3d: Some(p3d_ctx_arc),
            secondary_experimental_ref: None,
            core: spine_core,
            quaternary_interface_mask: FrameMask::from_vec(cc_mask),
            interchain_3d_mask: FrameMask::falses(seq_len),
            interchain_disulfide_mask: FrameMask::falses(seq_len),
            cofactor_pocket_mask: FrameMask::from_vec(holo.cofactor_pocket_mask),
            vetted_cofactor_contacts: holo.vetted_construct_contacts,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
            propagated_metal_cys_construct_indices: holo.propagated_metal_cys_construct_indices,
            verified_3d_cofactors: holo.verified_cofactors,
            verified_3d_cofactor_spans: holo.verified_cofactor_spans,
            has_shared_3d_co_complex: false,
        };
        (spine, admitted, projected_contacts)
    }

    /// Executes a unified single-pass 3D surface, cofactor, and optional PROSS/SERp rescue evaluation
    /// for a cluster-scoped construct by delegating directly to the canonical `1..=N` evaluator
    /// (`INV-AUDIT-PARITY-3`, `INV-W3-UNIFIED-N1-NGE2-5`).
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
                monomer_pref:
                    pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
            });
        let Some(p3d_ctx_arc) = resolved_templates.primary_3d else {
            return build_no_3d_cluster_construct_audit(req, construct_slice);
        };
        let seq_len = req.construct_residues.len();
        let has_sp = pvault_core::biophysics::has_construct_signal_peptide(
            construct_slice,
            SignalPeptideOverride::Predicted,
        );
        let (spine, admitted, projected_contacts) = self.build_cluster_spine_and_admitted(
            req,
            construct_slice,
            p3d_ctx_arc,
            resolved_templates.afdb_disorder_track,
            has_sp,
        );
        let soluble_core_crop = spine.core.soluble_core_crop.clone();
        let resolved_3d_mask = ChainStructuralModel::compute_resolved_3d_mask(&admitted, seq_len);
        let cleavage_opts = CleavageEvalOptions {
            sp_override: spine.core.sp_override,
            ..CleavageEvalOptions::default()
        };
        let cargo_cleavage_profile = evaluate_cleavage_and_mature_profile_with_options(
            construct_slice,
            req.intent,
            cleavage_opts,
        );
        let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::with_p3d_and_policy(
            self.0.structure_vault().cloned(),
            self.active_taxonomy_arc(),
            pvault_query::service::structure3d::AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );
        let unified = self.evaluate_chain_domains_surface_and_rescue(
            admitted,
            &UnifiedDomain3dEvalInput {
                construct_slice,
                intent: req.intent,
                include_rescue: req.rescue_spec.is_some(),
                vault_name: None,
                rescue_caps: req.rescue_spec.map_or((8, 4), |(_, _, mm, mp)| (mm, mp)),
                spine: &spine,
                cargo_cleavage_profile: &cargo_cleavage_profile,
                cleavage_opts,
                active_crop: &soluble_core_crop,
                has_signal_peptide: has_sp,
                antibody_ig_v: crate::linkers_orthologs::has_imgt_v_domain_framework_triad(
                    req.construct_residues,
                ),
                topology_class: classify_crop_tm_topology(
                    &soluble_core_crop,
                    spine.core.membrane_slabs_3d.has_omp_beta_barrel_3d,
                ),
                labeled_domains: &[],
                pdom: PdomCompletenessContext::default(),
                resolved_3d_mask,
                single_track_fold_authority: None,
                suite: crate::diagnostics::AuditSuiteRequest::StandardOnly,
            },
            &mut mpnn_cache,
        );
        let construct_rescue = req.rescue_spec.map(|_| {
            rescue_outcomes_to_report_dto(
                unified.pross_outcome,
                unified.serp_outcome,
                unified.rescue_meta,
            )
        });
        PreparedCluster3dConstructAudit {
            bound_cofactors: unified.structural_model.verified_3d_cofactors,
            cofactor_contact_positions: projected_contacts,
            surface_audit: unified.structural_model.surface_audit,
            construct_rescue,
            soluble_core_crop,
        }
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

    #[cfg(test)]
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

    #[cfg(test)]
    pub(crate) fn compute_chain_3d_surface_and_contacts_with_spine(
        precomputed_3d: Option<&PrecomputedCluster3d>,
        construct_slice: PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        spine_core: &PrecomputedChainSpineCore,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let construct_residues = construct_slice.residues();
        let seq_len = construct_residues.len();
        let proj = spine_core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_ctx, construct_residues));
        if !proj.has_sufficient_surface_3d_coverage(p3d_ctx, construct_residues) {
            return Chain3dSurfaceAndContacts::default();
        }
        let active_crop = &spine_core.soluble_core_crop;
        let cleavage_opts = CleavageEvalOptions {
            sp_override: spine_core.sp_override,
            ..CleavageEvalOptions::default()
        };
        let cleavage = evaluate_cleavage_and_mature_profile_with_options(
            construct_slice,
            intent,
            cleavage_opts,
        );
        let topo_class = classify_crop_tm_topology(
            active_crop,
            spine_core.membrane_slabs_3d.has_omp_beta_barrel_3d,
        );
        let has_sp = active_crop.signal_peptide_cleavage_pos.is_some();
        let (full_topo_mask, full_dipole_mask) = build_surface_and_dipole_masks_for_bounds(
            active_crop,
            seq_len,
            intent,
            topo_class,
            SurfaceEvalBounds::from_has_signal_peptide(has_sp),
        );
        let (full_sp_tm_mask, _) = active_crop.build_surface_and_dipole_exclusion_masks(seq_len);
        let p3d_arc = clone_p3d_for_test(p3d_ctx);
        let mut spine = PrecomputedChainSpine::empty_short_circuit(seq_len);
        spine.pre_resolved_3d = Some(Arc::clone(&p3d_arc));
        spine.core = spine_core.clone();
        spine.quaternary_interface_mask = FrameMask::from_vec(quaternary_interface_mask.to_vec());
        let shared = UnifiedWindowEvalShared {
            construct_residues,
            spine: &spine,
            full_topo_mask: &full_topo_mask,
            full_dipole_mask: &full_dipole_mask,
            full_sp_tm_mask: &full_sp_tm_mask,
            labeled_domains: &[],
            pdom_bounds: PdomBoundsPresence::Absent,
            is_composite_windows: false,
            bounds: resolve_chain_span_bounds_from_stage1(
                construct_slice,
                &cleavage,
                active_crop,
                intent,
                cleavage_opts,
            ),
            intent,
            has_signal_peptide: has_sp,
            collect_raw_tail: active_crop.crop_applied
                && intent != ConstructCompartmentIntent::Membrane
                && !active_crop.has_any_transmembrane_span(),
            single_track_fold_authority: None,
        };
        let Some(topology) = DomainTopologySpan::from_segments_0based(&[(0, seq_len)], seq_len)
        else {
            return Chain3dSurfaceAndContacts::default();
        };
        let dom = AdmittedDomainTemplate {
            topology,
            residue_map: DomainResidueMap::identity(seq_len),
            p3d: p3d_arc,
            proj,
            afdb_disorder_track: spine_core.afdb_disorder_track.clone(),
            holo: None,
            provenance_segments: Vec::new(),
            evo: None,
            surface_eligible: true,
            from_primary_spine: true,
        };
        let mut acc = Domain3dEvalAccumulators::for_spine(
            &spine,
            false,
            seq_len,
            DomainCompleteness::NotApplicable,
        );
        let no_reader: Option<
            &pvault_storage::p3d::StructureVaultReader<pvault_storage::backend::LocalMmapStorage>,
        > = None;
        let step = evaluate_single_admitted_domain(no_reader, dom, &shared, &mut acc);
        let surface_audit = std::mem::take(&mut acc.surf_acc)
            .finalize_with_single_meta(step.single_meta.as_ref().map(|(a, c)| (a.as_ref(), *c)));
        Chain3dSurfaceAndContacts {
            surface_audit: Some(surface_audit),
            domain_completeness: acc.domain_completeness,
            raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
            cached_active_hse: Some(step.projected.per_res_hse),
            construct_topo_mask: FrameMask::from_vec(full_topo_mask),
            atom_topo_mask: step.projected.atom_topo_mask,
            projection: Some(step.projected.projection),
        }
    }
}

/// Cohesive input descriptor for [`detect_putative_lowres_conserved_disulfides`]
/// (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
pub(crate) struct PutativeLowResDisulfideInput<'a> {
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) local_residues: &'a [Residue],
    pub(crate) proj: &'a AtomConstructProjection,
    pub(crate) per_res: &'a [pvault_3d::ResidueSpatialHotspot],
    pub(crate) atom_topo_mask: &'a [bool],
    pub(crate) atom_interface_mask: &'a [bool],
    pub(crate) disulfide_register_untrusted_mask: Option<&'a [bool]>,
    pub(crate) msa_conservation: Option<MsaAtomConservationCtx<'a>>,
    pub(crate) labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    pub(crate) residue_map: Option<&'a DomainResidueMap>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) has_signal_peptide: bool,
}

const LOWRES_DISULFIDE_MIN_RESOLUTION_A: f32 = 2.2;
const LOWRES_DISULFIDE_MAX_EXACT_PCT_ID: u8 = 98;
const PUTATIVE_DISULFIDE_CA_CUTOFF_SQ: f32 = 7.5 * 7.5;
const PUTATIVE_DISULFIDE_CB_CUTOFF_SQ: f32 = 6.0 * 6.0;
const PUTATIVE_DISULFIDE_MIN_SEQ_SEP: u16 = 4;
const PUTATIVE_DISULFIDE_IG_MIN_SEQ_SEP: u16 = 40;
const PUTATIVE_DISULFIDE_MIN_CLADE_CYS_FREQ: f32 = 0.95;
const PUTATIVE_DISULFIDE_MIN_CLADE_OCC: f32 = 0.50;
const PUTATIVE_DISULFIDE_MIN_NON_GAP_COUNT: u32 = 5;

struct EligiblePutativeCys {
    pos1: ConstructPos1,
    ca: [f32; 3],
    cb: [f32; 3],
    is_exposed: bool,
    is_clade_conserved: bool,
}

#[inline]
fn dist_sq_finite_3d(a: [f32; 3], b: [f32; 3]) -> Option<f32> {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let sq = dx * dx + dy * dy + dz * dz;
    sq.is_finite().then_some(sq)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped non-negative distance in [0.0, 100.0] A scaled by 1000 fits losslessly in u32"
)]
fn dist_milli_u32(dist_a: f32) -> u32 {
    (dist_a.clamp(0.0, 100.0) * 1000.0).round() as u32
}

#[inline]
fn share_same_ig_v_or_c1_domain(
    labeled_domains: &[crate::linkers_orthologs::LabeledDomainSpan],
    pos_i: ConstructPos1,
    pos_j: ConstructPos1,
) -> bool {
    labeled_domains.iter().any(|dom| {
        dom.family_name
            .as_deref()
            .is_some_and(crate::linkers_orthologs::is_ig_v_or_c1_pfam_family_name)
            && dom.span.contains(pos_i)
            && dom.span.contains(pos_j)
    })
}

fn is_deeply_conserved_clade_cys(
    msa_opt: Option<MsaAtomConservationCtx<'_>>,
    local_q: usize,
) -> bool {
    let Some(msa) = msa_opt else {
        return false;
    };
    let neff = msa.clade_profile.neff;
    if !neff.is_finite() || neff < CLADE_MIN_NEFF {
        return false;
    }
    let Some(c0) = msa.aligned_query_cols.get(local_q).copied().flatten() else {
        return false;
    };
    let Some(col) = msa.clade_profile.columns.get(c0.as_usize()) else {
        return false;
    };
    col.non_gap_count >= PUTATIVE_DISULFIDE_MIN_NON_GAP_COUNT
        && col.occupancy.is_finite()
        && col.occupancy >= PUTATIVE_DISULFIDE_MIN_CLADE_OCC
        && col.aa_frequencies[Residue::C.as_usize()] >= PUTATIVE_DISULFIDE_MIN_CLADE_CYS_FREQ
}

fn collect_eligible_putative_cys(
    inp: &PutativeLowResDisulfideInput<'_>,
) -> Vec<EligiblePutativeCys> {
    let atoms = &inp.p3d_ctx.atoms0;
    let mut eligible: Vec<EligiblePutativeCys> = Vec::new();
    for (local_q, &res) in inp.local_residues.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        let Some(a_idx) = inp.proj.construct_to_atom_usize(local_q) else {
            continue;
        };
        let (Some(atom), Some(spot)) = (atoms.get(a_idx), inp.per_res.get(a_idx)) else {
            continue;
        };
        if inp.atom_topo_mask.get(a_idx).copied().unwrap_or(false)
            || inp.atom_interface_mask.get(a_idx).copied().unwrap_or(false)
            || inp
                .disulfide_register_untrusted_mask
                .and_then(|m| m.get(a_idx).copied())
                .unwrap_or(false)
        {
            continue;
        }
        let is_exposed = match spot.cys_redox_state {
            Some(pvault_3d::CysRedoxState::ExposedFreeThiol) => true,
            Some(pvault_3d::CysRedoxState::BuriedFreeThiol) => false,
            _ => continue,
        };
        let Some(pos1) = inp.residue_map.map_or_else(
            || ConstructPos1::try_from_usize(local_q.saturating_add(1)),
            |rm| rm.local_to_construct1(local_q),
        ) else {
            continue;
        };
        let ca = atom.ca;
        let cb = pvault_3d::state3di::resolve_residue_cb(atom);
        if !ca.iter().all(|v| v.is_finite()) || !cb.iter().all(|v| v.is_finite()) {
            continue;
        }
        eligible.push(EligiblePutativeCys {
            pos1,
            ca,
            cb,
            is_exposed,
            is_clade_conserved: is_deeply_conserved_clade_cys(inp.msa_conservation, local_q),
        });
    }
    eligible
}

/// Deterministically resolves putative conserved intrachain disulfide pairs on lower-resolution
/// (`> 2.2 Å`) or homolog (`< 98%` ID) templates without fabricating covalent bonds in
/// `disulfide_pairs` (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`; Petersen et al. 1999
/// *Protein Eng.* 12:535-548; Weik et al. 2000 *PNAS* 97:623-628).
#[must_use]
pub(crate) fn detect_putative_lowres_conserved_disulfides(
    inp: &PutativeLowResDisulfideInput<'_>,
) -> Vec<PutativeConservedDisulfidePair> {
    let cov = inp.proj.projected_identity_and_coverage(
        inp.p3d_ctx.active_3d_residues(),
        inp.local_residues,
        0,
    );
    let is_lowres = inp
        .p3d_ctx
        .resolved_3d
        .resolution_angstroms
        .is_some_and(|r| r.is_finite() && r > LOWRES_DISULFIDE_MIN_RESOLUTION_A);
    let is_homolog = cov.pct_id_1d < LOWRES_DISULFIDE_MAX_EXACT_PCT_ID;
    if !(is_lowres || is_homolog) {
        return Vec::new();
    }

    let eligible = collect_eligible_putative_cys(inp);
    if eligible.len() < 2 {
        return Vec::new();
    }

    let mut candidates: Vec<PutativeConservedDisulfidePair> = Vec::new();
    for i in 0..eligible.len() {
        for j in (i + 1)..eligible.len() {
            let (a, b) = if eligible[i].pos1 < eligible[j].pos1 {
                (&eligible[i], &eligible[j])
            } else {
                (&eligible[j], &eligible[i])
            };
            if !(a.is_exposed || b.is_exposed) {
                continue;
            }
            let sep = b.pos1.get().saturating_sub(a.pos1.get());
            if sep < PUTATIVE_DISULFIDE_MIN_SEQ_SEP {
                continue;
            }
            let (Some(ca_sq), Some(cb_sq)) =
                (dist_sq_finite_3d(a.ca, b.ca), dist_sq_finite_3d(a.cb, b.cb))
            else {
                continue;
            };
            if ca_sq > PUTATIVE_DISULFIDE_CA_CUTOFF_SQ || cb_sq > PUTATIVE_DISULFIDE_CB_CUTOFF_SQ {
                continue;
            }
            let in_same_ig_domain = sep >= PUTATIVE_DISULFIDE_IG_MIN_SEQ_SEP
                && share_same_ig_v_or_c1_domain(inp.labeled_domains, a.pos1, b.pos1);
            // Under reducing Cytosolic intent without a native signal peptide, restrict putative
            // low-res disulfide suppression strictly to canonical Ig V/C1-set domains so cytosolic
            // proteins (e.g. p53) never have free cysteines falsely suppressed as disulfides.
            if inp.intent == ConstructCompartmentIntent::Cytosolic
                && !inp.has_signal_peptide
                && !in_same_ig_domain
            {
                continue;
            }
            let conserved_pair =
                (a.is_clade_conserved && b.is_clade_conserved) || in_same_ig_domain;
            if !conserved_pair {
                continue;
            }
            candidates.push(PutativeConservedDisulfidePair {
                res_i_1based: a.pos1,
                res_j_1based: b.pos1,
                ca_dist_a: ca_sq.sqrt(),
                cb_dist_a: cb_sq.sqrt(),
                res_i_exposed: a.is_exposed,
                res_j_exposed: b.is_exposed,
            });
        }
    }
    dedup_putative_lowres_conserved_disulfides(&mut candidates);
    candidates
}

/// Deterministically selects a 1-to-1 non-overlapping set of putative conserved disulfide pairs
/// ordered by ascending `(ca_dist_milli, cb_dist_milli, res_i_1based, res_j_1based)`, then sorts
/// the retained pairs by `(res_i_1based, res_j_1based)` (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
pub(crate) fn dedup_putative_lowres_conserved_disulfides(
    pairs: &mut Vec<PutativeConservedDisulfidePair>,
) {
    if pairs.is_empty() {
        return;
    }
    pairs.sort_unstable_by_key(|p| {
        (
            dist_milli_u32(p.ca_dist_a),
            dist_milli_u32(p.cb_dist_a),
            p.res_i_1based,
            p.res_j_1based,
        )
    });
    let mut used: Vec<ConstructPos1> = Vec::with_capacity(pairs.len().saturating_mul(2));
    let mut retained: Vec<PutativeConservedDisulfidePair> = Vec::with_capacity(pairs.len());
    for pair in pairs.drain(..) {
        if used.contains(&pair.res_i_1based) || used.contains(&pair.res_j_1based) {
            continue;
        }
        used.push(pair.res_i_1based);
        used.push(pair.res_j_1based);
        retained.push(pair);
    }
    retained.sort_unstable_by_key(|p| (p.res_i_1based, p.res_j_1based));
    *pairs = retained;
}

/// Collects untruncated 1-based construct coordinates of every `Cys` classified as
/// `DisulfideBridged` or `MetalCoordinated` in `per_res` (`INV-1.3`, `INV-COF-REDOX-RECONCILE-4`),
/// translating domain-local indices exclusively through `residue_map` when `Some`.
pub(crate) fn collect_untruncated_3d_redox_occupied_cys_with_map(
    local_residues: &[Residue],
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    residue_map: Option<&DomainResidueMap>,
) -> Vec<ConstructPos1> {
    let mut out = Vec::new();
    for (local_q, &res) in local_residues.iter().enumerate() {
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
            && let Some(pos1) = residue_map.map_or_else(
                || ConstructPos1::try_from_usize(local_q.saturating_add(1)),
                |rm| rm.local_to_construct1(local_q),
            )
        {
            out.push(pos1);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Collects untruncated 1-based construct coordinates of every `Cys` classified as
/// `DisulfideBridged` in `per_res` (`INV-W2A-NGLYC-OST-6`, `INV-1.3`).
pub(crate) fn collect_untruncated_3d_disulfide_bonded_cys_with_map(
    local_residues: &[Residue],
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    residue_map: Option<&DomainResidueMap>,
) -> Vec<ConstructPos1> {
    let mut out = Vec::new();
    for (local_q, &res) in local_residues.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        if let Some(a_idx) = proj.construct_to_atom_usize(local_q)
            && let Some(spot) = per_res.get(a_idx)
            && spot.cys_redox_state == Some(pvault_3d::CysRedoxState::DisulfideBridged)
            && let Some(pos1) = residue_map.map_or_else(
                || ConstructPos1::try_from_usize(local_q.saturating_add(1)),
                |rm| rm.local_to_construct1(local_q),
            )
        {
            out.push(pos1);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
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

// ============================================================================
// Stage 3.3: Unified `0..=N` Surface, Holo, Cys & PROSS/SERp Rescue Evaluator
// ============================================================================

/// Closed 1-byte indicator of whether Phase 0B `PVDOM23` canonical Pfam length bounds
/// overlapped the construct (`INV-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum PdomBoundsPresence {
    #[default]
    Absent = 0,
    CanonicalBounds = 1,
}

const _: () = assert!(core::mem::size_of::<PdomBoundsPresence>() == 1);

impl PdomBoundsPresence {
    #[inline]
    #[must_use]
    pub(crate) const fn from_bool(has_bounds: bool) -> Self {
        if has_bounds {
            Self::CanonicalBounds
        } else {
            Self::Absent
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_present(self) -> bool {
        matches!(self, Self::CanonicalBounds)
    }
}

/// Bundled Phase 0B `PVDOM23` domain completeness and canonical-bounds presence passed into
/// Stage 3.3 (`INV-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PdomCompletenessContext {
    pub(crate) completeness: DomainCompleteness,
    pub(crate) bounds_presence: PdomBoundsPresence,
}

/// Input for Stage 3.3 unified `0..=N` surface/holo/cys/rescue evaluation
/// (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-CLEAVAGE-CROP-SSOT-6`).
pub(crate) struct UnifiedDomain3dEvalInput<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) include_rescue: bool,
    pub(crate) vault_name: Option<&'a str>,
    pub(crate) rescue_caps: (usize, usize),
    pub(crate) spine: &'a PrecomputedChainSpine,
    pub(crate) cargo_cleavage_profile: &'a CleavageMatureProfileDto,
    pub(crate) cleavage_opts: CleavageEvalOptions,
    pub(crate) active_crop: &'a SolubleCoreCropDto,
    pub(crate) has_signal_peptide: bool,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: ChainTopologyClass,
    pub(crate) labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    pub(crate) pdom: PdomCompletenessContext,
    pub(crate) resolved_3d_mask: FrameMask<Construct>,
    pub(crate) single_track_fold_authority: Option<GlobularFoldAuthority>,
    pub(crate) suite: crate::diagnostics::AuditSuiteRequest,
}

/// Unified Stage 3.3 output replacing separate single-template and `composite_3d.rs` paths.
pub(crate) struct UnifiedDomain3dOutcome {
    pub(crate) structural_model: ChainStructuralModel,
    pub(crate) pross_outcome:
        RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) rescue_meta: Option<RescueReportMeta>,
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

/// Resolves mature raw, target-core, and optional cropped mature bounds directly from Stage 1's
/// `cargo_cleavage_profile` without re-evaluating uncropped cargo cleavage
/// (`INV-W3-CLEAVAGE-CROP-SSOT-6`).
fn resolve_chain_span_bounds_from_stage1(
    construct_slice: PolypeptideSlice<'_>,
    cargo_cleavage_profile: &CleavageMatureProfileDto,
    active_crop: &SolubleCoreCropDto,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
) -> ChainSpanBounds {
    let seq_len = construct_slice.len();
    let mature_raw = span_to_0based_bounds(cargo_cleavage_profile.mature_span, seq_len);
    let target_core = span_to_0based_bounds(cargo_cleavage_profile.target_core_span, seq_len);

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

    #[cfg(test)]
    pub(crate) fn finalize(self) -> ChainSurfaceAuditDto {
        self.finalize_with_single_meta(None)
    }

    pub(crate) fn finalize_with_single_meta(
        mut self,
        single_meta: Option<(&PrecomputedCluster3d, Option<u8>)>,
    ) -> ChainSurfaceAuditDto {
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
        let (template_accession, template_source, template_coverage_pct, projected_domains) =
            if let Some((p3d, cov_pct)) = single_meta {
                (
                    p3d.resolved_3d.primary_accession.clone(),
                    p3d.resolved_3d.structure_source,
                    cov_pct,
                    Vec::new(),
                )
            } else {
                let primary_domain = self.projected_domains.iter().max_by_key(|d| {
                    (
                        d.mapped_residues,
                        d.identity_pct,
                        std::cmp::Reverse(d.query_span.start_1based()),
                    )
                });
                let acc = primary_domain.and_then(|d| {
                    (d.template_accession != "unknown").then(|| d.template_accession.clone())
                });
                let src = primary_domain.and_then(|d| d.template_source);
                (acc, src, None, self.projected_domains)
            };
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
            template_coverage_pct,
            projected_domains,
        }
    }
}

#[derive(Default)]
struct Domain3dEvalAccumulators {
    verified_3d_cofactors: Vec<CofactorCode>,
    verified_3d_cofactor_spans: Vec<VerifiedHoloCofactor>,
    vetted_cofactor_contacts: VettedCofactorContactsBuf,
    cofactor_pocket_mask: Vec<bool>,
    surf_acc: CompositeSurfaceAccumulator,
    domain_completeness: DomainCompleteness,
    raw_non_titratable_cys_masked: u16,
    cropped_non_titratable_cys_masked: u16,
    raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    raw_tail_buried_free_cysteines_count: u16,
    disulfide_bonded_cys_1based: Vec<ConstructPos1>,
    redox_occupied_cys_1based: Vec<ConstructPos1>,
    putative_lowres_conserved_disulfides: Vec<PutativeConservedDisulfidePair>,
}

impl Domain3dEvalAccumulators {
    fn for_spine(
        spine: &PrecomputedChainSpine,
        is_single_spine: bool,
        construct_len: usize,
        initial_domain_completeness: DomainCompleteness,
    ) -> Self {
        if is_single_spine {
            Self {
                verified_3d_cofactors: spine.verified_3d_cofactors.clone(),
                verified_3d_cofactor_spans: spine.verified_3d_cofactor_spans.clone(),
                vetted_cofactor_contacts: spine.vetted_cofactor_contacts.clone(),
                cofactor_pocket_mask: spine.cofactor_pocket_mask.as_bool_slice().to_vec(),
                domain_completeness: initial_domain_completeness,
                ..Self::default()
            }
        } else {
            Self {
                cofactor_pocket_mask: vec![false; construct_len],
                domain_completeness: initial_domain_completeness,
                ..Self::default()
            }
        }
    }
}

#[inline]
const fn domain_completeness_rank(dc: DomainCompleteness) -> u8 {
    match dc {
        DomainCompleteness::NotApplicable => 0,
        DomainCompleteness::Complete => 1,
        DomainCompleteness::TruncatedTemplateFallback { .. } => 2,
        DomainCompleteness::InteriorSseDeletion { .. } => 3,
        DomainCompleteness::TruncatedPdom { .. } => 4,
    }
}

/// Strict commutative and associative total-order merge for [`DomainCompleteness`] (`INV-2`):
/// `TruncatedPdom (4) > InteriorSseDeletion (3) > TruncatedTemplateFallback (2) > Complete (1) > NotApplicable (0)`.
pub(crate) fn merge_domain_completeness(
    cur: DomainCompleteness,
    incoming: DomainCompleteness,
) -> DomainCompleteness {
    let r_cur = domain_completeness_rank(cur);
    let r_inc = domain_completeness_rank(incoming);
    if r_inc > r_cur {
        return incoming;
    }
    if r_cur > r_inc {
        return cur;
    }
    match (cur, incoming) {
        (
            DomainCompleteness::TruncatedPdom {
                mapped_aa: m1,
                family_p10_aa: p10_1,
                family_p50_aa: p50_1,
            },
            DomainCompleteness::TruncatedPdom {
                mapped_aa: m2,
                family_p10_aa: p10_2,
                family_p50_aa: p50_2,
            },
        ) => {
            let lhs = u32::from(m2) * u32::from(p50_1.max(1));
            let rhs = u32::from(m1) * u32::from(p50_2.max(1));
            if lhs < rhs
                || (lhs == rhs
                    && (p50_2 > p50_1
                        || (p50_2 == p50_1 && (m2 < m1 || (m2 == m1 && p10_2 < p10_1)))))
            {
                incoming
            } else {
                cur
            }
        }
        (
            DomainCompleteness::InteriorSseDeletion {
                deleted_ss_aa: s1,
                deleted_run_aa: r1,
            },
            DomainCompleteness::InteriorSseDeletion {
                deleted_ss_aa: s2,
                deleted_run_aa: r2,
            },
        ) => {
            if (s2, r2) > (s1, r1) {
                incoming
            } else {
                cur
            }
        }
        (
            DomainCompleteness::TruncatedTemplateFallback {
                retained_aa: r1,
                domain_aa: d1,
            },
            DomainCompleteness::TruncatedTemplateFallback {
                retained_aa: r2,
                domain_aa: d2,
            },
        ) => {
            let lhs = u32::from(r2) * u32::from(d1.max(1));
            let rhs = u32::from(r1) * u32::from(d2.max(1));
            if lhs < rhs || (lhs == rhs && (d2 > d1 || (d2 == d1 && r2 < r1))) {
                incoming
            } else {
                cur
            }
        }
        _ => cur,
    }
}

/// Returns `true` iff a cysteine with 3D redox state `state` is non-titratable in Bjellqvist
/// `pI` under `intent` (`INV-TRUST-REDOX-1`): cytosolic reducing compartments leave structural
/// disulfides free/titratable and mask only metal-coordinated Cys (`Zn`-fingers, `Fe-S`), while
/// oxidizing `Secreted`/`Membrane` compartments mask both disulfide-bridged and metal-coordinated Cys.
#[inline]
pub(crate) const fn is_cys_non_titratable_for_intent(
    intent: ConstructCompartmentIntent,
    state: Option<pvault_3d::CysRedoxState>,
) -> bool {
    matches!(
        (intent, state),
        (_, Some(pvault_3d::CysRedoxState::MetalCoordinated))
            | (
                ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane,
                Some(pvault_3d::CysRedoxState::DisulfideBridged),
            )
    )
}

fn count_window_non_titratable_cys_in_bounds(
    construct_residues: &[Residue],
    residue_map: &DomainResidueMap,
    bounds: (usize, usize),
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    intent: ConstructCompartmentIntent,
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
                && is_cys_non_titratable_for_intent(intent, spot.cys_redox_state)
            {
                masked = masked.saturating_add(1);
            }
        }
    }
    masked
}

fn collect_window_raw_tail_free_cysteines(
    construct_residues: &[Residue],
    dom: &AdmittedDomainTemplate<'_>,
    shared: &UnifiedWindowEvalShared<'_>,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    disulfide_untrusted_mask: Option<&[bool]>,
    acc: &mut Domain3dEvalAccumulators,
) {
    let Some((crop_s0, crop_e0)) = shared.bounds.crop_span else {
        return;
    };
    let quat_iface = shared.spine.quaternary_interface_mask.as_bool_slice();
    for seg in dom.residue_map.segments() {
        let lo = seg.construct_start0.max(shared.bounds.target_core.0);
        let hi = seg.construct_end0().min(shared.bounds.target_core.1);
        if hi <= lo {
            continue;
        }
        for (full_q, &res) in construct_residues.iter().enumerate().take(hi).skip(lo) {
            if (crop_s0..crop_e0).contains(&full_q)
                || res != Residue::C
                || shared.full_sp_tm_mask.get(full_q).copied().unwrap_or(false)
            {
                continue;
            }
            let local_q = seg.local_start0 + (full_q - seg.construct_start0);
            let Some(a_idx) = dom.proj.construct_to_atom_usize(local_q) else {
                continue;
            };
            if disulfide_untrusted_mask.is_some_and(|m| m.get(a_idx).copied().unwrap_or(false)) {
                continue;
            }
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
            let in_iface = quat_iface.get(full_q).copied().unwrap_or(false);
            if !in_iface
                && spot.hse_up <= pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX
                && let Some(residue_1based) = ConstructPos1::try_from_usize(full_q + 1)
            {
                acc.raw_tail_exposed_free_cysteines
                    .push(pvault_3d::ExposedFreeCysDto {
                        residue_1based,
                        hse_up: spot.hse_up,
                        coord_8a: spot.coord_8a,
                    });
            } else {
                acc.raw_tail_buried_free_cysteines_count =
                    acc.raw_tail_buried_free_cysteines_count.saturating_add(1);
            }
        }
    }
}

struct UnifiedWindowEvalShared<'a> {
    construct_residues: &'a [Residue],
    spine: &'a PrecomputedChainSpine,
    full_topo_mask: &'a [bool],
    full_dipole_mask: &'a [bool],
    full_sp_tm_mask: &'a [bool],
    labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    pdom_bounds: PdomBoundsPresence,
    is_composite_windows: bool,
    bounds: ChainSpanBounds,
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    collect_raw_tail: bool,
    single_track_fold_authority: Option<GlobularFoldAuthority>,
}

struct WindowHseOutput {
    per_res: Vec<pvault_3d::ResidueSpatialHotspot>,
    summary: pvault_3d::SpatialConservationSummaryDto<ModelAtom>,
    atom_topo_mask: FrameMask<ModelAtom>,
    atom_iface_mask: FrameMask<ModelAtom>,
    disulfide_untrusted_mask: Option<Vec<bool>>,
}

fn project_window_atom_masks(
    proj: &AtomConstructProjection,
    shared: &UnifiedWindowEvalShared<'_>,
    residue_map: &DomainResidueMap,
    from_primary_spine: bool,
) -> (
    FrameMask<ModelAtom>,
    Option<FrameMask<ModelAtom>>,
    FrameMask<ModelAtom>,
    FrameMask<ModelAtom>,
) {
    if from_primary_spine {
        let iface = proj.project_construct_mask_to_atoms(
            shared.spine.quaternary_interface_mask.as_ref(),
            false,
        );
        let ic_ss = (!shared.spine.interchain_disulfide_mask.is_empty()).then(|| {
            proj.project_construct_mask_to_atoms(
                shared.spine.interchain_disulfide_mask.as_ref(),
                false,
            )
        });
        let topo =
            proj.project_construct_mask_to_atoms(FrameMaskRef::new(shared.full_topo_mask), true);
        let dipole =
            proj.project_construct_mask_to_atoms(FrameMaskRef::new(shared.full_dipole_mask), true);
        return (iface, ic_ss, topo, dipole);
    }
    let local_iface = residue_map
        .gather_construct_mask_to_local(shared.spine.quaternary_interface_mask.as_bool_slice());
    let local_ic_ss = residue_map
        .gather_construct_mask_to_local(shared.spine.interchain_disulfide_mask.as_bool_slice());
    let local_topo = residue_map.gather_construct_mask_to_local(shared.full_topo_mask);
    let local_dipole = residue_map.gather_construct_mask_to_local(shared.full_dipole_mask);
    (
        proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_iface), false),
        Some(proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_ic_ss), false)),
        proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_topo), true),
        proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_dipole), true),
    )
}

fn run_domain_window_hse_sap(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    shared: &UnifiedWindowEvalShared<'_>,
    win_holo: Option<&WindowHoloVetting>,
) -> WindowHseOutput {
    let p3d = dom.p3d.as_ref();
    let disulfide_untrusted_mask = dom.proj.build_disulfide_register_untrusted_atom_mask(
        p3d,
        win_slice,
        (!dom.from_primary_spine).then_some(&dom.residue_map),
    );
    let owned_metal_prep;
    let (seq_for_audit, motif_metal_mask, motif_binuclear_mask): (
        &[Residue],
        Option<&[bool]>,
        Option<&[bool]>,
    ) = if dom.from_primary_spine {
        let sc = &shared.spine.core;
        (
            sc.owned_atom_seq.as_deref().unwrap_or(win_slice),
            (!sc.motif_metal_ligand_mask.is_empty())
                .then_some(sc.motif_metal_ligand_mask.as_slice()),
            (!sc.motif_binuclear_ligand_mask.is_empty())
                .then_some(sc.motif_binuclear_ligand_mask.as_slice()),
        )
    } else if let Some(holo) = win_holo {
        owned_metal_prep = build_window_3d_metal_masks_and_atom_seq(&Window3dMetalMasksInput {
            p3d_ctx: p3d,
            win_residues: win_slice,
            proj: &dom.proj,
            propagated_metal_cys_construct_indices: &holo.local_propagated_metal_cys,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
            disulfide_register_untrusted_mask: disulfide_untrusted_mask.as_deref(),
        });
        (
            owned_metal_prep
                .owned_atom_seq
                .as_deref()
                .unwrap_or(win_slice),
            (!owned_metal_prep.motif_metal_ligand_mask.is_empty())
                .then_some(owned_metal_prep.motif_metal_ligand_mask.as_slice()),
            (!owned_metal_prep.motif_binuclear_ligand_mask.is_empty())
                .then_some(owned_metal_prep.motif_binuclear_ligand_mask.as_slice()),
        )
    } else {
        (win_slice, None, None)
    };
    let (atom_iface_mask, atom_ic_ss_mask, atom_topo_mask, atom_dipole_mask) =
        project_window_atom_masks(&dom.proj, shared, &dom.residue_map, dom.from_primary_spine);
    let msa_ctx = dom.evo.and_then(|evo| {
        evo.aligned_cols.map(|cols| MsaAtomConservationCtx {
            clade_profile: evo.clade_profile,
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
            motif_metal_ligand_mask: motif_metal_mask,
            motif_binuclear_ligand_mask: motif_binuclear_mask,
            polymer_gap_runs: p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
            coord_mode: pvault_3d::HseCoordinateMode::DenseModelAtom1Based,
            chi_frame: Some(&p3d.resolved_3d.ensemble.state0),
            native_residues: (!dom.proj.is_identity).then_some(p3d.active_3d_residues()),
            msa_metal_ligand_conservation,
            interchain_disulfide_mask: atom_ic_ss_mask.as_ref().map(FrameMask::as_bool_slice),
            apo_metal_trilateration_mode: apo_mode,
            disulfide_register_untrusted_mask: disulfide_untrusted_mask.as_deref(),
        });
    WindowHseOutput {
        per_res,
        summary,
        atom_topo_mask,
        atom_iface_mask,
        disulfide_untrusted_mask,
    }
}

fn merge_stage31_window_holo_into_acc(
    holo: &WindowHoloVetting,
    residue_map: &DomainResidueMap,
    acc: &mut Domain3dEvalAccumulators,
) {
    for &code in &holo.verified_cofactors {
        if !acc.verified_3d_cofactors.contains(&code) {
            acc.verified_3d_cofactors.push(code);
        }
    }
    for &span in &holo.construct_verified_cofactor_spans {
        upsert_verified_holo_cofactor_span(&mut acc.verified_3d_cofactor_spans, span);
    }
    residue_map.scatter_local_mask_to_construct(
        &holo.local_cofactor_pocket_mask,
        &mut acc.cofactor_pocket_mask,
    );
    acc.vetted_cofactor_contacts
        .merge_from(&holo.construct_vetted_contacts);
    for &q0 in &holo.construct_propagated_metal_cys {
        if let Some(pos1) = q0.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            acc.redox_occupied_cys_1based.push(pos1);
        }
    }
}

/// Returns `true` iff `.pdom` spans carrying valid `PVDOM23` `canonical_len_bounds` cover `>= 50%`
/// of `residue_map`'s construct residues (per-window composite fallback gating, `INV-2`).
fn window_covered_by_bounded_pdom(
    labeled_domains: &[crate::linkers_orthologs::LabeledDomainSpan],
    residue_map: &DomainResidueMap,
) -> bool {
    let win_len = residue_map.domain_len();
    if win_len == 0 {
        return false;
    }
    let mut covered = 0usize;
    for seg in residue_map.segments() {
        let seg_s0 = seg.construct_start0;
        let seg_e0 = seg.construct_end0();
        let mut seg_cov = 0usize;
        for d in labeled_domains {
            if d.canonical_len_bounds.is_none() {
                continue;
            }
            let ds0 = usize::from(d.span.start_1based().saturating_sub(1));
            let de0 = usize::from(d.span.end_1based());
            let ov = de0.min(seg_e0).saturating_sub(ds0.max(seg_s0));
            seg_cov = seg_cov.saturating_add(ov);
        }
        covered = covered.saturating_add(seg_cov.min(seg_e0.saturating_sub(seg_s0)));
    }
    covered.saturating_mul(2) >= win_len
}

fn evaluate_window_domain_completeness(
    p3d: &PrecomputedCluster3d,
    afdb_track: Option<&AfdbDisorderTrack>,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
    suppress_template_fallback: bool,
) -> DomainCompleteness {
    // 1. Always evaluate high-identity interior DSSP SSE deletion (catches `rw65_gfp_b8del`
    //    regardless of whether `.pdom` canonical bounds are present).
    let mut win_comp =
        crate::domak_3d::detect_construct_interior_dssp_sse_deletion(p3d, proj, win_slice)
            .unwrap_or(DomainCompleteness::NotApplicable);
    if !win_comp.is_truncated()
        && let Some(afdb) = afdb_track
        && let Some(afdb_sse) = crate::domak_3d::detect_construct_interior_dssp_sse_deletion(
            afdb.p3d.as_ref(),
            &afdb.projection,
            win_slice,
        )
    {
        win_comp = merge_domain_completeness(win_comp, afdb_sse);
    }
    if win_comp.is_truncated() || suppress_template_fallback {
        return win_comp;
    }
    // 2. When no `.pdom` canonical bounds cover this window, run the strictly monotonic
    //    DOMAK-partitioned `< 75%` template coverage fallback.
    let fb =
        crate::domak_3d::evaluate_construct_template_domain_coverage_fallback(p3d, proj, win_slice);
    win_comp = merge_domain_completeness(win_comp, fb);
    if !win_comp.is_truncated()
        && let Some(afdb) = afdb_track
    {
        let afdb_fb = crate::domak_3d::evaluate_construct_template_domain_coverage_fallback(
            afdb.p3d.as_ref(),
            &afdb.projection,
            win_slice,
        );
        win_comp = merge_domain_completeness(win_comp, afdb_fb);
    }
    win_comp
}

struct EvaluatedDomainStep<'evo> {
    projected: ProjectedDomain3d,
    evo: Option<DomainEvoView<'evo>>,
    single_meta: Option<(Arc<PrecomputedCluster3d>, Option<u8>)>,
}

fn record_domain_cys_and_disulfides(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    shared: &UnifiedWindowEvalShared<'_>,
    hse: &WindowHseOutput,
    acc: &mut Domain3dEvalAccumulators,
) {
    acc.raw_non_titratable_cys_masked = acc.raw_non_titratable_cys_masked.saturating_add(
        count_window_non_titratable_cys_in_bounds(
            shared.construct_residues,
            &dom.residue_map,
            shared.bounds.mature_raw,
            &dom.proj,
            &hse.per_res,
            shared.intent,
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
                &hse.per_res,
                shared.intent,
            ));
    }
    if shared.collect_raw_tail {
        collect_window_raw_tail_free_cysteines(
            shared.construct_residues,
            dom,
            shared,
            &hse.per_res,
            hse.disulfide_untrusted_mask.as_deref(),
            acc,
        );
    }
    let msa_ctx = dom.evo.and_then(|evo| {
        evo.aligned_cols.map(|cols| MsaAtomConservationCtx {
            clade_profile: evo.clade_profile,
            aligned_query_cols: cols,
        })
    });
    let opt_map = (!dom.from_primary_spine).then_some(&dom.residue_map);
    acc.putative_lowres_conserved_disulfides
        .extend(detect_putative_lowres_conserved_disulfides(
            &PutativeLowResDisulfideInput {
                p3d_ctx: dom.p3d.as_ref(),
                local_residues: win_slice,
                proj: &dom.proj,
                per_res: &hse.per_res,
                atom_topo_mask: hse.atom_topo_mask.as_bool_slice(),
                atom_interface_mask: hse.atom_iface_mask.as_bool_slice(),
                disulfide_register_untrusted_mask: hse.disulfide_untrusted_mask.as_deref(),
                msa_conservation: msa_ctx,
                labeled_domains: shared.labeled_domains,
                residue_map: opt_map,
                intent: shared.intent,
                has_signal_peptide: shared.has_signal_peptide,
            },
        ));
    acc.disulfide_bonded_cys_1based
        .extend(collect_untruncated_3d_disulfide_bonded_cys_with_map(
            win_slice,
            &dom.proj,
            &hse.per_res,
            opt_map,
        ));
    acc.redox_occupied_cys_1based
        .extend(collect_untruncated_3d_redox_occupied_cys_with_map(
            win_slice,
            &dom.proj,
            &hse.per_res,
            opt_map,
        ));
}

/// Closed 1-byte verdict for the mature proteolytically processed experimental PDB exemption
/// (`INV-2`, e.g., Human Insulin `1BEN_A` 21 aa / `1BEN_B` 30 aa vs. `PF00049` preproinsulin
/// `p50 = 63 aa`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MaturePdbExemptionVerdict {
    NotEligible = 1,
    ExemptPrecursorPfam = 2,
}

const _: () = assert!(core::mem::size_of::<MaturePdbExemptionVerdict>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MaturePdbExemptionVerdict>>() == 1);

const MATURE_PDB_EXEMPT_MIN_ALIGNED_PAIRS: usize = 15;
const MATURE_PDB_EXEMPT_MIN_PCT: usize = 95;

fn is_unsliced_experimental_p3d_chain<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    p3d: &PrecomputedCluster3d,
) -> bool {
    let atoms_len = p3d.atoms0.len();
    if atoms_len == 0 {
        return false;
    }
    if let Some(reader) = p3d_reader {
        let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } =
            p3d.resolved_3d.source;
        return reader
            .index_view()
            .chain_entry(chain_id)
            .is_some_and(|e| usize::from(e.span_len) == atoms_len);
    }
    // Standalone test fallback without StructureVaultReader: verify `span.len` matches `atoms0.len()`
    // (never rejecting `span.start > 0`, which is the SIFTS/UniProtKB precursor offset on mature chains).
    p3d.resolved_3d
        .span
        .is_none_or(|sp| usize::from(sp.len_u16()) == atoms_len)
}

fn experimental_pdb_polymer_len(p3d: &PrecomputedCluster3d) -> usize {
    let internal_gaps: usize = pvault_core::types::canonicalize_polymer_gap_runs(
        &p3d.resolved_3d.ensemble.state0.gap_runs,
        p3d.atoms0.len(),
    )
    .iter()
    .map(|g| usize::from(g.missing_residues))
    .sum();
    p3d.atoms0
        .len()
        .saturating_add(internal_gaps)
        .saturating_add(usize::from(p3d.resolved_3d.seqres_n_lead))
        .saturating_add(usize::from(p3d.resolved_3d.seqres_c_tail))
}

/// Evaluates all 6 strict `INV-2` criteria for exempting precursor-Pfam `TruncatedPdom` on an
/// intact, unsliced, mature proteolytically processed experimental PDB polymer chain.
pub(crate) fn evaluate_mature_experimental_pdb_pdom_exemption<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
    current_completeness: DomainCompleteness,
    window_completeness: DomainCompleteness,
) -> MaturePdbExemptionVerdict {
    let DomainCompleteness::TruncatedPdom { family_p50_aa, .. } = current_completeness else {
        return MaturePdbExemptionVerdict::NotEligible;
    };
    if window_completeness.is_truncated()
        || win_slice.is_empty()
        || p3d.resolved_3d.structure_source != Some(StructureSource::WwPdb)
        || !is_unsliced_experimental_p3d_chain(p3d_reader, p3d)
    {
        return MaturePdbExemptionVerdict::NotEligible;
    }
    let pdb_polymer_len = experimental_pdb_polymer_len(p3d);
    if pdb_polymer_len == 0 || pdb_polymer_len >= usize::from(family_p50_aa) {
        return MaturePdbExemptionVerdict::NotEligible;
    }
    let active_res = p3d.active_3d_residues();
    if active_res.len() != p3d.atoms0.len() {
        return MaturePdbExemptionVerdict::NotEligible;
    }
    let cov = proj.projected_identity_and_coverage(active_res, win_slice, 0);
    let qualifies = cov.aligned_pairs >= MATURE_PDB_EXEMPT_MIN_ALIGNED_PAIRS
        && cov.exact_matches.saturating_mul(100)
            >= cov.aligned_pairs.saturating_mul(MATURE_PDB_EXEMPT_MIN_PCT)
        && cov.aligned_pairs.saturating_mul(100)
            >= win_slice.len().saturating_mul(MATURE_PDB_EXEMPT_MIN_PCT)
        && cov.aligned_pairs.saturating_mul(100)
            >= pdb_polymer_len.saturating_mul(MATURE_PDB_EXEMPT_MIN_PCT);
    if qualifies {
        MaturePdbExemptionVerdict::ExemptPrecursorPfam
    } else {
        MaturePdbExemptionVerdict::NotEligible
    }
}

fn evaluate_single_admitted_domain<'evo, S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    mut dom: AdmittedDomainTemplate<'evo>,
    shared: &UnifiedWindowEvalShared<'_>,
    acc: &mut Domain3dEvalAccumulators,
) -> EvaluatedDomainStep<'evo> {
    let win_residues = dom.residue_map.extract_residues(shared.construct_residues);
    let win_slice: &[Residue] = &win_residues;
    let p3d = dom.p3d.as_ref();
    let afdb_disorder = dom.afdb_disorder_track.as_ref().map(|t| t.p3d.as_ref());
    let win_holo = dom.holo.take();
    if let Some(ref holo) = win_holo {
        merge_stage31_window_holo_into_acc(holo, &dom.residue_map, acc);
    }

    let hse = run_domain_window_hse_sap(&dom, win_slice, shared, win_holo.as_ref());
    record_domain_cys_and_disulfides(&dom, win_slice, shared, &hse, acc);

    let suppress_template_fallback = if shared.is_composite_windows {
        window_covered_by_bounded_pdom(shared.labeled_domains, &dom.residue_map)
    } else {
        shared.pdom_bounds.is_present()
    };
    let win_comp = evaluate_window_domain_completeness(
        p3d,
        dom.afdb_disorder_track.as_ref(),
        &dom.proj,
        win_slice,
        suppress_template_fallback,
    );
    if !shared.is_composite_windows
        && evaluate_mature_experimental_pdb_pdom_exemption(
            p3d_reader,
            p3d,
            &dom.proj,
            win_slice,
            acc.domain_completeness,
            win_comp,
        ) == MaturePdbExemptionVerdict::ExemptPrecursorPfam
    {
        acc.domain_completeness = DomainCompleteness::Complete;
    } else {
        acc.domain_completeness = merge_domain_completeness(acc.domain_completeness, win_comp);
    }
    let win_surf = dom.proj.project_surface_summary(hse.summary, win_slice);
    let max_sap_8a = win_surf.max_sap_8a;
    let single_meta = dom
        .from_primary_spine
        .then(|| (Arc::clone(&dom.p3d), win_surf.template_coverage_pct));
    acc.surf_acc
        .push_window_surface(win_surf, &dom.residue_map, &dom.provenance_segments);

    let fold_authority = if dom.from_primary_spine {
        shared
            .single_track_fold_authority
            .unwrap_or_else(|| classify_effective_3d_fold_authority(p3d, afdb_disorder))
    } else {
        classify_effective_3d_fold_authority(p3d, afdb_disorder)
    };
    let (vetted_cofactor_contacts, verified_cofactor_spans, propagated_metal_cys_construct_indices) =
        if let Some(holo) = win_holo {
            (
                holo.construct_vetted_contacts,
                holo.construct_verified_cofactor_spans,
                holo.construct_propagated_metal_cys,
            )
        } else {
            (
                shared.spine.vetted_cofactor_contacts.clone(),
                shared.spine.verified_3d_cofactor_spans.clone(),
                shared.spine.propagated_metal_cys_construct_indices.clone(),
            )
        };
    let evo = dom.evo;
    let projected = ProjectedDomain3d {
        topology: dom.topology,
        residue_map: dom.residue_map,
        template: dom.p3d,
        projection: dom.proj,
        vetted_cofactor_contacts,
        verified_cofactor_spans,
        propagated_metal_cys_construct_indices,
        provenance_segments: dom.provenance_segments,
        per_res_hse: hse.per_res,
        max_sap_8a,
        atom_topo_mask: hse.atom_topo_mask,
        fold_authority,
    };
    EvaluatedDomainStep {
        projected,
        evo,
        single_meta,
    }
}

pub(crate) fn collect_spine_disulfide_and_redox_cys(
    spine: &PrecomputedChainSpine,
    include_spine_redox: bool,
    disulfide_bonded: &mut Vec<ConstructPos1>,
    redox_occupied: &mut Vec<ConstructPos1>,
) {
    if include_spine_redox {
        for anchor in &spine.core.anchors {
            if anchor.kind == CoreAnchorKind::DisulfideBridge {
                if let Some(p1) = ConstructPos1::new(anchor.core_start_pos()) {
                    disulfide_bonded.push(p1);
                    redox_occupied.push(p1);
                }
                if let Some(p2) = ConstructPos1::new(anchor.core_end_pos()) {
                    disulfide_bonded.push(p2);
                    redox_occupied.push(p2);
                }
            }
        }
        for &q0 in &spine.propagated_metal_cys_construct_indices {
            if let Some(pos1) = q0.checked_add(1).and_then(ConstructPos1::try_from_usize) {
                redox_occupied.push(pos1);
            }
        }
    }
    for (idx, &is_ss) in spine
        .interchain_disulfide_mask
        .as_bool_slice()
        .iter()
        .enumerate()
    {
        if is_ss && let Some(pos1) = idx.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            disulfide_bonded.push(pos1);
            redox_occupied.push(pos1);
        }
    }
}

fn finalize_domain_accumulators(
    spine: &PrecomputedChainSpine,
    include_spine_redox: bool,
    acc: &mut Domain3dEvalAccumulators,
) {
    collect_spine_disulfide_and_redox_cys(
        spine,
        include_spine_redox,
        &mut acc.disulfide_bonded_cys_1based,
        &mut acc.redox_occupied_cys_1based,
    );
    acc.verified_3d_cofactors.sort_unstable();
    acc.verified_3d_cofactors.dedup();
    sort_and_dedup_verified_holo_cofactors(&mut acc.verified_3d_cofactor_spans);
    acc.raw_tail_exposed_free_cysteines
        .sort_unstable_by_key(|c| c.residue_1based);
    acc.disulfide_bonded_cys_1based.sort_unstable();
    acc.disulfide_bonded_cys_1based.dedup();
    acc.redox_occupied_cys_1based.sort_unstable();
    acc.redox_occupied_cys_1based.dedup();
    dedup_putative_lowres_conserved_disulfides(&mut acc.putative_lowres_conserved_disulfides);
}

/// Shared single-authority raw 3D surface/dipole exclusion mask builder across BOTH
/// `surface_and_rescue.rs` entry points (`INV-AUDIT-STAGE-SSOT-2`).
///
/// Multi-pass transmembrane proteins (`ChainTopologyClass::MultiPassTm`) NEVER mask out their
/// transmembrane-flanked loops using a soluble-crop tail span, preserving native extracellular
/// disulfides (e.g., Rhodopsin `Cys110-Cys187` under `Secreted`).
fn build_surface_and_dipole_masks_for_bounds(
    active_crop: &SolubleCoreCropDto,
    seq_len: usize,
    intent: ConstructCompartmentIntent,
    topology_class: ChainTopologyClass,
    bounds: SurfaceEvalBounds,
) -> (Vec<bool>, Vec<bool>) {
    let (mut surface_mask, mut dipole_mask) = if topology_class.is_multi_pass_tm() {
        active_crop.build_surface_and_dipole_exclusion_masks(seq_len)
    } else {
        active_crop.build_compartment_surface_and_dipole_masks(seq_len, intent)
    };
    if bounds == SurfaceEvalBounds::MaturePostSp
        && let Some(sp_end) = active_crop.signal_peptide_cleavage_pos
    {
        let end0 = usize::from(sp_end.get()).min(seq_len);
        surface_mask[..end0].fill(true);
        dipole_mask[..end0].fill(true);
    }
    (surface_mask, dipole_mask)
}

/// Applies Stage-1 topology spans (`TM`, `SP`, `idr`), disulfide Cys, and verified 3D metal-ligand
/// flags onto a [`pvault_core::epistasis::PerResidue3dSiteTrack`] (`RM-171`, `INV-AUDIT-STAGE-SSOT-3`,
/// `INV-T1-7`).
fn apply_1d_topology_and_disulfide_flags(
    track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
    active_crop: &SolubleCoreCropDto,
    disulfide_bonded_cys_1based: &[ConstructPos1],
    metal_coordinated_residues_1based: &[ConstructPos1],
) {
    use pvault_core::biophysics::TopologySpanKind;
    use pvault_core::epistasis::Site1dFlags;

    let seq_len = track.len();
    for sp in &active_crop.topology_spans {
        let bit = match sp.kind {
            TopologySpanKind::TransmembraneHelix => Site1dFlags::TM,
            TopologySpanKind::SignalPeptide => Site1dFlags::SP,
            TopologySpanKind::LowComplexityIdr => Site1dFlags::IDR,
            TopologySpanKind::CoiledCoil => continue,
        };
        let s0 = usize::from(sp.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(sp.span.end_1based()).min(seq_len);
        for slot in &mut track.entries[s0..e0] {
            slot.flags.set(bit);
        }
    }
    for &pos1 in disulfide_bonded_cys_1based {
        let q0 = usize::from(pos1.get().saturating_sub(1));
        if let Some(slot) = track.entries.get_mut(q0) {
            slot.flags.set(Site1dFlags::DISULFIDE);
        }
    }
    for &pos1 in metal_coordinated_residues_1based {
        let q0 = usize::from(pos1.get().saturating_sub(1));
        if let Some(slot) = track.entries.get_mut(q0) {
            slot.flags.set(Site1dFlags::METAL_LIGAND);
        }
    }
}

/// Builds the flat 1D per-residue 3D site track (`RM-171`, `INV-AUDIT-STAGE-SSOT-3`, `INV-T1-7`)
/// in one linear pass over evaluated Stage-3 domains using `.p3d` v5 ground truth (`HSE-up`,
/// Kabsch–Sander DSSP, vetted `PV3DCOF2` `cof:<CCD>`, `PV3DASM2` `iface:<partner>@<d:.1>A`,
/// disulfides, verified metal ligands, and Stage-1 `TM`/`SP`/`idr`).
struct SiteTrackInputs<'a> {
    construct_len: usize,
    active_crop: &'a SolubleCoreCropDto,
    domains: &'a [ProjectedDomain3d],
    verified_3d_cofactors: &'a [CofactorCode],
    disulfide_bonded_cys_1based: &'a [ConstructPos1],
    metal_coordinated_residues_1based: &'a [ConstructPos1],
}

fn build_per_residue_3d_site_track<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    inp: &SiteTrackInputs<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> pvault_core::epistasis::PerResidue3dSiteTrack {
    use pvault_core::epistasis::{
        PerResidue3dSiteTrack, ResidueBurialClass, ResidueDsspClass, SmallAsciiTag,
    };
    use pvault_core::types::LigandSiteRankKey;

    let construct_len = inp.construct_len;
    let domains = inp.domains;
    let verified_3d_cofactors = inp.verified_3d_cofactors;
    let mut track = PerResidue3dSiteTrack::empty(construct_len);
    apply_1d_topology_and_disulfide_flags(
        &mut track,
        inp.active_crop,
        inp.disulfide_bonded_cys_1based,
        inp.metal_coordinated_residues_1based,
    );
    if domains.is_empty() || construct_len == 0 {
        return track;
    }

    let mut best_cof_rank: Vec<Option<(LigandSiteRankKey, SmallAsciiTag)>> =
        vec![None; construct_len];

    for dom in domains {
        let atoms0 = &dom.template.atoms0;
        let gap_runs = dom.template.resolved_3d.ensemble.state0.gap_runs.as_slice();
        let dssp = pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(
            atoms0,
            Some(dom.template.active_3d_residues()),
            gap_runs,
        );
        let oligomer_ctx = mpnn_cache.resolve_or_cache_oligomer_context(dom.template.as_ref());
        let iface_contacts = oligomer_ctx
            .as_deref()
            .and_then(|c| c.interface_contacts.as_deref());

        for seg in dom.residue_map.segments() {
            for offset in 0..seg.len {
                let local_q = seg.local_start0 + offset;
                let construct_q = seg.construct_start0 + offset;
                if construct_q >= construct_len {
                    break;
                }
                let Some(a_idx) = dom.projection.construct_to_atom_usize(local_q) else {
                    continue;
                };
                let slot = &mut track.entries[construct_q];
                if let Some(spot) = dom.per_res_hse.get(a_idx) {
                    slot.burial = Some(ResidueBurialClass::from_hse_up(u16::from(spot.hse_up)));
                }
                if let Some(&ss) = dssp.states.get(a_idx) {
                    slot.dssp = Some(ResidueDsspClass::from_secondary_structure(ss));
                }
                if let Some((partner, dist_tenths)) =
                    iface_contacts.and_then(|c| c.get(a_idx)).copied().flatten()
                {
                    slot.update_interface_contact(partner, dist_tenths);
                }
            }
        }

        if let Some(reader) = p3d_reader {
            apply_vetted_cofactor_pocket_tags(
                reader,
                dom,
                verified_3d_cofactors,
                &mut best_cof_rank,
                &mut track,
            );
        }
    }
    track
}

fn apply_vetted_cofactor_pocket_tags<S: VaultStorage>(
    reader: &pvault_storage::p3d::StructureVaultReader<S>,
    dom: &ProjectedDomain3d,
    verified_3d_cofactors: &[pvault_core::types::CofactorCode],
    best_cof_rank: &mut [Option<(
        pvault_core::types::LigandSiteRankKey,
        pvault_core::epistasis::SmallAsciiTag,
    )>],
    track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
) {
    use pvault_core::epistasis::SmallAsciiTag;
    use pvault_core::types::LigandSiteRankKey;
    use pvault_storage::p3d::EnsembleResolutionSource;

    let construct_len = track.entries.len();
    let EnsembleResolutionSource::LinkedStructureVault { chain_id } =
        dom.template.resolved_3d.source;
    for entry in reader.chain_ligand_entries_iter(chain_id) {
        let is_vetted = verified_3d_cofactors.contains(&entry.code)
            || dom
                .verified_cofactor_spans
                .iter()
                .any(|vc| vc.code == entry.code);
        if !is_vetted {
            continue;
        }
        let Some(tag) = SmallAsciiTag::from_ascii_str(entry.code.as_str().trim()) else {
            continue;
        };
        let rank_key = LigandSiteRankKey::for_entry(
            entry.code,
            entry.chemistry,
            entry.contact_positions.len(),
            0,
        );
        for &atom_idx16 in entry.contact_positions {
            let a_idx = usize::from(atom_idx16);
            let Some(local_q) = dom.projection.atom_to_construct_usize(a_idx) else {
                continue;
            };
            let Some(construct_q) = dom.residue_map.local_to_construct0(local_q) else {
                continue;
            };
            if construct_q >= construct_len {
                continue;
            }
            let replace = match best_cof_rank[construct_q] {
                None => true,
                Some((cur_key, cur_tag)) => {
                    rank_key > cur_key || (rank_key == cur_key && tag.as_str() < cur_tag.as_str())
                }
            };
            if replace {
                best_cof_rank[construct_q] = Some((rank_key, tag));
                track.entries[construct_q].cofactor_ccd = Some(tag);
            }
        }
    }
}

fn build_no_surface_3d_outcome(inp: &UnifiedDomain3dEvalInput<'_>) -> UnifiedDomain3dOutcome {
    let seq_len = inp.construct_slice.len();
    let spine = inp.spine;
    let mut disulfide_bonded_cys_1based = Vec::new();
    let mut redox_occupied_cys_1based = Vec::new();
    collect_spine_disulfide_and_redox_cys(
        spine,
        true,
        &mut disulfide_bonded_cys_1based,
        &mut redox_occupied_cys_1based,
    );
    disulfide_bonded_cys_1based.sort_unstable();
    disulfide_bonded_cys_1based.dedup();
    redox_occupied_cys_1based.sort_unstable();
    redox_occupied_cys_1based.dedup();

    let (has_full_cov_exp_pdb, has_full_cov_resolved_exp_pdb) = if let Some(p3d) =
        spine.pre_resolved_3d.as_deref()
        && p3d
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        && seq_len > 0
    {
        let mapped = if let Some(p) = spine.core.projection.as_ref() {
            p.construct_to_atom
                .iter()
                .filter(|slot| slot.is_some())
                .count()
        } else {
            p3d.atoms0.len().min(seq_len)
        };
        let full_cov = mapped.saturating_mul(10) >= seq_len.saturating_mul(7);
        (
            full_cov,
            full_cov && p3d.resolved_3d.resolution_angstroms.is_some(),
        )
    } else {
        (false, false)
    };

    let (pross_outcome, serp_outcome, rescue_meta) = if inp.include_rescue {
        let rep = no_3d_rescue_report();
        (
            RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d),
            RescueTrackOutcome::Skipped(SerpRescueAbstention::NoLinked3d),
            Some(RescueReportMeta {
                rescue_note: rep.rescue_note,
                pross_rescue_source: None,
            }),
        )
    } else {
        (
            RescueTrackOutcome::NotRequested,
            RescueTrackOutcome::NotRequested,
            None,
        )
    };

    let mut site_track = pvault_core::epistasis::PerResidue3dSiteTrack::empty(seq_len);
    apply_1d_topology_and_disulfide_flags(
        &mut site_track,
        inp.active_crop,
        &disulfide_bonded_cys_1based,
        &[],
    );

    UnifiedDomain3dOutcome {
        structural_model: ChainStructuralModel {
            primary_template: spine.pre_resolved_3d.clone(),
            domains: Vec::new(),
            resolved_3d_mask: FrameMask::falses(seq_len),
            surface_audit: None,
            cofactor_pocket_mask: spine.cofactor_pocket_mask.clone(),
            verified_3d_cofactors: spine.verified_3d_cofactors.clone(),
            verified_3d_cofactor_spans: spine.verified_3d_cofactor_spans.clone(),
            vetted_cofactor_contacts: spine.vetted_cofactor_contacts.clone(),
            disulfide_bonded_cys_1based,
            redox_occupied_cys_1based,
            putative_lowres_conserved_disulfides: Vec::new(),
            has_full_cov_exp_pdb,
            has_full_cov_resolved_exp_pdb,
            domain_completeness: inp.pdom.completeness,
            structural_regime: Structural3dRegime::resolve(false, 0, inp.pdom.completeness, None),
            site_track,
            raw_non_titratable_cys_masked: 0,
            cropped_non_titratable_cys_masked: 0,
            raw_tail_exposed_free_cysteines: Vec::new(),
            raw_tail_buried_free_cysteines_count: 0,
        },
        pross_outcome,
        serp_outcome,
        rescue_meta,
    }
}

fn assemble_unified_structural_model<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    inp: &UnifiedDomain3dEvalInput<'_>,
    is_single_spine: bool,
    domains: Vec<ProjectedDomain3d>,
    surface_audit: ChainSurfaceAuditDto,
    acc: Domain3dEvalAccumulators,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> ChainStructuralModel {
    let construct_len = inp.construct_slice.len();
    let primary_template = if is_single_spine {
        inp.spine.pre_resolved_3d.clone()
    } else {
        domains
            .iter()
            .max_by_key(|d| d.mapped_residue_count())
            .map(|d| Arc::clone(&d.template))
    };
    let (has_full_cov_exp_pdb, has_full_cov_resolved_exp_pdb) =
        ChainStructuralModel::compute_experimental_coverage_flags(&domains, construct_len);
    let effective_fold_authority = if domains
        .iter()
        .any(|d| d.fold_authority == GlobularFoldAuthority::GlobularCompact)
    {
        Some(GlobularFoldAuthority::GlobularCompact)
    } else {
        inp.single_track_fold_authority
            .or_else(|| domains.first().map(|d| d.fold_authority))
    };
    let structural_regime = Structural3dRegime::resolve(
        true,
        surface_audit.folded_surface_residues_count,
        acc.domain_completeness,
        effective_fold_authority,
    );
    let site_track = if inp.suite.has_batch() {
        build_per_residue_3d_site_track(
            p3d_reader,
            &SiteTrackInputs {
                construct_len,
                active_crop: inp.active_crop,
                domains: &domains,
                verified_3d_cofactors: &acc.verified_3d_cofactors,
                disulfide_bonded_cys_1based: &acc.disulfide_bonded_cys_1based,
                metal_coordinated_residues_1based: &surface_audit.metal_coordinated_residues,
            },
            mpnn_cache,
        )
    } else {
        pvault_core::epistasis::PerResidue3dSiteTrack::default()
    };
    ChainStructuralModel {
        primary_template,
        domains,
        resolved_3d_mask: inp.resolved_3d_mask.clone(),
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
        structural_regime,
        site_track,
        raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
        cropped_non_titratable_cys_masked: acc.cropped_non_titratable_cys_masked,
        raw_tail_exposed_free_cysteines: acc.raw_tail_exposed_free_cysteines,
        raw_tail_buried_free_cysteines_count: acc.raw_tail_buried_free_cysteines_count,
    }
}

fn build_unified_window_eval_shared<'a>(
    inp: &'a UnifiedDomain3dEvalInput<'a>,
    construct_residues: &'a [Residue],
    full_topo_mask: &'a [bool],
    full_dipole_mask: &'a [bool],
    full_sp_tm_mask: &'a [bool],
    is_composite_windows: bool,
) -> UnifiedWindowEvalShared<'a> {
    UnifiedWindowEvalShared {
        construct_residues,
        spine: inp.spine,
        full_topo_mask,
        full_dipole_mask,
        full_sp_tm_mask,
        labeled_domains: inp.labeled_domains,
        pdom_bounds: inp.pdom.bounds_presence,
        is_composite_windows,
        bounds: resolve_chain_span_bounds_from_stage1(
            inp.construct_slice,
            inp.cargo_cleavage_profile,
            inp.active_crop,
            inp.intent,
            inp.cleavage_opts,
        ),
        intent: inp.intent,
        has_signal_peptide: inp.has_signal_peptide,
        collect_raw_tail: inp.active_crop.crop_applied
            && inp.intent != ConstructCompartmentIntent::Membrane
            && !inp.active_crop.has_any_transmembrane_span(),
        single_track_fold_authority: inp.single_track_fold_authority,
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// **Stage 3.3**: Unified `0..=N` 3D surface, holo-cofactor, cysteine redox, and PROSS/SERp
    /// rescue evaluator replacing both single-template and `composite_3d.rs` pathways
    /// (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-CLEAVAGE-CROP-SSOT-6`).
    pub(crate) fn evaluate_chain_domains_surface_and_rescue(
        self,
        admitted: Vec<AdmittedDomainTemplate<'_>>,
        inp: &UnifiedDomain3dEvalInput<'_>,
        mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
    ) -> UnifiedDomain3dOutcome {
        if !admitted.iter().any(|d| d.surface_eligible) {
            return build_no_surface_3d_outcome(inp);
        }
        let construct_residues = inp.construct_slice.residues();
        let construct_len = construct_residues.len();
        let is_single_spine = admitted.len() == 1 && admitted[0].from_primary_spine;
        let eval_bounds = SurfaceEvalBounds::from_has_signal_peptide(inp.has_signal_peptide);
        let (full_topo_mask, full_dipole_mask) = build_surface_and_dipole_masks_for_bounds(
            inp.active_crop,
            construct_len,
            inp.intent,
            inp.topology_class,
            eval_bounds,
        );
        let (full_sp_tm_mask, _) = inp
            .active_crop
            .build_surface_and_dipole_exclusion_masks(construct_len);
        let shared = build_unified_window_eval_shared(
            inp,
            construct_residues,
            &full_topo_mask,
            &full_dipole_mask,
            &full_sp_tm_mask,
            admitted.len() >= 2,
        );

        let mut acc = Domain3dEvalAccumulators::for_spine(
            inp.spine,
            is_single_spine,
            construct_len,
            inp.pdom.completeness,
        );

        let mut evaluated_pairs: Vec<(ProjectedDomain3d, Option<DomainEvoView<'_>>)> =
            Vec::with_capacity(admitted.len());
        let mut single_meta: Option<(Arc<PrecomputedCluster3d>, Option<u8>)> = None;
        for dom in admitted.into_iter().filter(|d| d.surface_eligible) {
            let step = evaluate_single_admitted_domain(
                self.structure_vault().map(Arc::as_ref),
                dom,
                &shared,
                &mut acc,
            );
            if single_meta.is_none() {
                single_meta = step.single_meta;
            }
            evaluated_pairs.push((step.projected, step.evo));
        }

        finalize_domain_accumulators(inp.spine, is_single_spine, &mut acc);
        let surface_audit = std::mem::take(&mut acc.surf_acc)
            .finalize_with_single_meta(single_meta.as_ref().map(|(arc, cov)| (arc.as_ref(), *cov)));
        let rescue_eligibility = crate::rescue::RescueEligibility::resolve(
            inp.include_rescue,
            inp.intent,
            inp.topology_class,
            inp.active_crop,
        );
        let (pross_outcome, serp_outcome, rescue_meta) = evaluate_unified_domains_rescue_tracks(
            &UnifiedRescueCtx {
                rescue_eligibility,
                intent: inp.intent,
                vault_name: inp.vault_name,
                rescue_caps: inp.rescue_caps,
                antibody_ig_v: inp.antibody_ig_v,
                topology_class: inp.topology_class,
                construct_residues,
                evaluated_domains: &evaluated_pairs,
                quaternary_interface_mask: inp.spine.quaternary_interface_mask.as_ref(),
                merged_cofactor_pocket_mask: FrameMaskRef::new(&acc.cofactor_pocket_mask),
                full_topo_mask: FrameMaskRef::new(&full_topo_mask),
                merged_metal_positions: &surface_audit.metal_coordinated_residues,
                raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
                mpnn_models: self.mpnn_models(),
            },
            mpnn_cache,
        );
        let domains: Vec<ProjectedDomain3d> = evaluated_pairs.into_iter().map(|(d, _)| d).collect();
        let structural_model = assemble_unified_structural_model(
            self.structure_vault().map(Arc::as_ref),
            inp,
            is_single_spine,
            domains,
            surface_audit,
            acc,
            mpnn_cache,
        );
        UnifiedDomain3dOutcome {
            structural_model,
            pross_outcome,
            serp_outcome,
            rescue_meta,
        }
    }
}

#[cfg(test)]
mod p1_3_mature_pdb_exemption_tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PolymerGapRun, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::sync::Arc;

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn build_p3d_with_chain(
        acc: &str,
        seq: &str,
        span_start: u16,
        source: StructureSource,
        gap_runs: Vec<PolymerGapRun>,
        seqres_n_lead: u16,
        seqres_c_tail: u16,
    ) -> (
        tempfile::TempDir,
        Arc<StructureVaultReader<LocalP3dMmapStorage>>,
        PrecomputedCluster3d,
    ) {
        let res = parse_res(seq);
        let pi = std::f32::consts::PI;
        let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &angles);
        let mut frame =
            AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("valid torsion frame");
        frame.quality_q = vec![20; res.len()];
        frame.gap_runs = gap_runs;
        let len_u16 = u16::try_from(res.len()).expect("len u16");
        let span = CanonicalSpan0::from_raw(span_start, len_u16).expect("span");
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
        let mut w = StructureVaultWriter::new();
        w.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some("P01308".to_owned()),
            description: "Mature processed experimental chain".to_owned(),
            tax_id: TaxId::new(9606),
            residues: res.clone(),
            span,
            resolution: ExperimentalResolution::from_angstroms(1.4),
            source,
            col0_quality_q: 20,
            col1_worst_quality_q: 20,
            states_3di: states_3di.clone(),
            state0_frame: frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add chain");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mature.p3d");
        w.finish(&path).expect("finish p3d");
        let reader = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&path).expect("open mmap"))
                .expect("open reader"),
        );
        let resolved = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(source),
            license: None,
            chain_residues: res.clone(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame,
                variant_deltas: Vec::new(),
            },
            states_3di: Some(states_3di),
            span: Some(span),
            full_chain_len: Some(len_u16),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead,
            seqres_c_tail,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(1.4),
            primary_accession: Some(acc.to_owned()),
            secondary_accession: Some("P01308".to_owned()),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        };
        let p3d = PrecomputedCluster3d {
            rep_residues: res,
            resolved_3d: resolved,
            atoms0: atoms,
        };
        (dir, reader, p3d)
    }

    #[test]
    fn mature_pdb_exempts_unsliced_1ben_a_and_b_with_nonzero_sifts_span_start() {
        const INS_A: &str = "GIVEQCCTSICSLYQLENYCN";
        const INS_B: &str = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
        let trunc_pdom = DomainCompleteness::TruncatedPdom {
            mapped_aa: 20,
            family_p10_aa: 30,
            family_p50_aa: 63,
        };
        for (acc, seq, sifts_start) in [("1BEN_A", INS_A, 89u16), ("1BEN_B", INS_B, 24u16)] {
            let (_dir, reader, p3d) = build_p3d_with_chain(
                acc,
                seq,
                sifts_start,
                StructureSource::WwPdb,
                Vec::new(),
                0,
                0,
            );
            let q = parse_res(seq);
            let proj = AtomConstructProjection::build(&p3d, &q);
            assert_eq!(
                evaluate_mature_experimental_pdb_pdom_exemption(
                    Some(reader.as_ref()),
                    &p3d,
                    &proj,
                    &q,
                    trunc_pdom,
                    DomainCompleteness::Complete,
                ),
                MaturePdbExemptionVerdict::ExemptPrecursorPfam,
                "{acc} (span.start={sifts_start}) must exempt precursor-Pfam TruncatedPdom"
            );
        }
    }

    #[test]
    fn mature_pdb_rejects_subsliced_window_afdb_low_id_interior_del_and_long_polymer() {
        const INS_B: &str = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
        let trunc_pdom = DomainCompleteness::TruncatedPdom {
            mapped_aa: 27,
            family_p10_aa: 30,
            family_p50_aa: 63,
        };
        let (_dir, reader, mut p3d) = build_p3d_with_chain(
            "1BEN_B",
            INS_B,
            24,
            StructureSource::WwPdb,
            Vec::new(),
            0,
            0,
        );
        let q = parse_res(INS_B);
        let proj = AtomConstructProjection::build(&p3d, &q);

        // 1. Sub-sliced .p3d window (atoms0.len() < chain_entry.span_len) MUST reject
        let sliced_q = &q[2..26];
        let mut sliced_p3d = Arc::try_unwrap(clone_p3d_for_test(&p3d))
            .ok()
            .expect("unique test clone");
        sliced_p3d.atoms0.truncate(24);
        sliced_p3d.resolved_3d.chain_residues.truncate(24);
        sliced_p3d.rep_residues.truncate(24);
        let sliced_proj = AtomConstructProjection::build(&sliced_p3d, sliced_q);
        assert_eq!(
            evaluate_mature_experimental_pdb_pdom_exemption(
                Some(reader.as_ref()),
                &sliced_p3d,
                &sliced_proj,
                sliced_q,
                trunc_pdom,
                DomainCompleteness::Complete,
            ),
            MaturePdbExemptionVerdict::NotEligible,
            "sub-sliced .p3d window must NEVER qualify for mature PDB exemption"
        );

        // 2. AFDB source MUST reject
        let (_dir_af, reader_af, p3d_af) = build_p3d_with_chain(
            "AF-P01308-F1",
            INS_B,
            24,
            StructureSource::AfdbSwissProt,
            Vec::new(),
            0,
            0,
        );
        let proj_af = AtomConstructProjection::build(&p3d_af, &q);
        assert_eq!(
            evaluate_mature_experimental_pdb_pdom_exemption(
                Some(reader_af.as_ref()),
                &p3d_af,
                &proj_af,
                &q,
                trunc_pdom,
                DomainCompleteness::Complete,
            ),
            MaturePdbExemptionVerdict::NotEligible
        );

        // 3. Window InteriorSseDeletion MUST reject
        assert_eq!(
            evaluate_mature_experimental_pdb_pdom_exemption(
                Some(reader.as_ref()),
                &p3d,
                &proj,
                &q,
                trunc_pdom,
                DomainCompleteness::InteriorSseDeletion {
                    deleted_ss_aa: 8,
                    deleted_run_aa: 8,
                },
            ),
            MaturePdbExemptionVerdict::NotEligible
        );

        // 4. < 95% query identity (2 mismatches out of 30 = 93.3%) MUST reject
        let mut q_mut = q.clone();
        q_mut[5] = Residue::A;
        q_mut[10] = Residue::A;
        let proj_mut = AtomConstructProjection::build(&p3d, &q_mut);
        assert_eq!(
            evaluate_mature_experimental_pdb_pdom_exemption(
                Some(reader.as_ref()),
                &p3d,
                &proj_mut,
                &q_mut,
                trunc_pdom,
                DomainCompleteness::Complete,
            ),
            MaturePdbExemptionVerdict::NotEligible
        );

        // 5. Real truncation (`pdb_polymer_len >= family_p50_aa` via seqres tail) MUST reject
        p3d.resolved_3d.seqres_c_tail = 40;
        assert_eq!(
            evaluate_mature_experimental_pdb_pdom_exemption(
                Some(reader.as_ref()),
                &p3d,
                &proj,
                &q,
                trunc_pdom,
                DomainCompleteness::Complete,
            ),
            MaturePdbExemptionVerdict::NotEligible
        );
    }
}
