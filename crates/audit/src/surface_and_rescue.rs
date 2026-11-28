//! Unified 3D `HSE`/`SAP`/`PROPKA-lite` Surface Audit & Spine 3D Metal/Disulfide Corroboration
//! (`pvault_audit::surface_and_rescue`).
//!
//! The `PROSS` / `SolubleMPNN` & `SERp` rescue subsystem resides in [`crate::rescue`].

use super::dto::ChainSurfaceAuditDto;
use super::projection::AtomConstructProjection;
use crate::rescue::{Cluster3dRescueArgs, no_3d_rescue_report};
use crate::structural_model::DomainResidueMap;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, ProtectedCoreAnchor, SignalPeptideOverride,
    SolubleCoreCropDto, compute_soluble_core_crop_ignoring_tm_with_sp,
    compute_soluble_core_crop_with_anchors_and_sp,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, Construct, ConstructPos1, FrameMask, FrameMaskRef,
    ModelAtom, PolypeptideSlice, Residue,
};
use pvault_query::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

#[cfg(test)]
pub(crate) use crate::rescue::{
    MIN_PROSS_MSA_NEFF, ProssRescueAbstention, RescueEval3dContext, SerpRescueAbstention,
    build_single_sequence_clade_and_hoisted, evaluate_standalone_3d_rescue_without_cluster,
    filter_pross_proposals_colloidal_safe, filter_serp_patches_colloidal_safe,
};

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
    pub(crate) labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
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
    /// Untruncated eval-frame 1-based `Cys` coordinates classified as `DisulfideBridged` in
    /// `per_res` (`INV-W2A-NGLYC-OST-6`, `INV-1.3`).
    pub(crate) disulfide_bonded_cys_1based: Vec<ConstructPos1>,
    /// Untruncated eval-frame 1-based `Cys` coordinates classified as `DisulfideBridged` or
    /// `MetalCoordinated` in `per_res` (`INV-1.3`, `INV-COF-REDOX-RECONCILE-4`).
    pub(crate) redox_occupied_cys_1based: Vec<ConstructPos1>,
    /// Putative conserved intrachain disulfide pairs on lower-resolution/homolog templates
    /// (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
    pub(crate) putative_lowres_conserved_disulfides: Vec<PutativeConservedDisulfidePair>,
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
    pub(crate) curated_stored_tm_helices: Option<u8>,
    pub(crate) projection: Option<AtomConstructProjection>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) owned_atom_seq: Option<Vec<Residue>>,
    pub(crate) motif_metal_ligand_mask: Vec<bool>,
    pub(crate) motif_binuclear_ligand_mask: Vec<bool>,
    pub(crate) refuted_3d_metal_spans: Vec<(&'static str, [u16; 2])>,
    #[cfg(test)]
    pub(crate) verified_3d_hx3h_spans: Vec<[u16; 2]>,
    pub(crate) anchors: Vec<ProtectedCoreAnchor>,
    pub(crate) soluble_core_crop: SolubleCoreCropDto,
    pub(crate) tm_refutation: Tm3dRefutationOutcome,
}

struct SpineMetalDisulfidePrep {
    motif_metal_ligand_mask: Vec<bool>,
    motif_binuclear_ligand_mask: Vec<bool>,
    refuted_3d_metal_spans: Vec<(&'static str, [u16; 2])>,
    #[cfg(test)]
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
            curated_stored_tm_helices: None,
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
            #[cfg(test)]
            verified_3d_hx3h_spans: Vec::new(),
            anchors,
            soluble_core_crop,
            tm_refutation: Tm3dRefutationOutcome::None,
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

        let (mut soluble_core_crop, tm_refutation) = build_spine_crop_with_3d_tm_guard(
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
            #[cfg(test)]
            verified_3d_hx3h_spans,
            anchors,
            soluble_core_crop,
            tm_refutation,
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
    span_1based: [u16; 2],
    atom_count: usize,
    proj: &AtomConstructProjection,
) -> Vec<usize> {
    let [tm_s, tm_e] = span_1based;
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

fn span_end_to_end_vec_and_sq(
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    mapped_atoms: &[usize],
) -> Option<([f32; 3], f32)> {
    let first = atoms[*mapped_atoms.first()?].ca;
    let last = atoms[*mapped_atoms.last()?].ca;
    let dx = last[0] - first[0];
    let dy = last[1] - first[1];
    let dz = last[2] - first[2];
    let sq = dx * dx + dy * dy + dz * dz;
    sq.is_finite().then_some(([dx, dy, dz], sq))
}

fn has_3d_bilayer_bundle_partner(
    tm_idx: usize,
    mapped_spans: &[Vec<usize>],
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> bool {
    // White & Wimley (1999) / Hessa et al. (2007): genuine multi-pass TM bundles span >= 18.0 A,
    // align along the bilayer normal (|cos| >= 0.45), and pack with >= 3 inter-helix Ca contacts
    // within 14.0 A (196.0 A^2).
    const MIN_BILAYER_SPAN_SQ: f32 = 18.0 * 18.0;
    const MIN_ABS_COS_SQ: f32 = 0.45 * 0.45;
    const INTER_HELIX_CUTOFF_SQ: f32 = 14.0 * 14.0;

    if tm_spans.len() < 2 {
        return false;
    }
    let span_i_len = usize::from(tm_spans[tm_idx].span.len_u16());
    let atoms_i = &mapped_spans[tm_idx];
    if atoms_i.len().saturating_mul(10) < span_i_len.saturating_mul(7) {
        return false;
    }
    let Some((vec_i, sq_i)) = span_end_to_end_vec_and_sq(atoms, atoms_i) else {
        return false;
    };
    if sq_i < MIN_BILAYER_SPAN_SQ {
        return false;
    }
    for (j, other_span) in tm_spans.iter().enumerate() {
        if j == tm_idx {
            continue;
        }
        let span_j_len = usize::from(other_span.span.len_u16());
        let atoms_j = &mapped_spans[j];
        if atoms_j.len().saturating_mul(10) < span_j_len.saturating_mul(7) {
            continue;
        }
        let Some((vec_j, sq_j)) = span_end_to_end_vec_and_sq(atoms, atoms_j) else {
            continue;
        };
        if sq_j < MIN_BILAYER_SPAN_SQ {
            continue;
        }
        let dot = vec_i[0] * vec_j[0] + vec_i[1] * vec_j[1] + vec_i[2] * vec_j[2];
        if !dot.is_finite() || (dot * dot) < MIN_ABS_COS_SQ * sq_i * sq_j {
            continue;
        }
        let mut contacts = 0usize;
        for &a_i in atoms_i {
            let ca_i = atoms[a_i].ca;
            for &a_j in atoms_j {
                let ca_j = atoms[a_j].ca;
                let dx = ca_j[0] - ca_i[0];
                let dy = ca_j[1] - ca_i[1];
                let dz = ca_j[2] - ca_i[2];
                if dx * dx + dy * dy + dz * dz <= INTER_HELIX_CUTOFF_SQ {
                    contacts += 1;
                    if contacts >= 3 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Evaluates whether candidate TM span `tm_idx` is a buried soluble-core internal helix rather
/// than a genuine transmembrane helix (`RW-6`):
/// - Requires internal position (`start > 35`, `end + 15 < seq_len`, `atoms.len() >= 40`),
///   borderline Hessa energy (`peak_score < 2.50`), and `>= 70%` 3D atom mapping.
/// - Vetoes refutation whenever span `tm_idx` packs in a 3D bilayer-aligned bundle against
///   another candidate TM span.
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
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
    mapped_spans: &[Vec<usize>],
    atom_tm_owner: &[u8],
    (atoms, gap_runs): (
        &[pvault_3d::nerf::BackboneResidueAtoms],
        &[pvault_3d::PolymerGapRun],
    ),
) -> bool {
    let span = tm_spans[tm_idx];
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
    let mapped_atoms = &mapped_spans[tm_idx];
    if mapped_atoms.len().saturating_mul(10) < span_len.saturating_mul(7) {
        return false;
    }
    if has_3d_bilayer_bundle_partner(tm_idx, mapped_spans, tm_spans, atoms) {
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
    sp_override: SignalPeptideOverride,
) -> (SolubleCoreCropDto, Tm3dRefutationOutcome) {
    let construct_residues = construct_slice.residues();
    let crop = compute_soluble_core_crop_with_anchors_and_sp(construct_slice, anchors, sp_override);
    let tm_spans = collect_non_signal_tm_spans(&crop);
    if tm_spans.is_empty() || tm_spans.len() > MAX_3D_TM_BURIAL_SPANS {
        return (crop, Tm3dRefutationOutcome::None);
    }
    let atoms = atoms_and_gaps.0;
    let mapped_spans: Vec<Vec<usize>> = tm_spans
        .iter()
        .map(|s| {
            collect_mapped_span_atoms(
                [s.span.start_1based(), s.span.end_1based()],
                atoms.len(),
                proj,
            )
        })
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
        if !is_internal_tm_span_buried_in_globular_3d(
            construct_residues.len(),
            idx,
            &tm_spans,
            &mapped_spans,
            &atom_tm_owner,
            atoms_and_gaps,
        ) {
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
        #[cfg(test)]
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
            labeled_domains: &[],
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
        let construct_residues = eval_in.construct_slice.residues();
        let atoms0 = &p3d_ctx.atoms0;
        let proj = eval_in
            .spine_core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_ctx, construct_residues));
        if !proj.has_sufficient_surface_3d_coverage(p3d_ctx, construct_residues) {
            return Chain3dSurfaceAndContacts::default();
        }
        let (construct_topo_vec, construct_dipole_vec) = eval_in
            .active_crop
            .build_compartment_surface_and_dipole_masks(construct_residues.len(), eval_in.intent);
        let construct_topo_mask = FrameMask::<Construct>::from_vec(construct_topo_vec);
        let construct_dipole_mask = FrameMask::<Construct>::from_vec(construct_dipole_vec);
        let atom_interface_mask =
            proj.project_construct_mask_to_atoms(eval_in.quaternary_interface_mask, false);
        let atom_interchain_ss_mask = (!eval_in.interchain_disulfide_mask.is_empty()).then(|| {
            proj.project_construct_mask_to_atoms(eval_in.interchain_disulfide_mask, false)
        });
        let atom_topo_mask =
            proj.project_construct_mask_to_atoms(construct_topo_mask.as_ref(), true);
        let atom_dipole_mask =
            proj.project_construct_mask_to_atoms(construct_dipole_mask.as_ref(), true);

        let seq_for_audit: &[Residue] = eval_in
            .spine_core
            .owned_atom_seq
            .as_deref()
            .unwrap_or(construct_residues);
        let motif_metal_mask = (!eval_in.spine_core.motif_metal_ligand_mask.is_empty())
            .then_some(eval_in.spine_core.motif_metal_ligand_mask.as_slice());
        let motif_binuclear_mask = (!eval_in.spine_core.motif_binuclear_ligand_mask.is_empty())
            .then_some(eval_in.spine_core.motif_binuclear_ligand_mask.as_slice());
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
        let disulfide_register_untrusted =
            proj.build_disulfide_register_untrusted_atom_mask(p3d_ctx, construct_residues, None);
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
            polymer_gap_runs: p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice(),
            coord_mode: pvault_3d::HseCoordinateMode::DenseModelAtom1Based,
            chi_frame: Some(&p3d_ctx.resolved_3d.ensemble.state0),
            native_residues: (!proj.is_identity).then_some(p3d_ctx.active_3d_residues()),
            msa_metal_ligand_conservation,
            interchain_disulfide_mask: atom_interchain_ss_mask
                .as_ref()
                .map(FrameMask::as_bool_slice),
            disulfide_register_untrusted_mask: disulfide_register_untrusted.as_deref(),
            apo_metal_trilateration_mode: apo_mode,
        });
        let putative_lowres_conserved_disulfides = detect_putative_lowres_for_single_chain(
            eval_in,
            p3d_ctx,
            &proj,
            &per_res,
            atom_topo_mask.as_bool_slice(),
            atom_interface_mask.as_bool_slice(),
            disulfide_register_untrusted.as_deref(),
        );
        finalize_cys_tail_and_surface_assembly(
            eval_in,
            p3d_ctx,
            proj,
            (per_res, s),
            disulfide_register_untrusted.as_deref(),
            (construct_topo_mask, atom_topo_mask),
            putative_lowres_conserved_disulfides,
        )
    }
}

fn detect_putative_lowres_for_single_chain(
    eval_in: &Chain3dSurfaceEvalInput<'_>,
    p3d_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    atom_topo_mask: &[bool],
    atom_interface_mask: &[bool],
    disulfide_register_untrusted_mask: Option<&[bool]>,
) -> Vec<PutativeConservedDisulfidePair> {
    let has_signal_peptide = eval_in.active_crop.signal_peptide_cleavage_pos.is_some()
        || matches!(
            eval_in.cleavage_opts.sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: true,
                ..
            }
        );
    detect_putative_lowres_conserved_disulfides(&PutativeLowResDisulfideInput {
        p3d_ctx,
        local_residues: eval_in.construct_slice.residues(),
        proj,
        per_res,
        atom_topo_mask,
        atom_interface_mask,
        disulfide_register_untrusted_mask,
        msa_conservation: eval_in.msa_conservation,
        labeled_domains: eval_in.labeled_domains,
        residue_map: None,
        intent: eval_in.intent,
        has_signal_peptide,
    })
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
    let pi = pos_i.get();
    let pj = pos_j.get();
    labeled_domains.iter().any(|dom| {
        dom.family_name
            .as_deref()
            .is_some_and(crate::linkers_orthologs::is_ig_v_or_c1_pfam_family_name)
            && pi >= dom.span[0]
            && pi <= dom.span[1]
            && pj >= dom.span[0]
            && pj <= dom.span[1]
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

fn finalize_cys_tail_and_surface_assembly(
    eval_in: &Chain3dSurfaceEvalInput<'_>,
    p3d_ctx: &PrecomputedCluster3d,
    proj: AtomConstructProjection,
    (per_res, summary): (
        Vec<pvault_3d::ResidueSpatialHotspot>,
        pvault_3d::SpatialConservationSummaryDto<pvault_core::types::ModelAtom>,
    ),
    disulfide_register_untrusted_mask: Option<&[bool]>,
    (construct_topo_mask, atom_topo_mask): (FrameMask<Construct>, FrameMask<ModelAtom>),
    putative_lowres_conserved_disulfides: Vec<PutativeConservedDisulfidePair>,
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
            eval_in,
            &proj,
            &per_res,
            disulfide_register_untrusted_mask,
        );
    let construct_residues = eval_in.construct_slice.residues();
    let mut domain_completeness = crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(
        p3d_ctx,
        &proj,
        construct_residues,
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
            construct_residues,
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
        putative_lowres_conserved_disulfides,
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
    putative_lowres_conserved_disulfides: Vec<PutativeConservedDisulfidePair>,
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
        putative_lowres_conserved_disulfides,
    } = inputs;
    let disulfide_bonded_cys_1based = collect_untruncated_3d_disulfide_bonded_cys_with_map(
        construct_residues,
        &proj,
        &per_res,
        None,
    );
    let redox_occupied_cys_1based = collect_untruncated_3d_redox_occupied_cys_with_map(
        construct_residues,
        &proj,
        &per_res,
        None,
    );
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
        disulfide_bonded_cys_1based,
        redox_occupied_cys_1based,
        putative_lowres_conserved_disulfides,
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
    eval_in: &Chain3dSurfaceEvalInput<'_>,
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    disulfide_register_untrusted_mask: Option<&[bool]>,
) -> (Vec<pvault_3d::ExposedFreeCysDto>, u16) {
    let construct_slice = eval_in.construct_slice;
    let intent = eval_in.intent;
    let cleavage_opts = eval_in.cleavage_opts;
    let active_crop = eval_in.active_crop;
    let quaternary_interface_mask = eval_in.quaternary_interface_mask.as_bool_slice();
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
        if disulfide_register_untrusted_mask
            .and_then(|m| m.get(a_idx).copied())
            .unwrap_or(false)
        {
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
