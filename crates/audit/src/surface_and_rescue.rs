//! Unified 3D `HSE`/`SAP`/`PROPKA-lite` Surface Audit & Spine 3D Metal/Disulfide Corroboration
//! (`pvault_audit::surface_and_rescue`).

use super::dto::{ChainSurfaceAuditDto, ProjectedDomainTemplateDto};
use super::projection::AtomConstructProjection;
#[cfg(test)]
use crate::chain_eval::Structural3dRegime;
use crate::chain_eval::holo_propagate::{
    VerifiedHoloCofactor, VettedCofactorContactsBuf, sort_and_dedup_verified_holo_cofactors,
    upsert_verified_holo_cofactor_span,
};
use crate::chain_eval::spine::{DualTrackMembraneSlabs3d, Tm3dTemplateTrack};
use crate::chain_eval::{DomainCompleteness, PrecomputedChainSpine, SurfaceEvalBounds};
use crate::structural_model::{
    AdmittedDomainTemplate, Chain3dEvidence, ChainStructuralModel, DisulfideAuthority,
    Domain3dModality, DomainResidueMap, ExcisedDisulfidePartnerEntry, ProjectedDomain3d,
    SidechainAuthority, SidechainGuardState, TemplateCoverKind, WindowHoloVetting,
    is_p3d_chain_heteromeric_assembly1,
};
use pvault_3d::GlobularFoldAuthority;
use pvault_3d::math::{dist_sq, is_finite_xyz};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, CoreAnchorKind, ProtectedCoreAnchor, SignalPeptideOverride,
    SolubleCoreCropDto, SolubleCoreCropRequest, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_with_request,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask,
    FrameMaskRef, ModelAtom, PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use std::sync::Arc;

/// Minimum effective MSA depth (`Neff >= 5.0`) required for general evolutionary conservation and
/// twilight-zone clade validation (`DeepCladeEvidence`, `INV-W4A-7`).
pub(crate) const CLADE_MIN_NEFF: f32 = 5.0;

/// Cohesive borrowed MSA clade-conservation context projected onto 3D atom space for gating
/// geometry-only (`Geometry3d`) metal cliques (`INV-A2-4`).
#[derive(Copy, Clone)]
pub(crate) struct MsaAtomConservationCtx<'a> {
    pub(crate) clade_profile: &'a CladeConservationProfile,
    pub(crate) aligned_query_cols: &'a [Option<CentroidCol0>],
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

/// Parallel full-length AFDB/predicted 3D disorder authority track populated strictly when the
/// primary template is experimental (`is_experimental() == true`) and a homologous (`>= 85%` id,
/// `>= 50%` coverage, `PredictedPlddt`) model exists in `.p3d` (`INV-3D-DUAL-TRACK-DISORDER-2`).
#[derive(Clone)]
pub(crate) struct AfdbDisorderTrack {
    pub(crate) p3d: std::sync::Arc<PrecomputedCluster3d>,
    pub(crate) projection: AtomConstructProjection,
}

/// Cohesive parameter descriptor for dual-track primary + parallel AFDB template resolution
/// (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-3D-DUAL-TRACK-DISORDER-2`, `INV-AUDIT-PARITY-3`).
pub(crate) struct DualTrackTemplateResolveSpec<'a> {
    pub(crate) header: &'a str,
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe,
    pub(crate) target_cid: Option<ClusterId>,
    pub(crate) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(crate) structural_hits: &'a [pvault_storage::p3d::P3dStructuralSearchHitDto],
    pub(crate) monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
}

/// Dual-track 3D resolution output separating the primary experimental-preferred structural
/// template from the optional parallel AFDB pLDDT track (when primary is experimental).
#[derive(Clone, Default)]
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
    pub(crate) direct_fes_cys_construct_indices: &'a [usize],
    pub(crate) vetted_primary_metal_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts<'a>,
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
    pub(crate) anchors: Vec<ProtectedCoreAnchor>,
    pub(crate) soluble_core_crop: SolubleCoreCropDto,
    pub(crate) tm_refutation: Tm3dRefutationOutcome,
    pub(crate) membrane_slabs_3d: DualTrackMembraneSlabs3d,
}

struct SpineMetalDisulfidePrep {
    motif_metal_ligand_mask: Vec<bool>,
    motif_binuclear_ligand_mask: Vec<bool>,
    sg_disulfide_cys_mask: Vec<bool>,
    refuted_3d_metal_spans: Vec<(&'static str, ConstructSpan1)>,
    anchors: Vec<ProtectedCoreAnchor>,
}

fn apply_direct_fes_cys_to_masks(
    proj: &AtomConstructProjection,
    direct_fes_cys_construct_indices: &[usize],
    seq_len_u16: u16,
    motif_metal_ligand_mask: &mut [bool],
    motif_binuclear_ligand_mask: &mut [bool],
    anchors: &mut Vec<ProtectedCoreAnchor>,
) {
    if direct_fes_cys_construct_indices.is_empty() {
        return;
    }
    let mark_binuclear = direct_fes_cys_construct_indices.len() >= 4;
    let mut prop_q_positions_1b: Vec<u16> =
        Vec::with_capacity(direct_fes_cys_construct_indices.len());
    for &q_idx in direct_fes_cys_construct_indices {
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
    direct_fes_cys_construct_indices: &'a [usize],
    vetted_primary_metal_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts<'a>,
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
            chi_frame: Domain3dModality::trusted_chi_frame_for_template(inp.p3d_ctx),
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
                anchors: &mut prep.anchors,
            },
        );
    }
    prep.sg_disulfide_cys_mask = sg_disulfide_cys_mask;
}

fn collect_3d_spine_metal_and_disulfide_masks(
    inp: &SpineMetalDisulfideInput<'_>,
) -> SpineMetalDisulfidePrep {
    let atoms0 = &inp.p3d_ctx.atoms0;
    let mut prep = SpineMetalDisulfidePrep {
        motif_metal_ligand_mask: vec![false; atoms0.len()],
        motif_binuclear_ligand_mask: vec![false; atoms0.len()],
        sg_disulfide_cys_mask: Vec::new(),
        refuted_3d_metal_spans: Vec::new(),
        anchors: Vec::with_capacity(inp.metal_spans.len() + 4),
    };

    // Step 1 (`INV-A2-1`, `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`, `INV-COF-SSOT-1`):
    // Verified direct-template PDB holo metal ligands (`VettedPrimaryMetalAtomContacts` and
    // direct Fe-S cluster Cys ligands) take strict precedence BEFORE covalent disulfide pairing
    // (`sg_disulfide_cys_mask`) and apo motif corroboration.
    corroborate_3d_holo_cofactor_metal_masks(
        &DirectHoloMetalCorroborationInput {
            p3d_ctx: inp.p3d_ctx,
            seq_for_audit: inp.seq_for_audit,
            proj: inp.proj,
            seq_len_u16: inp.seq_len_u16,
            vetted_primary_metal_atom_contacts: inp.vetted_primary_metal_atom_contacts,
            direct_primary_verified_cofactors: inp.direct_primary_verified_cofactors,
        },
        &mut HoloCofactorCorroborationOut {
            motif_metal_ligand_mask: &mut prep.motif_metal_ligand_mask,
            motif_binuclear_ligand_mask: &mut prep.motif_binuclear_ligand_mask,
            anchors: &mut prep.anchors,
        },
    );
    apply_direct_fes_cys_to_masks(
        inp.proj,
        inp.direct_fes_cys_construct_indices,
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
    pub(crate) fn empty_short_circuit() -> Self {
        Self {
            sp_override: SignalPeptideOverride::Predicted,
            projection: None,
            afdb_disorder_track: None,
            owned_atom_seq: None,
            motif_metal_ligand_mask: Vec::new(),
            motif_binuclear_ligand_mask: Vec::new(),
            refuted_3d_metal_spans: Vec::new(),
            anchors: Vec::new(),
            soluble_core_crop: pvault_core::biophysics::compute_soluble_core_crop(
                PolypeptideSlice::full_length(&[]),
            ),
            tm_refutation: Tm3dRefutationOutcome::None,
            membrane_slabs_3d: DualTrackMembraneSlabs3d::default(),
        }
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
        let soluble_core_crop = compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(construct_slice)
                .with_anchors(&anchors)
                .with_sp_override(sp_override),
        );
        Self {
            sp_override,
            projection: None,
            afdb_disorder_track: None,
            owned_atom_seq: None,
            motif_metal_ligand_mask: Vec::new(),
            motif_binuclear_ligand_mask: Vec::new(),
            refuted_3d_metal_spans: Vec::new(),
            anchors,
            soluble_core_crop,
            tm_refutation: Tm3dRefutationOutcome::None,
            membrane_slabs_3d: DualTrackMembraneSlabs3d::default(),
        }
    }

    pub(crate) fn build_with_spec(spec: SpineCoreBuildSpec<'_>) -> Self {
        let SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d,
            afdb_disorder_track,
            sp_override,
            direct_fes_cys_construct_indices,
            vetted_primary_metal_atom_contacts,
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
        let owned_atom_seq = (!proj.is_identity).then(|| {
            proj.build_overlaid_atom_residues(p3d_ctx, construct_residues)
                .into_owned()
        });
        let seq_for_audit = owned_atom_seq.as_deref().unwrap_or(construct_residues);

        let disulfide_register_untrusted =
            proj.build_disulfide_register_untrusted_atom_mask(p3d_ctx, construct_residues, None);
        let SpineMetalDisulfidePrep {
            motif_metal_ligand_mask,
            motif_binuclear_ligand_mask,
            sg_disulfide_cys_mask: _,
            refuted_3d_metal_spans,
            anchors,
        } = collect_3d_spine_metal_and_disulfide_masks(&SpineMetalDisulfideInput {
            p3d_ctx,
            construct_residues,
            seq_for_audit,
            metal_spans: &metal_spans,
            proj: &proj,
            seq_len_u16,
            direct_fes_cys_construct_indices,
            vetted_primary_metal_atom_contacts,
            direct_primary_verified_cofactors,
            disulfide_register_untrusted_mask: disulfide_register_untrusted.as_deref(),
        });

        let primary_tm_track = Tm3dTemplateTrack {
            p3d_ctx,
            proj: &proj,
        };
        let afdb_tm_track = afdb_disorder_track.as_ref().map(|afdb| Tm3dTemplateTrack {
            p3d_ctx: afdb.p3d.as_ref(),
            proj: &afdb.projection,
        });
        let membrane_slabs_3d = DualTrackMembraneSlabs3d::build(
            Some((primary_tm_track, Some(seq_for_audit))),
            afdb_tm_track.map(|t| (t, None)),
        );

        let (soluble_core_crop, tm_refutation) = build_spine_crop_with_3d_tm_guard(
            construct_slice,
            &anchors,
            (atoms0, gap_runs),
            &proj,
            (&membrane_slabs_3d, Some(primary_tm_track)),
            sp_override,
        );
        Self {
            sp_override,
            projection: Some(proj),
            afdb_disorder_track,
            owned_atom_seq,
            motif_metal_ligand_mask,
            motif_binuclear_ligand_mask,
            refuted_3d_metal_spans,
            anchors,
            soluble_core_crop,
            tm_refutation,
            membrane_slabs_3d,
        }
    }
}

struct Window3dMetalMasksAndSeq {
    pub(crate) owned_atom_seq: Option<Vec<Residue>>,
    pub(crate) motif_metal_ligand_mask: Vec<bool>,
    pub(crate) motif_binuclear_ligand_mask: Vec<bool>,
}

/// Cohesive input bundle for [`build_window_3d_metal_masks_and_atom_seq`] (`INV-COF-SSOT-1`).
struct Window3dMetalMasksInput<'a> {
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) win_residues: &'a [Residue],
    pub(crate) proj: &'a AtomConstructProjection,
    pub(crate) direct_fes_cys_construct_indices: &'a [usize],
    pub(crate) vetted_primary_metal_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts<'a>,
    pub(crate) direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
    pub(crate) disulfide_register_untrusted_mask: Option<&'a [bool]>,
}

/// Builds overlaid atom residues and 3D holo/apo/Hx3H metal masks directly from an already-aligned
/// [`AtomConstructProjection`], avoiding redundant DP alignment and discarded 1D/3D crop scans on
/// composite multi-domain chimera windows (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`, `INV-COF-SSOT-1`).
fn build_window_3d_metal_masks_and_atom_seq(
    inp: &Window3dMetalMasksInput<'_>,
) -> Window3dMetalMasksAndSeq {
    let seq_len_u16 = u16::try_from(inp.win_residues.len()).unwrap_or(u16::MAX);
    let metal_spans =
        pvault_core::prosite::extract_curated_structural_metal_clusters(inp.win_residues);
    let owned_atom_seq = (!inp.proj.is_identity).then(|| {
        inp.proj
            .build_overlaid_atom_residues(inp.p3d_ctx, inp.win_residues)
            .into_owned()
    });
    let seq_for_audit = owned_atom_seq.as_deref().unwrap_or(inp.win_residues);
    let prep = collect_3d_spine_metal_and_disulfide_masks(&SpineMetalDisulfideInput {
        p3d_ctx: inp.p3d_ctx,
        construct_residues: inp.win_residues,
        seq_for_audit,
        metal_spans: &metal_spans,
        proj: inp.proj,
        seq_len_u16,
        direct_fes_cys_construct_indices: inp.direct_fes_cys_construct_indices,
        vetted_primary_metal_atom_contacts: inp.vetted_primary_metal_atom_contacts,
        direct_primary_verified_cofactors: inp.direct_primary_verified_cofactors,
        disulfide_register_untrusted_mask: inp.disulfide_register_untrusted_mask,
    });
    Window3dMetalMasksAndSeq {
        owned_atom_seq,
        motif_metal_ligand_mask: prep.motif_metal_ligand_mask,
        motif_binuclear_ligand_mask: prep.motif_binuclear_ligand_mask,
    }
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
const TM_3D_BURIAL_CA_RADIUS_SQ: f32 = 100.0;
/// Conservative AABB prune threshold absorbing up to 2 ULPs (~1.53e-5 at 100.0) of rounding
/// difference between non-FMA `CaBlockAabb::min_dist_sq_to_point` and FMA `pvault_3d::math::dist_sq`
/// so block pruning is a mathematically sound 0-ULP lower bound on `dist_sq <= 100.0`
/// (`INV-L9-CABLOCK-EXACT-3`, matching `MPNN_CROP_AABB_PRUNE_SQ_A2`).
const TM_3D_BURIAL_CA_AABB_PRUNE_SQ: f32 = TM_3D_BURIAL_CA_RADIUS_SQ + 1e-3;

struct Tm3dBurialEnv<'a> {
    atoms: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    gap_runs: &'a [pvault_3d::PolymerGapRun],
    atom_tm_owner: &'a [u8],
    ca_blocks: Option<&'a [pvault_3d::state3di::CaBlockAabb]>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "caller guarantees tm_idx < tm_spans.len() <= MAX_3D_TM_BURIAL_SPANS (254) < u8::MAX"
)]
fn is_internal_tm_span_buried_in_globular_3d(
    seq_len: usize,
    tm_idx: usize,
    span: pvault_core::biophysics::TopologySpanDto,
    mapped_atoms: &[usize],
    env: &Tm3dBurialEnv<'_>,
) -> bool {
    let tm_s = span.span.start_1based();
    let tm_e = span.span.end_1based();
    if span.peak_score >= 2.50
        || tm_s <= 35
        || usize::from(tm_e).saturating_add(15) >= seq_len
        || env.atoms.len() < 40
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
        let ca_i = env.atoms[a_i].ca;
        if !pvault_3d::math::is_finite_xyz(ca_i) {
            continue;
        }
        if let Some(blocks) = env.ca_blocks {
            for (b_idx, block) in blocks.iter().enumerate() {
                if block.min_dist_sq_to_point(ca_i) > TM_3D_BURIAL_CA_AABB_PRUNE_SQ {
                    continue;
                }
                let j_start = b_idx * pvault_3d::state3di::CA_BLOCK_LEN;
                let j_end = (j_start + pvault_3d::state3di::CA_BLOCK_LEN).min(env.atoms.len());
                for (offset, atom_j) in env.atoms[j_start..j_end].iter().enumerate() {
                    let a_j = j_start + offset;
                    let owner = env.atom_tm_owner[a_j];
                    if owner != NON_TM_ATOM_OWNER && owner != self_owner {
                        continue;
                    }
                    if pvault_core::types::polymer_sep_slice(
                        env.gap_runs,
                        a_i.min(a_j),
                        a_i.max(a_j),
                    ) <= 2
                    {
                        continue;
                    }
                    if dist_sq(atom_j.ca, ca_i) <= TM_3D_BURIAL_CA_RADIUS_SQ {
                        total_neighbors += 1;
                    }
                }
            }
        } else {
            for (a_j, atom_j) in env.atoms.iter().enumerate() {
                let owner = env.atom_tm_owner[a_j];
                if owner != NON_TM_ATOM_OWNER && owner != self_owner {
                    continue;
                }
                if pvault_core::types::polymer_sep_slice(env.gap_runs, a_i.min(a_j), a_i.max(a_j))
                    <= 2
                {
                    continue;
                }
                if dist_sq(atom_j.ca, ca_i) <= TM_3D_BURIAL_CA_RADIUS_SQ {
                    total_neighbors += 1;
                }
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
    slab_ctx: (&DualTrackMembraneSlabs3d, Option<Tm3dTemplateTrack<'_>>),
    sp_override: SignalPeptideOverride,
) -> (SolubleCoreCropDto, Tm3dRefutationOutcome) {
    let (membrane_slabs, primary_track) = slab_ctx;
    let construct_residues = construct_slice.residues();
    let crop = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(construct_slice)
            .with_anchors(anchors)
            .with_sp_override(sp_override),
    );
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
    let mut ca_blocks_cache: Option<Vec<pvault_3d::state3di::CaBlockAabb>> = None;
    for (idx, &span) in tm_spans.iter().enumerate() {
        if membrane_slabs.span_contradicted_by_beta_barrel(span.span) {
            continue;
        }
        let slab_corroborated = membrane_slabs
            .span_corroborated_by_alpha_slab(span.span, primary_track)
            .is_corroborated();
        if slab_corroborated {
            kept.push(span);
            continue;
        }
        let ca_blocks = if atoms.len() >= pvault_3d::state3di::CA_BLOCK_MIN_CHAIN_LEN {
            Some(
                ca_blocks_cache
                    .get_or_insert_with(|| {
                        pvault_3d::state3di::CaBlockAabb::from_points_with(atoms, |a| a.ca)
                    })
                    .as_slice(),
            )
        } else {
            None
        };
        let burial_env = Tm3dBurialEnv {
            atoms,
            gap_runs: atoms_and_gaps.1,
            atom_tm_owner: &atom_tm_owner,
            ca_blocks,
        };
        if !is_internal_tm_span_buried_in_globular_3d(
            construct_residues.len(),
            idx,
            span,
            &mapped_spans[idx],
            &burial_env,
        ) {
            kept.push(span);
        }
    }
    if kept.len() == tm_spans.len() {
        (crop, Tm3dRefutationOutcome::None)
    } else if kept.is_empty() {
        (
            compute_soluble_core_crop_with_request(
                &SolubleCoreCropRequest::new(construct_slice)
                    .with_anchors(anchors)
                    .with_sp_override(sp_override)
                    .ignoring_tm(),
            ),
            Tm3dRefutationOutcome::All,
        )
    } else {
        let rebuilt = compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(construct_slice)
                .with_anchors(anchors)
                .with_sp_override(sp_override)
                .with_intent(ConstructCompartmentIntent::Cytosolic)
                .with_tm_override(pvault_core::biophysics::TmSpanOverride::Corroborated3d(
                    &kept,
                )),
        );
        (rebuilt, Tm3dRefutationOutcome::Partial)
    }
}

struct Hx3hCorroborationOut<'a> {
    sg_disulfide_cys_mask: &'a [bool],
    motif_metal_ligand_mask: &'a mut [bool],
    anchors: &'a mut Vec<ProtectedCoreAnchor>,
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
    let unmapped_mask = proj.unmapped_atom_exclude_mask(atoms0.len(), construct_residues.len());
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
        if !is_exp_non_metal {
            for a in [a_h0, a_h4, a_third] {
                if let Some(slot) = out.motif_metal_ligand_mask.get_mut(a) {
                    *slot = true;
                }
            }
        }
        let e_1b = s_1b.saturating_add(4);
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

pub(crate) use pvault_3d::any_atom_is_covalent_sg_disulfide;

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

fn select_span_3d_metal_atoms(
    construct_residues: &[Residue],
    span: &pvault_core::prosite::StructuralMetalMotifSpan,
    proj: &AtomConstructProjection,
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> pvault_3d::ApoMetalSpanSelection {
    let cand_n = map_construct_positions_to_atoms(&span.n_knuckle_candidates, proj, atoms0.len());
    let cand_c = map_construct_positions_to_atoms(&span.c_knuckle_candidates, proj, atoms0.len());
    let def_n: Vec<usize> =
        map_construct_positions_to_atoms(&span.n_knuckle_ligands, proj, atoms0.len())
            .into_iter()
            .map(|(_, a)| a)
            .collect();
    let def_c: Vec<usize> =
        map_construct_positions_to_atoms(&span.c_knuckle_ligands, proj, atoms0.len())
            .into_iter()
            .map(|(_, a)| a)
            .collect();
    pvault_3d::select_apo_metal_span_3d_atoms(&pvault_3d::ApoMetalSpanCandidates {
        construct_residues,
        span,
        n_candidates: &cand_n,
        c_candidates: &cand_c,
        default_n_atoms: &def_n,
        default_c_atoms: &def_c,
        atoms: atoms0,
    })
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
            pvault_3d::ApoMetalSpanSelection::Corroborated(chosen_atoms)
            | pvault_3d::ApoMetalSpanSelection::UnmodeledFallback(chosen_atoms) => {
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
            pvault_3d::ApoMetalSpanSelection::Refuted => {
                if let Some(sp) = span1 {
                    out.refuted_3d_metal_spans.push((span.motif_id, sp));
                }
            }
        }
    }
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
    vetted_primary_metal_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts<'a>,
    direct_primary_verified_cofactors: &'a [pvault_core::types::CofactorCode],
}

fn corroborate_3d_holo_cofactor_metal_masks(
    inp: &DirectHoloMetalCorroborationInput<'_>,
    out: &mut HoloCofactorCorroborationOut<'_>,
) {
    if inp.vetted_primary_metal_atom_contacts.is_empty()
        || inp.direct_primary_verified_cofactors.is_empty()
    {
        return;
    }
    // INV-COF-SSOT-1 + INV-3D-HOLO-COFACTOR-METAL-MASK-5 + INV-CORE-METAL-INHIBITOR-ISO-4:
    // Retain direct-primary-verified coordinating metals, porphyrin hemes (`HEM`/`HEC`/`SRM`),
    // `MN`/`MN3`, Fe-S clusters, and exotic metalloclusters (`is_coordinating_metal_or_cluster`).
    // `vetted_primary_metal_atom_contacts` already excludes `SmallMoleculeLigandOrInhibitor`
    // contacts (such as `2FOU` `B22`) under `PV3DCOF2`; keeping non-coordinating organic codes in
    // `mask_bound_cofactors` preserves mixed-cofactor 6.80 A / 8.20 A subcore isolation on legacy
    // flat `PV3DCOF1` fixtures while short-circuiting pure inhibitor-only templates cleanly.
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
    let unmapped_mask = proj.unmapped_atom_exclude_mask(atoms0.len(), usize::from(seq_len_u16));
    let holo_masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: atoms0,
            template_residues: template_slice,
            construct_atom_residues: Some(inp.seq_for_audit),
            unmapped_atom_exclude_mask: unmapped_mask.as_deref(),
            polymer_gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
            chi_frame: Domain3dModality::trusted_chi_frame_for_template(p3d_ctx),
            bound_cofactors: &mask_bound_cofactors,
            raw_cofactor_contacts_0based: inp.vetted_primary_metal_atom_contacts.as_slice(),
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
    let unmapped_mask = proj.unmapped_atom_exclude_mask(atoms0.len(), usize::from(seq_len_u16));
    let native_res = (!proj.is_identity).then_some(p3d_ctx.active_3d_residues());
    let (holo_metal_spans, disulfide_spans) =
        pvault_3d::hse::detect_3d_metal_and_disulfide_anchor_spans_with_input(
            &pvault_3d::HseSapInput {
                residues: Some(inp.seq_for_audit),
                excised_atom_mask: unmapped_mask.as_deref(),
                motif_metal_ligand_mask: Some(&prep.motif_metal_ligand_mask),
                motif_binuclear_ligand_mask: Some(&prep.motif_binuclear_ligand_mask),
                polymer_gap_runs: gap_runs,
                chi_frame: Domain3dModality::trusted_chi_frame_for_template(p3d_ctx),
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
    for span in holo_metal_spans {
        if let (Some(q_s), Some(q_e)) = (
            map_atom_1based(span.start_1based()),
            map_atom_1based(span.end_1based()),
        ) {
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
    for span in disulfide_spans {
        if let (Some(q_i), Some(q_j)) = (
            map_atom_1based(span.start_1based()),
            map_atom_1based(span.end_1based()),
        ) {
            anchors.push(ProtectedCoreAnchor::disulfide_bridge(
                q_i.min(q_j),
                q_i.max(q_j),
                seq_len_u16,
            ));
        }
    }
}

/// Appends untruncated 1-based construct coordinates of every `Cys` classified as
/// `DisulfideBridged` (into both `disulfide_out` and `redox_out`) or `MetalCoordinated`
/// (into `redox_out`) in a single pass (`INV-1.3`, `INV-W2A-NGLYC-OST-6`,
/// `INV-COF-REDOX-RECONCILE-4`). Callers sort and deduplicate once in
/// [`finalize_domain_accumulators`].
fn append_untruncated_3d_cys_with_map(
    local_residues: &[Residue],
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    residue_map: Option<&DomainResidueMap>,
    disulfide_out: &mut Vec<ConstructPos1>,
    redox_out: &mut Vec<ConstructPos1>,
) {
    for (local_q, &res) in local_residues.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        let Some(a_idx) = proj.construct_to_atom_usize(local_q) else {
            continue;
        };
        let Some(state) = per_res.get(a_idx).and_then(|s| s.cys_redox_state) else {
            continue;
        };
        if !matches!(
            state,
            pvault_3d::CysRedoxState::DisulfideBridged | pvault_3d::CysRedoxState::MetalCoordinated
        ) {
            continue;
        }
        let Some(pos1) = residue_map.map_or_else(
            || ConstructPos1::try_from_usize(local_q.saturating_add(1)),
            |rm| rm.local_to_construct1(local_q),
        ) else {
            continue;
        };
        if state == pvault_3d::CysRedoxState::DisulfideBridged {
            disulfide_out.push(pos1);
        }
        redox_out.push(pos1);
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
    const fn is_present(self) -> bool {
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

/// Input for Stage 3.3 unified `0..=N` factual 3D surface, holo-cofactor & cysteine redox evaluation
/// (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-CLEAVAGE-CROP-SSOT-6`).
pub(crate) struct UnifiedDomain3dEvalInput<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) spine: &'a PrecomputedChainSpine,
    pub(crate) topology_spans: &'a [TopologySpanDto],
    pub(crate) signal_peptide_cleavage_pos: Option<ConstructPos1>,
    pub(crate) has_signal_peptide: bool,
    pub(crate) labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    pub(crate) pdom: PdomCompletenessContext,
    pub(crate) resolved_3d_mask: FrameMask<Construct>,
    #[cfg(test)]
    pub(crate) single_track_fold_authority: Option<GlobularFoldAuthority>,
    pub(crate) suite: crate::chain_eval::AuditSuiteRequest,
    /// Explicit user-supplied wild-type parent residues when parent-anchored (`INV-W8-1`, `A6`).
    pub(crate) explicit_parent_residues: Option<&'a [Residue]>,
}

/// Unified Stage 3.3 output replacing separate single-template and `composite_3d.rs` paths.
pub(crate) struct UnifiedDomain3dOutcome {
    pub(crate) structural_model: ChainStructuralModel,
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

    /// Finalizes `ChainSurfaceAuditDto` WITHOUT truncating `disulfide_pairs` or
    /// `exposed_free_cysteines` so Stage 4's `Cysteine3dPartition` operates on the complete
    /// untruncated set before applying `truncate_cys_audit_lists` at wire finalization
    /// (`INV-W9-CYS-DISJOINT-5`).
    pub(crate) fn finalize_untruncated_with_single_meta(
        mut self,
        single_meta: Option<(&PrecomputedCluster3d, Option<u8>)>,
    ) -> ChainSurfaceAuditDto {
        self.disulfide_pairs
            .sort_unstable_by_key(|p| (p.res_i_1based, p.res_j_1based));
        self.exposed_free_cysteines
            .sort_unstable_by_key(|c| c.residue_1based);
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
            catalytic_cxxc_pairs_count: 0,
            interchain_disulfide_cysteines_count: self.interchain_disulfide_cysteines_count,
            exposed_free_cysteines: self.exposed_free_cysteines,
            exposed_free_cysteines_total_count: self.exposed_free_cysteines_total_count,
            buried_free_cysteines_count: self.buried_free_cysteines_count,
            abstained_free_cysteines_count: 0,
            unmodeled_mature_cys_count: 0,
            mature_cys_count: 0,
            metal_coordinated_cysteines_count: self.metal_coordinated_cysteines_count,
            metal_coordinated_residues: self.metal_coordinated_residues,
            protected_interface_residues_count: self.protected_interface_residues_count,
            template_accession,
            template_source,
            template_coverage_pct,
            template_target_coverage_pct: None,
            projected_domains,
        }
    }

    #[cfg(test)]
    pub(crate) fn finalize_with_single_meta(
        self,
        single_meta: Option<(&PrecomputedCluster3d, Option<u8>)>,
    ) -> ChainSurfaceAuditDto {
        let mut dto = self.finalize_untruncated_with_single_meta(single_meta);
        pvault_3d::truncate_cys_audit_lists(
            &mut dto.disulfide_pairs,
            &mut dto.exposed_free_cysteines,
        );
        dto
    }
}

#[derive(Default)]
pub(crate) struct Domain3dEvalAccumulators {
    pub(crate) verified_3d_cofactors: Vec<CofactorCode>,
    pub(crate) verified_3d_cofactor_spans: Vec<VerifiedHoloCofactor>,
    pub(crate) vetted_cofactor_contacts: VettedCofactorContactsBuf,
    pub(crate) cofactor_pocket_mask: Vec<bool>,
    pub(crate) surf_acc: CompositeSurfaceAccumulator,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) disulfide_bonded_cys_1based: Vec<ConstructPos1>,
    pub(crate) redox_occupied_cys_1based: Vec<ConstructPos1>,
    pub(crate) ambiguous_cryoem_disulfide_pairs: Vec<(ConstructPos1, ConstructPos1)>,
    pub(crate) excised_disulfide_partners: Vec<ExcisedDisulfidePartnerEntry>,
    pub(crate) excised_active_sites:
        Vec<crate::chain_eval::excised_active_site::ExcisedActiveSiteEntry>,
    pub(crate) znf_suppressed_cys_1based: Vec<ConstructPos1>,
    pub(crate) trusted_domain_count: u16,
    pub(crate) low_res_guarded_domain_count: u16,
    pub(crate) abstained_low_res_free_cys_count: u16,
    pub(crate) guarded_low_res_max_a_x100: Option<core::num::NonZeroU16>,
    pub(crate) any_globular_compact_domain: bool,
    /// Total verified 3D intra-chain disulfide pairs across admitted `ExperimentalNmr` domains
    /// (`INV-W13-COORD-AND-NMR-HYGIENE-7` / `B2`).
    pub(crate) nmr_disulfide_pairs_total_count: usize,
}

impl Domain3dEvalAccumulators {
    pub(crate) fn for_spine(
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
                near_exact: ne_1,
            },
            DomainCompleteness::TruncatedPdom {
                mapped_aa: m2,
                family_p10_aa: p10_2,
                family_p50_aa: p50_2,
                near_exact: ne_2,
            },
        ) => {
            let sev1 = cur.is_severe_globular_truncation();
            let sev2 = incoming.is_severe_globular_truncation();
            if sev2 != sev1 {
                return if sev2 { incoming } else { cur };
            }
            let lhs = u32::from(m2) * u32::from(p50_1.max(1));
            let rhs = u32::from(m1) * u32::from(p50_2.max(1));
            if lhs < rhs
                || (lhs == rhs
                    && (p50_2 > p50_1
                        || (p50_2 == p50_1
                            && (m2 < m1
                                || (m2 == m1
                                    && (p10_2 < p10_1 || (p10_2 == p10_1 && ne_2 && !ne_1)))))))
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

/// Cohesive construct-frame topology masks separating excised/non-physical residues (signal
/// peptides / cleaved flanks) from modeled lipid-bilayer transmembrane helices
/// (`INV-AUDIT-STAGE-SSOT-2`).
pub(crate) struct SurfaceTopologyMasks {
    pub(crate) excised: Vec<bool>,
    pub(crate) membrane_tm: Vec<bool>,
}

pub(crate) struct UnifiedWindowEvalShared<'a> {
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) spine: &'a PrecomputedChainSpine,
    pub(crate) full_excised_mask: &'a [bool],
    pub(crate) full_membrane_tm_mask: &'a [bool],
    pub(crate) labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    pub(crate) pdom_bounds: PdomBoundsPresence,
    pub(crate) is_composite_windows: bool,
    pub(crate) is_parent_anchored: bool,
}

struct WindowHseOutput {
    per_res: Vec<pvault_3d::ResidueSpatialHotspot>,
    summary: pvault_3d::SpatialConservationSummaryDto<ModelAtom>,
    excised_disulfide_partners: Vec<ExcisedDisulfidePartnerEntry>,
}

struct WindowAtomMasks {
    iface: FrameMask<ModelAtom>,
    ic_ss: Option<FrameMask<ModelAtom>>,
    excised: FrameMask<ModelAtom>,
    membrane_tm: FrameMask<ModelAtom>,
}

fn project_window_atom_masks(
    proj: &AtomConstructProjection,
    shared: &UnifiedWindowEvalShared<'_>,
    residue_map: &DomainResidueMap,
    from_primary_spine: bool,
) -> WindowAtomMasks {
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
        let excised =
            proj.project_construct_mask_to_atoms(FrameMaskRef::new(shared.full_excised_mask), true);
        let membrane_tm = proj.project_construct_mask_to_atoms(
            FrameMaskRef::new(shared.full_membrane_tm_mask),
            false,
        );
        return WindowAtomMasks {
            iface,
            ic_ss,
            excised,
            membrane_tm,
        };
    }
    let local_iface = residue_map
        .gather_construct_mask_to_local(shared.spine.quaternary_interface_mask.as_bool_slice());
    let local_ic_ss = residue_map
        .gather_construct_mask_to_local(shared.spine.interchain_disulfide_mask.as_bool_slice());
    let local_excised = residue_map.gather_construct_mask_to_local(shared.full_excised_mask);
    let local_membrane_tm =
        residue_map.gather_construct_mask_to_local(shared.full_membrane_tm_mask);
    WindowAtomMasks {
        iface: proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_iface), false),
        ic_ss: Some(proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_ic_ss), false)),
        excised: proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_excised), true),
        membrane_tm: proj
            .project_construct_mask_to_atoms(FrameMaskRef::new(&local_membrane_tm), false),
    }
}

/// Squared $C_\beta$–$C_\beta$ distance ceiling ($10.5^2 = 110.25\text{ \AA}^2$, matching
/// `HOLO_METAL_COMPONENT_MAX_CB_SQ` in `pvault-3d::hse`) used to verify a spatially connected
/// `{Cys, His}` zinc coordination shell inside a canonical `.pdom` `ZnF` span on apo predicted
/// models (`INV-W3B-APO-ZNF-DISULFIDE-3`).
const ZNF_COORD_SHELL_MAX_CB_SQ: f32 = 110.25;

fn select_mononuclear_tetrahedral_donors(
    donors: &[(usize, ConstructPos1, bool, [f32; 3])],
    component: &[usize],
    base_metal_mask: Option<&[bool]>,
) -> Vec<usize> {
    let already_masked: Vec<usize> = component
        .iter()
        .copied()
        .filter(|&idx| {
            base_metal_mask.is_some_and(|m| m.get(donors[idx].0).copied().unwrap_or(false))
        })
        .collect();
    if already_masked.len() >= 4 {
        // Already tetrahedrally saturated (`K = 4`, e.g. PROSITE/3D-corroborated C4 knuckle such as
        // FLZ13): never mask a 5th supernumerary cysteine (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
        return Vec::new();
    }
    if component.len() <= 4 {
        return component.to_vec();
    }
    let mut chosen = already_masked;
    if chosen.is_empty() {
        let mut best_seed = component[0];
        let mut best_sum = f32::INFINITY;
        for &u in component {
            let sum: f32 = component
                .iter()
                .map(|&v| dist_sq(donors[u].3, donors[v].3))
                .sum();
            if sum < best_sum {
                best_sum = sum;
                best_seed = u;
            }
        }
        chosen.push(best_seed);
    }
    while chosen.len() < 4 {
        let mut best_next = None;
        let mut best_sum = f32::INFINITY;
        for &cand in component {
            if chosen.contains(&cand) {
                continue;
            }
            let sum: f32 = chosen
                .iter()
                .map(|&u| dist_sq(donors[cand].3, donors[u].3))
                .sum();
            if sum < best_sum {
                best_sum = sum;
                best_next = Some(cand);
            }
        }
        let Some(next) = best_next else {
            break;
        };
        chosen.push(next);
    }
    chosen
}

fn collect_znf_domain_donors(
    dom: &AdmittedDomainTemplate<'_>,
    construct_residues: &[Residue],
    span: ConstructSpan1,
) -> Vec<(usize, ConstructPos1, bool, [f32; 3])> {
    let atoms0 = &dom.p3d.atoms0;
    let construct_len = construct_residues.len();
    let s0 = usize::from(span.start_1based().saturating_sub(1)).min(construct_len);
    let e0 = usize::from(span.end_1based()).min(construct_len);
    let mut donors = Vec::new();
    for (q0, &res) in construct_residues.iter().enumerate().take(e0).skip(s0) {
        if !matches!(res, Residue::C | Residue::H) {
            continue;
        }
        let Some(local_q0) = dom.residue_map.construct0_to_local(q0) else {
            continue;
        };
        let Some(a_idx) = dom.proj.construct_to_atom_usize(local_q0) else {
            continue;
        };
        let Some(atom) = atoms0.get(a_idx) else {
            continue;
        };
        let coord = if is_finite_xyz(atom.cb) {
            atom.cb
        } else if is_finite_xyz(atom.ca) {
            atom.ca
        } else {
            continue;
        };
        if let Some(pos1) = q0.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            donors.push((a_idx, pos1, res == Residue::C, coord));
        }
    }
    donors
}

/// Collects `(atom_idx, construct_pos1, is_binuclear)` triples for construct `Residue::C` sites
/// inside canonical zinc-finger `.pdom` spans (`is_znf_pfam_domain_label`) that belong to a
/// 3D-connected `{Cys, His}` coordination shell (`>= 3` donors, `>= 2` Cys within `d_Cb <= 10.5 Å`).
///
/// Mononuclear `ZnF` families (`is_binuclear == false`) enforce tetrahedral valence (`K = 4`,
/// never over-masking supernumerary neighboring cysteines such as `SSCCLC` in FLZ13), whereas
/// binuclear 2-Zn2+ families (RING/PHD/LIM/FYVE/dual-C4) also set `motif_binuclear_ligand_mask`.
/// Activates strictly when `dom.modality.disulfide_authority() == ApoPredictedMaskZnfPfam`.
fn collect_apo_znf_shell_cys_atoms(
    dom: &AdmittedDomainTemplate<'_>,
    shared: &UnifiedWindowEvalShared<'_>,
    base_metal_mask: Option<&[bool]>,
) -> Vec<(usize, ConstructPos1, bool)> {
    if dom.modality.disulfide_authority() != DisulfideAuthority::ApoPredictedMaskZnfPfam {
        return Vec::new();
    }
    let has_znf = shared.labeled_domains.iter().any(|d| {
        d.family_name
            .as_deref()
            .is_some_and(crate::linkers_orthologs::is_znf_pfam_domain_label)
    });
    if !has_znf {
        return Vec::new();
    }
    let mut masked = Vec::new();
    for ld in shared.labeled_domains {
        let Some(fname) = ld.family_name.as_deref() else {
            continue;
        };
        if !crate::linkers_orthologs::is_znf_pfam_domain_label(fname) {
            continue;
        }
        let is_binuclear = crate::linkers_orthologs::is_binuclear_znf_pfam_domain_label(fname);
        let donors = collect_znf_domain_donors(dom, shared.construct_residues, ld.span);
        if donors.len() < 3 {
            continue;
        }
        if !is_binuclear {
            let domain_already_masked = donors
                .iter()
                .filter(|d| base_metal_mask.is_some_and(|m| m.get(d.0).copied().unwrap_or(false)))
                .count();
            if domain_already_masked >= 4 {
                // Mononuclear ZnF domain is already tetrahedrally saturated (`K = 4`, e.g.
                // PROSITE/3D-corroborated FLZ13 C4 knuckle): never mask a 5th supernumerary Cys.
                continue;
            }
        }
        let mut visited = vec![false; donors.len()];
        let mut stack = Vec::with_capacity(donors.len());
        let mut component = Vec::with_capacity(donors.len());
        for start in 0..donors.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            component.clear();
            stack.push(start);
            while let Some(u) = stack.pop() {
                component.push(u);
                let cu = donors[u].3;
                for v in 0..donors.len() {
                    if !visited[v] && dist_sq(cu, donors[v].3) <= ZNF_COORD_SHELL_MAX_CB_SQ {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            let cys_in_comp = component.iter().filter(|&&idx| donors[idx].2).count();
            if component.len() >= 3 && cys_in_comp >= 2 {
                let selected = if is_binuclear {
                    component.clone()
                } else {
                    select_mononuclear_tetrahedral_donors(&donors, &component, base_metal_mask)
                };
                for idx in selected {
                    if donors[idx].2 {
                        masked.push((donors[idx].0, donors[idx].1, is_binuclear));
                    }
                }
            }
        }
    }
    masked
}

fn overlay_apo_znf_metal_masks(
    atom_len: usize,
    base_metal: Option<&[bool]>,
    base_binuclear: Option<&[bool]>,
    znf_atoms: &[(usize, ConstructPos1, bool)],
    znf_suppressed_cys_1based: &mut Vec<ConstructPos1>,
) -> (Vec<bool>, Vec<bool>) {
    let clone_resized = |base: Option<&[bool]>| -> Vec<bool> {
        base.map_or_else(
            || vec![false; atom_len],
            |m| {
                let mut v = m.to_vec();
                v.resize(atom_len, false);
                v
            },
        )
    };
    let mut metal_buf = clone_resized(base_metal);
    let mut binuc_buf = clone_resized(base_binuclear);
    for &(a_idx, pos1, is_binuclear) in znf_atoms {
        if let Some(slot) = metal_buf.get_mut(a_idx) {
            *slot = true;
        }
        if is_binuclear && let Some(bslot) = binuc_buf.get_mut(a_idx) {
            *bslot = true;
        }
        znf_suppressed_cys_1based.push(pos1);
    }
    (metal_buf, binuc_buf)
}

fn project_domain_msa_metal_freqs(
    dom: &AdmittedDomainTemplate<'_>,
    seq_for_audit: &[Residue],
    atoms_len: usize,
) -> Option<(f32, Vec<f32>)> {
    let evo = dom.evo?;
    let cols = evo.aligned_cols?;
    let msa = MsaAtomConservationCtx {
        clade_profile: evo.clade_profile,
        aligned_query_cols: cols,
    };
    let freqs = project_msa_cys_his_freq_to_atoms(msa, &dom.proj, seq_for_audit, atoms_len)?;
    Some((evo.clade_profile.neff, freqs))
}

struct DomainBaseMetalMasks<'a> {
    seq_for_audit: &'a [Residue],
    base_metal_mask: Option<&'a [bool]>,
    base_binuclear_mask: Option<&'a [bool]>,
}

fn prepare_window_metal_masks_for_domain<'a>(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &'a [Residue],
    shared: &'a UnifiedWindowEvalShared<'_>,
    win_holo: Option<&WindowHoloVetting>,
    disulfide_untrusted_mask: Option<&[bool]>,
    owned_metal_prep: &'a mut Option<Window3dMetalMasksAndSeq>,
) -> DomainBaseMetalMasks<'a> {
    if dom.from_primary_spine {
        let sc = &shared.spine.core;
        return DomainBaseMetalMasks {
            seq_for_audit: sc.owned_atom_seq.as_deref().unwrap_or(win_slice),
            base_metal_mask: (!sc.motif_metal_ligand_mask.is_empty())
                .then_some(sc.motif_metal_ligand_mask.as_slice()),
            base_binuclear_mask: (!sc.motif_binuclear_ligand_mask.is_empty())
                .then_some(sc.motif_binuclear_ligand_mask.as_slice()),
        };
    }
    if let Some(holo) = win_holo {
        let prep = owned_metal_prep.insert(build_window_3d_metal_masks_and_atom_seq(
            &Window3dMetalMasksInput {
                p3d_ctx: dom.p3d.as_ref(),
                win_residues: win_slice,
                proj: &dom.proj,
                direct_fes_cys_construct_indices: &holo.local_direct_fes_cys,
                vetted_primary_metal_atom_contacts: holo
                    .vetted_primary_metal_atom_contacts
                    .as_ref(),
                direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
                disulfide_register_untrusted_mask: disulfide_untrusted_mask,
            },
        ));
        return DomainBaseMetalMasks {
            seq_for_audit: prep.owned_atom_seq.as_deref().unwrap_or(win_slice),
            base_metal_mask: (!prep.motif_metal_ligand_mask.is_empty())
                .then_some(prep.motif_metal_ligand_mask.as_slice()),
            base_binuclear_mask: (!prep.motif_binuclear_ligand_mask.is_empty())
                .then_some(prep.motif_binuclear_ligand_mask.as_slice()),
        };
    }
    DomainBaseMetalMasks {
        seq_for_audit: win_slice,
        base_metal_mask: None,
        base_binuclear_mask: None,
    }
}

fn run_domain_window_hse_sap(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    shared: &UnifiedWindowEvalShared<'_>,
    win_holo: Option<&WindowHoloVetting>,
    znf_suppressed_cys_1based: &mut Vec<ConstructPos1>,
) -> WindowHseOutput {
    let p3d = dom.p3d.as_ref();
    let disulfide_untrusted_mask = dom.proj.build_disulfide_register_untrusted_atom_mask(
        p3d,
        win_slice,
        (!dom.from_primary_spine).then_some(&dom.residue_map),
    );
    let mut owned_metal_prep = None;
    let DomainBaseMetalMasks {
        seq_for_audit,
        base_metal_mask,
        base_binuclear_mask,
    } = prepare_window_metal_masks_for_domain(
        dom,
        win_slice,
        shared,
        win_holo,
        disulfide_untrusted_mask.as_deref(),
        &mut owned_metal_prep,
    );
    let znf_atoms = collect_apo_znf_shell_cys_atoms(dom, shared, base_metal_mask);
    let znf_overlay = (!znf_atoms.is_empty()).then(|| {
        overlay_apo_znf_metal_masks(
            p3d.atoms0.len(),
            base_metal_mask,
            base_binuclear_mask,
            &znf_atoms,
            znf_suppressed_cys_1based,
        )
    });
    let (motif_metal_mask, motif_binuclear_mask) = match znf_overlay.as_ref() {
        Some((m, b)) => (Some(m.as_slice()), Some(b.as_slice())),
        None => (base_metal_mask, base_binuclear_mask),
    };
    let atom_masks =
        project_window_atom_masks(&dom.proj, shared, &dom.residue_map, dom.from_primary_spine);
    let msa_metal_freqs = project_domain_msa_metal_freqs(dom, seq_for_audit, p3d.atoms0.len());
    let msa_metal_ligand_conservation =
        msa_metal_freqs
            .as_ref()
            .map(|(neff, freqs)| pvault_3d::hse::MsaMetalLigandConservation {
                neff: *neff,
                cys_his_freq_per_atom: freqs.as_slice(),
            });
    let apo_mode = pvault_3d::hse::ApoMetalTrilaterationMode::from_experimental_and_cofactors(
        dom.modality.is_experimental(),
        &p3d.resolved_3d.bound_cofactors,
    );
    let min_predicted_plddt = match dom.modality.disorder_overlay_policy() {
        crate::structural_model::DisorderOverlayPolicy::PredictedSelf { floor } => floor,
        crate::structural_model::DisorderOverlayPolicy::ExperimentalLiteralCoordinates => 50,
    };
    let (per_res, summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_in::<ModelAtom>(&pvault_3d::HseSapInput {
            atoms: &p3d.atoms0,
            residues: Some(seq_for_audit),
            col_entropies: None,
            quality_track: p3d.quality_track(),
            quaternary_interface_mask: Some(atom_masks.iface.as_bool_slice()),
            excised_atom_mask: Some(atom_masks.excised.as_bool_slice()),
            membrane_tm_atom_mask: Some(atom_masks.membrane_tm.as_bool_slice()),
            motif_metal_ligand_mask: motif_metal_mask,
            motif_binuclear_ligand_mask: motif_binuclear_mask,
            polymer_gap_runs: p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
            coord_mode: pvault_3d::HseCoordinateMode::DenseModelAtom1Based,
            chi_frame: dom.modality.trusted_chi_frame(p3d),
            native_residues: (!dom.proj.is_identity).then_some(p3d.active_3d_residues()),
            msa_metal_ligand_conservation,
            interchain_disulfide_mask: atom_masks.ic_ss.as_ref().map(FrameMask::as_bool_slice),
            apo_metal_trilateration_mode: apo_mode,
            disulfide_register_untrusted_mask: disulfide_untrusted_mask.as_deref(),
            min_predicted_plddt,
            cys_list_limit: pvault_3d::CysAuditListLimit::Untruncated,
            cryo_em_twilight_policy: pvault_3d::CryoEmTwilightPolicy::from_experimental_resolution(
                dom.modality.is_experimental(),
                p3d.resolved_3d.resolution_angstroms,
            ),
        });
    let excised_disulfide_partners = collect_domain_excised_disulfide_partners(
        dom,
        win_slice,
        shared,
        &atom_masks,
        disulfide_untrusted_mask.as_deref(),
        &per_res,
    );
    WindowHseOutput {
        per_res,
        summary,
        excised_disulfide_partners,
    }
}

fn collect_unpaired_domain_cys_atoms(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    atom_masks: &WindowAtomMasks,
    disulfide_untrusted_mask: Option<&[bool]>,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> Vec<usize> {
    let excised_slice = atom_masks.excised.as_bool_slice();
    let ic_ss_slice = atom_masks.ic_ss.as_ref().map(FrameMask::as_bool_slice);
    let mut mapped_unpaired_cys_atoms = Vec::new();
    for (local_q0, &res) in win_slice.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        let Some(atom_idx) = dom.proj.construct_to_atom_usize(local_q0) else {
            continue;
        };
        if excised_slice.get(atom_idx).copied().unwrap_or(false)
            || ic_ss_slice
                .and_then(|m| m.get(atom_idx))
                .copied()
                .unwrap_or(false)
            || disulfide_untrusted_mask
                .and_then(|m| m.get(atom_idx))
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
        if matches!(
            per_res.get(atom_idx).and_then(|r| r.cys_redox_state),
            Some(
                pvault_3d::CysRedoxState::ExposedFreeThiol
                    | pvault_3d::CysRedoxState::BuriedFreeThiol
            )
        ) {
            mapped_unpaired_cys_atoms.push(atom_idx);
        }
    }
    mapped_unpaired_cys_atoms
}

fn build_construct_residue_at_atom_map(
    dom: &AdmittedDomainTemplate<'_>,
    native_residues: &[Residue],
    win_slice: &[Residue],
    shared: &UnifiedWindowEvalShared<'_>,
    full_proj: Option<&AtomConstructProjection<Construct>>,
    n: usize,
) -> Option<Vec<Option<Residue>>> {
    // INV-W8-1: enable non-Cys point-substitution detection (`MutatedToNonCys`) strictly on
    // high-identity (`>= 80%`) or explicitly parent-anchored templates so natural ortholog
    // substitutions on unanchored queries never false-fire (`wt_specificity` 0.0000 WT FPR).
    let proj_cov = dom
        .proj
        .projected_identity_and_coverage(native_residues, win_slice, 0);
    (shared.is_parent_anchored || proj_cov.pct_id_1d >= 80).then(|| {
        (0..n)
            .map(|b| {
                dom.proj
                    .atom_to_construct_usize(b)
                    .and_then(|q0| win_slice.get(q0).copied())
                    .or_else(|| {
                        full_proj.and_then(|fp| {
                            fp.atom_to_construct_usize(b)
                                .and_then(|q0| shared.construct_residues.get(q0).copied())
                        })
                    })
            })
            .collect()
    })
}

fn resolve_domain_atom_construct_pos1(
    dom: &AdmittedDomainTemplate<'_>,
    atom_idx: usize,
) -> Option<ConstructPos1> {
    let local_q0 = dom.proj.atom_to_construct_usize(atom_idx)?;
    let construct_q0 = if dom.from_primary_spine {
        local_q0
    } else {
        dom.residue_map.local_to_construct0(local_q0)?
    };
    construct_q0
        .checked_add(1)
        .and_then(ConstructPos1::try_from_usize)
}

fn resolve_excised_partner_construct_pos1(
    dom: &AdmittedDomainTemplate<'_>,
    full_proj: Option<&AtomConstructProjection>,
    partner_atom_idx: usize,
) -> Option<ConstructPos1> {
    resolve_domain_atom_construct_pos1(dom, partner_atom_idx).or_else(|| {
        full_proj
            .and_then(|fp| fp.atom_to_construct_usize(partner_atom_idx))
            .and_then(|q0| q0.checked_add(1).and_then(ConstructPos1::try_from_usize))
    })
}

fn collect_domain_excised_disulfide_partners(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    shared: &UnifiedWindowEvalShared<'_>,
    atom_masks: &WindowAtomMasks,
    disulfide_untrusted_mask: Option<&[bool]>,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> Vec<ExcisedDisulfidePartnerEntry> {
    if dom.modality.disulfide_authority() != DisulfideAuthority::ExperimentalSgVerified
        || dom.modality.sidechain_authority() == SidechainAuthority::AbstainLowRes
    {
        return Vec::new();
    }
    let p3d = dom.p3d.as_ref();
    let n = p3d.atoms0.len();
    let native_residues = p3d.active_3d_residues();
    if n < 2 || native_residues.len() < n {
        return Vec::new();
    }
    let mapped_unpaired_cys_atoms = collect_unpaired_domain_cys_atoms(
        dom,
        win_slice,
        atom_masks,
        disulfide_untrusted_mask,
        per_res,
    );
    if mapped_unpaired_cys_atoms.is_empty() {
        return Vec::new();
    }
    let full_proj = shared
        .is_composite_windows
        .then(|| AtomConstructProjection::<Construct>::build(p3d, shared.construct_residues));
    let unmapped_atom_mask: Vec<bool> = (0..n)
        .map(|b| {
            dom.proj.atom_to_construct_usize(b).is_none()
                && full_proj
                    .as_ref()
                    .is_none_or(|fp| fp.atom_to_construct_usize(b).is_none())
        })
        .collect();
    let construct_res_at_atom_buf = build_construct_residue_at_atom_map(
        dom,
        native_residues,
        win_slice,
        shared,
        full_proj.as_ref(),
        n,
    );
    let has_broken_native_cys = (0..n).any(|b| {
        native_residues[b] == Residue::C
            && (unmapped_atom_mask[b]
                || construct_res_at_atom_buf
                    .as_ref()
                    .is_some_and(|m| m.get(b).copied().flatten().is_some_and(|r| r != Residue::C)))
    });
    if !has_broken_native_cys {
        return Vec::new();
    }
    let broken = pvault_3d::hse::find_excised_native_disulfide_partners(
        &pvault_3d::hse::ExcisedDisulfidePartnerInput {
            atoms: &p3d.atoms0,
            native_residues,
            gap_runs: p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
            chi_frame: dom.modality.trusted_chi_frame(p3d),
            mapped_unpaired_cys_atoms: &mapped_unpaired_cys_atoms,
            unmapped_atom_mask: &unmapped_atom_mask,
            construct_residue_at_atom: construct_res_at_atom_buf.as_deref(),
        },
    );
    if broken.is_empty() {
        return Vec::new();
    }
    let template_accession = p3d
        .resolved_3d
        .primary_accession
        .clone()
        .unwrap_or_default();
    let mut entries = Vec::with_capacity(broken.len());
    for item in broken {
        let (Some(construct_cys_1based), Ok(template_partner_atom_1based)) = (
            resolve_domain_atom_construct_pos1(dom, item.retained_cys_atom_idx),
            u16::try_from(item.partner_atom_idx.saturating_add(1)),
        ) else {
            continue;
        };
        let construct_partner_pos1 =
            resolve_excised_partner_construct_pos1(dom, full_proj.as_ref(), item.partner_atom_idx);
        entries.push(ExcisedDisulfidePartnerEntry {
            construct_cys_1based,
            construct_partner_pos1,
            template_partner_atom_1based,
            template_accession: template_accession.clone(),
            cause: item.cause,
            mutant_residue: item.mutant_residue,
        });
    }
    entries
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
    for &q0 in &holo.construct_direct_fes_cys {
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
    // Single-pass DOMAK completeness (`INV-LANE2-3`): runs prescan, cached DSSP, AABB contacts,
    // and DOMAK partitioning at most ONCE per template while preserving exact total-order
    // precedence (`InteriorSseDeletion (3) > TruncatedTemplateFallback (2)`).
    let run_fallback = !suppress_template_fallback;
    let mut win_comp = crate::domak_3d::evaluate_construct_template_completeness(
        p3d,
        proj,
        win_slice,
        run_fallback,
    );
    if !matches!(win_comp, DomainCompleteness::InteriorSseDeletion { .. })
        && let Some(afdb) = afdb_track
    {
        let afdb_comp = crate::domak_3d::evaluate_construct_template_completeness(
            afdb.p3d.as_ref(),
            &afdb.projection,
            win_slice,
            run_fallback && !win_comp.is_truncated(),
        );
        win_comp = merge_domain_completeness(win_comp, afdb_comp);
    }
    win_comp
}

pub(crate) struct EvaluatedDomainStep {
    pub(crate) projected: ProjectedDomain3d,
    pub(crate) single_meta: Option<(Arc<PrecomputedCluster3d>, Option<u8>)>,
}

fn record_domain_cys_and_disulfides(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    hse: &WindowHseOutput,
    acc: &mut Domain3dEvalAccumulators,
) {
    let opt_map = (!dom.from_primary_spine).then_some(&dom.residue_map);
    append_untruncated_3d_cys_with_map(
        win_slice,
        &dom.proj,
        &hse.per_res,
        opt_map,
        &mut acc.disulfide_bonded_cys_1based,
        &mut acc.redox_occupied_cys_1based,
    );
    for pair in &hse.summary.ambiguous_cryoem_disulfide_pairs {
        let (ai, aj) = (pair.res_i_1based, pair.res_j_1based);
        let Some(qi) = dom.proj.atom_to_construct_usize(ai.to_0based().as_usize()) else {
            continue;
        };
        let Some(qj) = dom.proj.atom_to_construct_usize(aj.to_0based().as_usize()) else {
            continue;
        };
        if win_slice.get(qi) != Some(&Residue::C) || win_slice.get(qj) != Some(&Residue::C) {
            continue;
        }
        let ci = opt_map
            .and_then(|m| m.local_to_construct0(qi))
            .unwrap_or(qi);
        let cj = opt_map
            .and_then(|m| m.local_to_construct0(qj))
            .unwrap_or(qj);
        if let (Some(pi), Some(pj)) = (
            ConstructPos1::try_from_usize(ci.saturating_add(1)),
            ConstructPos1::try_from_usize(cj.saturating_add(1)),
        ) && pi != pj
        {
            acc.ambiguous_cryoem_disulfide_pairs
                .push((pi.min(pj), pi.max(pj)));
        }
    }
}

/// Closed 1-byte verdict for the mature proteolytically processed experimental PDB exemption
/// (`INV-2`, e.g., Human Insulin `1BEN_A` 21 aa / `1BEN_B` 30 aa vs. `PF00049` preproinsulin
/// `p50 = 63 aa`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum MaturePdbExemptionVerdict {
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

pub(crate) fn experimental_pdb_polymer_len(p3d: &PrecomputedCluster3d) -> usize {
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
fn evaluate_mature_experimental_pdb_pdom_exemption<S: VaultStorage>(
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
    // INV-W11-CLEAVED-PDB-GUARD-4: Reject cleaved/split globular PDB chains (e.g., split GFP
    // `2G2S_B` 172 aa vs `PF01353` `p50 = 211 aa` in a heteromeric complex) using an $O(1)$
    // zero-copy predicate while preserving short mature proteolytically processed peptides
    // (`< 60 aa`, e.g., Insulin `1BEN_A` 21 aa / `1BEN_B` 30 aa vs `PF00049` `p50 = 63 aa`).
    if pdb_polymer_len >= 60
        && (is_p3d_chain_heteromeric_assembly1(p3d_reader, p3d)
            || usize::from(family_p50_aa) >= 100)
    {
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

fn apply_low_res_sidechain_guard_to_domain_surface(
    modality: Domain3dModality,
    p3d: &PrecomputedCluster3d,
    win_surf: &mut ChainSurfaceAuditDto,
    acc: &mut Domain3dEvalAccumulators,
) {
    if modality.sidechain_authority() == SidechainAuthority::AbstainLowRes {
        let cleared_exposed = win_surf
            .exposed_free_cysteines_total_count
            .max(u16::try_from(win_surf.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
        let cleared_free = cleared_exposed.saturating_add(win_surf.buried_free_cysteines_count);
        acc.abstained_low_res_free_cys_count = acc
            .abstained_low_res_free_cys_count
            .saturating_add(cleared_free);
        win_surf.exposed_free_cysteines.clear();
        win_surf.exposed_free_cysteines_total_count = 0;
        win_surf.buried_free_cysteines_count = 0;
        acc.low_res_guarded_domain_count = acc.low_res_guarded_domain_count.saturating_add(1);
        if let Some(rx100) = modality.guarded_resolution_x100(p3d) {
            acc.guarded_low_res_max_a_x100 = Some(
                acc.guarded_low_res_max_a_x100
                    .map_or(rx100, |prev| prev.max(rx100)),
            );
        }
    } else {
        acc.trusted_domain_count = acc.trusted_domain_count.saturating_add(1);
    }
}

/// Derives per-domain globular compactness for [`Structural3dRegime::resolve`]:
/// - Predicted models use their precomputed `PredictedApo { fold }`.
/// - Experimental domains query $O(1)$ cached `classify_3d_fold_authority(p3d)` and additionally
///   recognize covalently disulfide-locked NMR folds (`>= 2` verified `SG–SG` disulfides, e.g.,
///   `2KQP_A` proinsulin) as `GlobularCompact` without reintroducing NMR sub-modality variants or
///   AFDB disorder overlay.
#[inline]
#[must_use]
fn is_domain_globular_compact(
    modality: Domain3dModality,
    p3d: &PrecomputedCluster3d,
    verified_disulfide_pairs: u16,
) -> bool {
    match modality {
        Domain3dModality::PredictedApo { fold } => fold == GlobularFoldAuthority::GlobularCompact,
        Domain3dModality::ExperimentalNmr { .. } if verified_disulfide_pairs >= 2 => true,
        Domain3dModality::ExperimentalAtomic { .. }
        | Domain3dModality::ExperimentalNmr { .. }
        | Domain3dModality::ExperimentalLowRes { .. } => {
            crate::structural_model::classify_3d_fold_authority(p3d)
                == GlobularFoldAuthority::GlobularCompact
        }
    }
}

#[inline]
#[must_use]
pub(crate) fn reconcile_window_domain_completeness(
    cur: DomainCompleteness,
    win_comp: DomainCompleteness,
    high_id_3d_corroborates: bool,
) -> DomainCompleteness {
    let pdom_non_severe_trunc = matches!(cur, DomainCompleteness::TruncatedPdom { .. })
        && !cur.is_severe_globular_truncation();
    if pdom_non_severe_trunc
        && (matches!(win_comp, DomainCompleteness::InteriorSseDeletion { .. })
            || (high_id_3d_corroborates
                && matches!(
                    win_comp,
                    DomainCompleteness::TruncatedTemplateFallback { .. }
                )))
    {
        // INV-W8-8: never allow a non-severe `TruncatedPdom` (`!is_severe_globular_truncation()`)
        // to shadow a 3D-DSSP-verified `InteriorSseDeletion` or high-ID `TruncatedTemplateFallback`.
        win_comp
    } else {
        merge_domain_completeness(cur, win_comp)
    }
}

fn update_window_domain_completeness<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    shared: &UnifiedWindowEvalShared<'_>,
    acc: &mut Domain3dEvalAccumulators,
) {
    let p3d = dom.p3d.as_ref();
    let pdom_non_severe_trunc = matches!(
        acc.domain_completeness,
        DomainCompleteness::TruncatedPdom { .. }
    ) && !acc.domain_completeness.is_severe_globular_truncation();
    let proj_cov = dom
        .proj
        .projected_identity_and_coverage(p3d.active_3d_residues(), win_slice, 0);
    let high_id_3d_corroborates = pdom_non_severe_trunc && proj_cov.pct_id_1d >= 80;
    // INV-W9-SPAN-DISJOINT-8: when a high-identity (`>= 80%`) match retains `< 75%` of a
    // full-length `.p3d` template (e.g., `CA2 1..98` on `4QK3_A` at `36%` target cov whose vault
    // hit landed on a fragment cluster), ALWAYS run DOMAK `TruncatedTemplateFallback` even when
    // `.pdom` bounds are present.
    let template_severely_under_covered = proj_cov.pct_id_1d >= 80
        && !p3d.atoms0.is_empty()
        && proj_cov.aligned_pairs.saturating_mul(100) < p3d.atoms0.len().saturating_mul(75);
    let suppress_template_fallback = if high_id_3d_corroborates || template_severely_under_covered {
        false
    } else if shared.is_composite_windows {
        window_covered_by_bounded_pdom(shared.labeled_domains, &dom.residue_map)
    } else {
        shared.pdom_bounds.is_present()
    };
    let afdb_for_domak = dom
        .from_primary_spine
        .then_some(shared.spine.core.afdb_disorder_track.as_ref())
        .flatten();
    let win_comp = evaluate_window_domain_completeness(
        p3d,
        afdb_for_domak,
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
        acc.domain_completeness = reconcile_window_domain_completeness(
            acc.domain_completeness,
            win_comp,
            high_id_3d_corroborates,
        );
    }
}

pub(crate) fn evaluate_single_admitted_domain<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    mut dom: AdmittedDomainTemplate<'_>,
    shared: &UnifiedWindowEvalShared<'_>,
    acc: &mut Domain3dEvalAccumulators,
) -> EvaluatedDomainStep {
    let win_residues = dom.residue_map.extract_residues(shared.construct_residues);
    let win_slice: &[Residue] = &win_residues;
    let p3d = dom.p3d.as_ref();
    let win_holo = dom.holo.take();
    if let Some(ref holo) = win_holo {
        merge_stage31_window_holo_into_acc(holo, &dom.residue_map, acc);
    }

    let hse = run_domain_window_hse_sap(
        &dom,
        win_slice,
        shared,
        win_holo.as_ref(),
        &mut acc.znf_suppressed_cys_1based,
    );
    acc.any_globular_compact_domain |=
        is_domain_globular_compact(dom.modality, p3d, hse.summary.disulfide_pairs_total_count);
    if matches!(dom.modality, Domain3dModality::ExperimentalNmr { .. }) {
        acc.nmr_disulfide_pairs_total_count = acc
            .nmr_disulfide_pairs_total_count
            .saturating_add(usize::from(hse.summary.disulfide_pairs_total_count));
    }
    record_domain_cys_and_disulfides(&dom, win_slice, &hse, acc);
    acc.excised_disulfide_partners
        .extend(hse.excised_disulfide_partners);
    let opt_res_map = (!dom.from_primary_spine).then_some(&dom.residue_map);
    acc.excised_active_sites.extend(
        crate::chain_eval::excised_active_site::detect_excised_metal_or_catalytic_sites(
            p3d_reader,
            p3d,
            &dom.proj,
            win_slice,
            opt_res_map,
        ),
    );

    update_window_domain_completeness(p3d_reader, &dom, win_slice, shared, acc);
    let mut win_surf = dom.proj.project_surface_summary(hse.summary, win_slice);
    apply_low_res_sidechain_guard_to_domain_surface(dom.modality, p3d, &mut win_surf, acc);
    let single_meta = dom
        .from_primary_spine
        .then(|| (Arc::clone(&dom.p3d), win_surf.template_coverage_pct));
    acc.surf_acc
        .push_window_surface(win_surf, &dom.residue_map, &dom.provenance_segments);

    let (
        vetted_cofactor_contacts,
        vetted_metal_atom_contacts,
        verified_cofactor_spans,
        direct_fes_cys_construct_indices,
        sibling_apo_corroboration,
    ) = if let Some(holo) = win_holo {
        (
            holo.construct_vetted_contacts,
            holo.vetted_primary_metal_atom_contacts,
            holo.construct_verified_cofactor_spans,
            holo.construct_direct_fes_cys,
            holo.sibling_apo_corroboration,
        )
    } else {
        (
            shared.spine.vetted_cofactor_contacts.clone(),
            shared.spine.vetted_primary_metal_atom_contacts.clone(),
            shared.spine.verified_3d_cofactor_spans.clone(),
            shared.spine.direct_fes_cys_construct_indices.clone(),
            shared.spine.sibling_apo_corroboration,
        )
    };
    let projected = ProjectedDomain3d {
        topology: dom.topology,
        residue_map: dom.residue_map,
        template: dom.p3d,
        projection: dom.proj,
        vetted_cofactor_contacts,
        vetted_metal_atom_contacts,
        verified_cofactor_spans,
        direct_fes_cys_construct_indices,
        provenance_segments: dom.provenance_segments,
        per_res_hse: hse.per_res,
        modality: dom.modality,
        sibling_apo_corroboration,
    };
    EvaluatedDomainStep {
        projected,
        single_meta,
    }
}

pub(crate) fn collect_spine_disulfide_and_redox_cys(
    spine: &PrecomputedChainSpine,
    include_spine_redox: bool,
    znf_suppressed_cys_1based: &[ConstructPos1],
    disulfide_bonded: &mut Vec<ConstructPos1>,
    redox_occupied: &mut Vec<ConstructPos1>,
) {
    if include_spine_redox {
        for anchor in &spine.core.anchors {
            if anchor.kind == CoreAnchorKind::DisulfideBridge {
                let p1_opt = ConstructPos1::new(anchor.core_start_pos());
                let p2_opt = ConstructPos1::new(anchor.core_end_pos());
                let suppressed = p1_opt.is_some_and(|p| znf_suppressed_cys_1based.contains(&p))
                    || p2_opt.is_some_and(|p| znf_suppressed_cys_1based.contains(&p));
                if suppressed {
                    continue;
                }
                if let Some(p1) = p1_opt {
                    disulfide_bonded.push(p1);
                    redox_occupied.push(p1);
                }
                if let Some(p2) = p2_opt {
                    disulfide_bonded.push(p2);
                    redox_occupied.push(p2);
                }
            }
        }
        for &q0 in &spine.direct_fes_cys_construct_indices {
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
        &acc.znf_suppressed_cys_1based,
        &mut acc.disulfide_bonded_cys_1based,
        &mut acc.redox_occupied_cys_1based,
    );
    acc.verified_3d_cofactors.sort_unstable();
    acc.verified_3d_cofactors.dedup();
    sort_and_dedup_verified_holo_cofactors(&mut acc.verified_3d_cofactor_spans);
    acc.disulfide_bonded_cys_1based.sort_unstable();
    acc.disulfide_bonded_cys_1based.dedup();
    acc.redox_occupied_cys_1based.sort_unstable();
    acc.redox_occupied_cys_1based.dedup();
    acc.excised_disulfide_partners.sort_by(|a, b| {
        (
            a.construct_cys_1based,
            a.template_partner_atom_1based,
            a.template_accession.as_str(),
        )
            .cmp(&(
                b.construct_cys_1based,
                b.template_partner_atom_1based,
                b.template_accession.as_str(),
            ))
    });
    acc.excised_disulfide_partners.dedup();
}

/// Shared single-authority raw 3D surface exclusion mask builder (`INV-AUDIT-STAGE-SSOT-2`).
pub(crate) fn build_surface_topology_masks_for_bounds(
    topology_spans: &[TopologySpanDto],
    signal_peptide_cleavage_pos: Option<ConstructPos1>,
    seq_len: usize,
    bounds: SurfaceEvalBounds,
) -> SurfaceTopologyMasks {
    let mut excised_mask = vec![false; seq_len];
    let mut membrane_tm_mask = vec![false; seq_len];
    for span in topology_spans {
        let start_idx = usize::from(span.span.start_1based().saturating_sub(1)).min(seq_len);
        let end_idx = usize::from(span.span.end_1based()).min(seq_len);
        if start_idx >= end_idx {
            continue;
        }
        match span.kind {
            TopologySpanKind::SignalPeptide => {
                excised_mask[start_idx..end_idx].fill(true);
            }
            TopologySpanKind::TransmembraneHelix => {
                membrane_tm_mask[start_idx..end_idx].fill(true);
            }
            TopologySpanKind::LowComplexityIdr | TopologySpanKind::CoiledCoil => {}
        }
    }
    if bounds == SurfaceEvalBounds::MaturePostSp
        && let Some(sp_end) = signal_peptide_cleavage_pos
    {
        let end0 = usize::from(sp_end.get()).min(seq_len);
        excised_mask[..end0].fill(true);
    }
    SurfaceTopologyMasks {
        excised: excised_mask,
        membrane_tm: membrane_tm_mask,
    }
}

/// Applies Stage-1 topology spans (`TM`, `SP`, `idr`), disulfide Cys, and verified 3D metal-ligand
/// flags onto a [`pvault_core::epistasis::PerResidue3dSiteTrack`] (`RM-171`, `INV-AUDIT-STAGE-SSOT-3`,
/// `INV-T1-7`).
fn apply_1d_topology_and_disulfide_flags(
    track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
    topology_spans: &[TopologySpanDto],
    disulfide_bonded_cys_1based: &[ConstructPos1],
    intrachain_disulfide_pairs: &[(ConstructPos1, ConstructPos1)],
    metal_coordinated_residues_1based: &[ConstructPos1],
) {
    use pvault_core::epistasis::Site1dFlags;

    let seq_len = track.len();
    for sp in topology_spans {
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
    // INV-W8-3: record symmetric intra-chain disulfide partners from the untruncated pair set
    // (prior to MAX_REPORTED_CYS_AUDIT_ENTRIES = 32 wire capping); inter-chain disulfide Cys keep
    // `disulfide_partner_pos1 = None`.
    for &(a1, b1) in intrachain_disulfide_pairs {
        let a0 = usize::from(a1.get().saturating_sub(1));
        let b0 = usize::from(b1.get().saturating_sub(1));
        if a0 < seq_len && b0 < seq_len && a0 != b0 {
            track.entries[a0].disulfide_partner_pos1 = Some(b1);
            track.entries[b0].disulfide_partner_pos1 = Some(a1);
        }
    }
    for &pos1 in metal_coordinated_residues_1based {
        let q0 = usize::from(pos1.get().saturating_sub(1));
        if let Some(slot) = track.entries.get_mut(q0) {
            slot.flags.set(Site1dFlags::METAL_LIGAND);
        }
    }
}

/// Closed 1-byte Stage-3 [`pvault_core::epistasis::PerResidue3dSiteTrack`] materialization mode
/// (`A6`, `INV-W9B-2`): keeps unparented single-construct audits at zero extra work while enabling
/// lightweight $O(L)$ covalent PTM chromophore-gap guards for explicit `parent + sequence` audits.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SiteTrackBuildMode {
    Skip = 1,
    SingleConstructGuardOnly = 2,
    FullBatch = 3,
}

const _: () = assert!(core::mem::size_of::<SiteTrackBuildMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SiteTrackBuildMode>>() == 1);

impl SiteTrackBuildMode {
    #[inline]
    #[must_use]
    const fn resolve(has_batch: bool, has_explicit_parent: bool) -> Self {
        if has_batch {
            Self::FullBatch
        } else if has_explicit_parent {
            Self::SingleConstructGuardOnly
        } else {
            Self::Skip
        }
    }
}

/// Builds the flat 1D per-residue 3D site track (`RM-171`, `INV-AUDIT-STAGE-SSOT-3`, `INV-T1-7`)
/// in one linear pass over evaluated Stage-3 domains using `.p3d` v5 ground truth (`HSE-up`,
/// Kabsch–Sander DSSP, vetted `PV3DCOF2` `cof:<CCD>`, `PV3DASM2` `iface:<partner>@<d:.1>A`,
/// disulfides, verified metal ligands, and Stage-1 `TM`/`SP`/`idr`).
struct SiteTrackInputs<'a> {
    construct_residues: &'a [Residue],
    explicit_parent_residues: Option<&'a [Residue]>,
    topology_spans: &'a [TopologySpanDto],
    labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    domains: &'a [ProjectedDomain3d],
    verified_3d_cofactors: &'a [CofactorCode],
    disulfide_bonded_cys_1based: &'a [ConstructPos1],
    intrachain_disulfide_pairs: &'a [(ConstructPos1, ConstructPos1)],
    metal_coordinated_residues_1based: &'a [ConstructPos1],
    mode: SiteTrackBuildMode,
}

pub(crate) fn is_gfp_chromophore_family_label(label: &str) -> bool {
    let trimmed = label.trim();
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("PF01353")
        || trimmed.eq_ignore_ascii_case("GFP")
        || trimmed.to_ascii_lowercase().contains("pf01353")
}

#[inline]
fn is_buried_gfp_chromophore_hse(
    per_res_hse: &[pvault_3d::ResidueSpatialHotspot],
    a0: usize,
    a1: usize,
    a2: usize,
) -> bool {
    use pvault_core::epistasis::ResidueBurialClass;
    let (Some(h0), Some(h1), Some(h2)) = (
        per_res_hse.get(a0),
        per_res_hse.get(a1),
        per_res_hse.get(a2),
    ) else {
        return false;
    };
    let b0 = ResidueBurialClass::from_hse_up(u16::from(h0.hse_up));
    let b1 = ResidueBurialClass::from_hse_up(u16::from(h1.hse_up));
    let b2 = ResidueBurialClass::from_hse_up(u16::from(h2.hse_up));
    // Central GFP β-barrel chromophore triad (`S65-Y66-G67` on `1GFL_A`: `[bnd, bnd, core]`)
    // has zero solvent-exposed `Surface` residues and at least one deeply buried `Core` residue,
    // cleanly excluding exterior surface β-turns such as `P42212` `T38-Y39-G40` (`[surf, bnd, bnd]`).
    b0 != ResidueBurialClass::Surface
        && b1 != ResidueBurialClass::Surface
        && b2 != ResidueBurialClass::Surface
        && matches!(
            (b0, b1, b2),
            (ResidueBurialClass::Core, _, _)
                | (_, ResidueBurialClass::Core, _)
                | (_, _, ResidueBurialClass::Core)
        )
}

#[inline]
fn triad_within_pf01353_span(
    c_q: usize,
    labeled_domains: &[crate::linkers_orthologs::LabeledDomainSpan],
) -> bool {
    let Ok(s1) = u16::try_from(c_q.saturating_add(1)) else {
        return false;
    };
    let Some(e1) = s1.checked_add(2) else {
        return false;
    };
    labeled_domains.iter().any(|ld| {
        ld.family_name
            .as_deref()
            .is_some_and(is_gfp_chromophore_family_label)
            && s1 >= ld.span.start_1based()
            && e1 <= ld.span.end_1based()
    })
}

/// Detects GFP-family (`PF01353`) `[STG]YG` chromophore triad 0-based start coordinates directly
/// on `parent_residues` against an experimental parent 3D template (`p3d`), covering both
/// 3-residue experimental `HETATM CRO` backbone gaps (`5N9O_A`) and buried modeled pre-cyclization
/// coordinates (`1GFL_A`, strictly gated on `p0..=p0+2` lying inside `parent_pf01353_spans_1based`
/// with zero `Surface` & `>= 1` `Core` `HSE-up`; `INV-W11B-GFP-TRIAD-GUARD-4`).
///
/// Reuses `precomputed_hse` when supplied (avoiding redundant `HSE-up` recomputation on Stage-3
/// admitted domains).
#[must_use]
pub(crate) fn collect_parent_chromophore_triad_starts_from_template(
    parent_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    parent_pf01353_spans_1based: &[ConstructSpan1],
    precomputed_hse: Option<&[pvault_3d::ResidueSpatialHotspot]>,
) -> Vec<usize> {
    use pvault_core::epistasis::is_gfp_chromophore_triplet;
    use pvault_core::types::{FrameProjection, ModelAtom, Pos0, SecondaryStructure};

    let mut starts = Vec::new();
    if parent_residues.len() < 5
        || !p3d
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
    {
        return starts;
    }
    let active_3d = p3d.active_3d_residues();
    if p3d.atoms0.is_empty() || active_3d.len() != p3d.atoms0.len() {
        return starts;
    }
    let has_pf01353_spans = !parent_pf01353_spans_1based.is_empty();
    if !has_pf01353_spans {
        let states = &p3d.dssp().states;
        let modeled_len = states.len();
        let sheet_count = states
            .iter()
            .filter(|&&ss| ss == SecondaryStructure::Sheet)
            .count();
        if modeled_len < 150 || sheet_count.saturating_mul(100) < modeled_len.saturating_mul(35) {
            return starts;
        }
    }
    let proj = FrameProjection::<Construct, ModelAtom>::build(parent_residues, active_3d);
    let owned_hse = (has_pf01353_spans && precomputed_hse.is_none()).then(|| {
        let (per_res, _) = pvault_3d::compute_spatial_conservation_hse_sap_in::<ModelAtom>(
            &pvault_3d::HseSapInput {
                atoms: &p3d.atoms0,
                residues: Some(active_3d),
                col_entropies: None,
                quality_track: p3d.quality_track(),
                quaternary_interface_mask: None,
                excised_atom_mask: None,
                membrane_tm_atom_mask: None,
                motif_metal_ligand_mask: None,
                motif_binuclear_ligand_mask: None,
                polymer_gap_runs: p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
                coord_mode: pvault_3d::HseCoordinateMode::DenseModelAtom1Based,
                chi_frame: None,
                native_residues: None,
                msa_metal_ligand_conservation: None,
                interchain_disulfide_mask: None,
                apo_metal_trilateration_mode: pvault_3d::hse::ApoMetalTrilaterationMode::Enabled,
                disulfide_register_untrusted_mask: None,
                min_predicted_plddt: 50,
                cys_list_limit: pvault_3d::CysAuditListLimit::WireCapped,
                cryo_em_twilight_policy: pvault_3d::CryoEmTwilightPolicy::StrictCutoffOnly,
            },
        );
        per_res
    });
    let per_res_hse = precomputed_hse.or(owned_hse.as_deref());
    for p0 in 1..parent_residues.len().saturating_sub(3) {
        if !is_gfp_chromophore_triplet(
            parent_residues[p0],
            parent_residues[p0 + 1],
            parent_residues[p0 + 2],
        ) {
            continue;
        }
        let a_prev = proj.project_raw_0based(p0 - 1).map(Pos0::as_usize);
        let a0 = proj.project_raw_0based(p0).map(Pos0::as_usize);
        let a1 = proj.project_raw_0based(p0 + 1).map(Pos0::as_usize);
        let a2 = proj.project_raw_0based(p0 + 2).map(Pos0::as_usize);
        let a_next = proj.project_raw_0based(p0 + 3).map(Pos0::as_usize);
        let is_exact_3aa_gap =
            a_prev.is_some() && a0.is_none() && a1.is_none() && a2.is_none() && a_next.is_some();
        let in_pf01353_span = u16::try_from(p0.saturating_add(1))
            .ok()
            .and_then(|s1| s1.checked_add(2).map(|e1| (s1, e1)))
            .is_some_and(|(s1, e1)| {
                parent_pf01353_spans_1based
                    .iter()
                    .any(|sp| s1 >= sp.start_1based() && e1 <= sp.end_1based())
            });
        let is_buried_modeled_pf01353 = in_pf01353_span
            && a0.is_some()
            && a1.is_some()
            && a2.is_some()
            && per_res_hse.is_some_and(|hse| {
                a0.zip(a1)
                    .zip(a2)
                    .is_some_and(|((i0, i1), i2)| is_buried_gfp_chromophore_hse(hse, i0, i1, i2))
            });
        if is_exact_3aa_gap || is_buried_modeled_pf01353 {
            starts.push(p0);
        }
    }
    starts
}

/// Detects runtime experimental 3-residue covalent chromophore backbone gaps (`[STG]YG` dropped
/// as `CRO` in PDB coordinates) AND buried modeled pre-cyclization `PF01353` `[STG]YG` triads
/// (`1GFL_A`, strictly gated on experimental `PF01353` + zero `Surface` & `>= 1` `Core` `HSE-up`
/// to exclude exterior surface turns like `P42212` `T38-Y39-G40`), setting
/// [`Site1dFlags::COVALENT_PTM_CHROMOPHORE`] on the 3 triad positions (`INV-5`, `Gap 2.2`, `A6`,
/// `INV-W11B-GFP-TRIAD-GUARD-4`).
///
/// When `explicit_parent_residues` is provided (e.g., single-construct `GFP Y66A` with
/// `parent = "P42212"`), aligns `construct_residues` onto `explicit_parent_residues` via
/// [`pvault_core::types::FrameProjection`] so a mutated chromophore triplet (`SAG` vs. parent
/// `SYG`) is still flagged on the exact construct-frame triad coordinates.
pub(crate) fn apply_covalent_ptm_chromophore_gap_flags(
    dom: &ProjectedDomain3d,
    construct_residues: &[Residue],
    explicit_parent_residues: Option<&[Residue]>,
    labeled_domains: &[crate::linkers_orthologs::LabeledDomainSpan],
    track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
) {
    use pvault_core::epistasis::{Site1dFlags, is_gfp_chromophore_triplet};
    use pvault_core::types::{FrameProjection, Pos0, SecondaryStructure};

    if !dom.modality.is_experimental() {
        return;
    }
    let has_gfp_family = labeled_domains.iter().any(|ld| {
        ld.family_name
            .as_deref()
            .is_some_and(is_gfp_chromophore_family_label)
    });
    if !has_gfp_family {
        let states = &dom.template.dssp().states;
        let modeled_len = states.len();
        let sheet_count = states
            .iter()
            .filter(|&&ss| ss == SecondaryStructure::Sheet)
            .count();
        if modeled_len < 150 || sheet_count.saturating_mul(100) < modeled_len.saturating_mul(35) {
            return;
        }
    }
    let parent_proj = explicit_parent_residues
        .filter(|p| !p.is_empty())
        .map(|parent_res| {
            FrameProjection::<Construct, Construct>::build(construct_residues, parent_res)
        });
    let construct_len = construct_residues.len().min(track.entries.len());
    for seg in dom.residue_map.segments() {
        if seg.len < 5 {
            continue;
        }
        for offset in 1..seg.len.saturating_sub(3) {
            let local_q = seg.local_start0 + offset;
            let c_q = seg.construct_start0 + offset;
            if c_q + 3 >= construct_len {
                break;
            }
            let a_prev = dom.projection.construct_to_atom_usize(local_q - 1);
            let a0 = dom.projection.construct_to_atom_usize(local_q);
            let a1 = dom.projection.construct_to_atom_usize(local_q + 1);
            let a2 = dom.projection.construct_to_atom_usize(local_q + 2);
            let a_next = dom.projection.construct_to_atom_usize(local_q + 3);
            let is_exact_3aa_gap = a_prev.is_some()
                && a0.is_none()
                && a1.is_none()
                && a2.is_none()
                && a_next.is_some();
            let is_buried_modeled_pf01353 = !is_exact_3aa_gap
                && has_gfp_family
                && triad_within_pf01353_span(c_q, labeled_domains)
                && a0.zip(a1).zip(a2).is_some_and(|((i0, i1), i2)| {
                    is_buried_gfp_chromophore_hse(&dom.per_res_hse, i0, i1, i2)
                });
            if !is_exact_3aa_gap && !is_buried_modeled_pf01353 {
                continue;
            }
            let construct_is_cro = is_gfp_chromophore_triplet(
                construct_residues[c_q],
                construct_residues[c_q + 1],
                construct_residues[c_q + 2],
            );
            let parent_is_cro = !construct_is_cro
                && parent_proj
                    .as_ref()
                    .zip(explicit_parent_residues)
                    .is_some_and(|(proj, parent_res)| {
                        let (Some(p0), Some(p1), Some(p2)) = (
                            proj.project_raw_0based(c_q).map(Pos0::as_usize),
                            proj.project_raw_0based(c_q + 1).map(Pos0::as_usize),
                            proj.project_raw_0based(c_q + 2).map(Pos0::as_usize),
                        ) else {
                            return false;
                        };
                        p1 == p0.saturating_add(1)
                            && p2 == p0.saturating_add(2)
                            && p2 < parent_res.len()
                            && is_gfp_chromophore_triplet(
                                parent_res[p0],
                                parent_res[p1],
                                parent_res[p2],
                            )
                    });
            if construct_is_cro || parent_is_cro {
                for k in 0..3 {
                    track.entries[c_q + k]
                        .flags
                        .set(Site1dFlags::COVALENT_PTM_CHROMOPHORE);
                }
            }
        }
    }
}

fn build_per_residue_3d_site_track<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    inp: &SiteTrackInputs<'_>,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> pvault_core::epistasis::PerResidue3dSiteTrack {
    use pvault_core::epistasis::{
        PerResidue3dSiteTrack, ResidueBurialClass, ResidueDsspClass, SmallAsciiTag,
    };
    use pvault_core::types::LigandSiteRankKey;

    if inp.mode == SiteTrackBuildMode::Skip {
        return PerResidue3dSiteTrack::default();
    }
    let construct_len = inp.construct_residues.len();
    let domains = inp.domains;
    let verified_3d_cofactors = inp.verified_3d_cofactors;
    let mut track = PerResidue3dSiteTrack::empty(construct_len);
    apply_1d_topology_and_disulfide_flags(
        &mut track,
        inp.topology_spans,
        inp.disulfide_bonded_cys_1based,
        inp.intrachain_disulfide_pairs,
        inp.metal_coordinated_residues_1based,
    );
    if domains.is_empty() || construct_len == 0 {
        return track;
    }
    if inp.mode == SiteTrackBuildMode::SingleConstructGuardOnly {
        for dom in domains {
            apply_covalent_ptm_chromophore_gap_flags(
                dom,
                inp.construct_residues,
                inp.explicit_parent_residues,
                inp.labeled_domains,
                &mut track,
            );
        }
        return track;
    }

    let mut best_cof_rank: Vec<Option<(LigandSiteRankKey, SmallAsciiTag)>> =
        vec![None; construct_len];

    for dom in domains {
        let dssp = dom.template.dssp();
        let quality = dom.template.quality_track();
        let exp_z = quality.exp_bfactor_z_scores(dom.template.atoms0.len());
        let oligomer_ctx = vep_cache.resolve_or_cache_oligomer_context(dom.template.as_ref());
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
                if dom.template.atoms0.get(a_idx).is_some_and(|a| {
                    a.ca[0].is_finite() && a.ca[1].is_finite() && a.ca[2].is_finite()
                }) && quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
                {
                    slot.clear_1d_idr_for_ordered_3d();
                }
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

        apply_covalent_ptm_chromophore_gap_flags(
            dom,
            inp.construct_residues,
            inp.explicit_parent_residues,
            inp.labeled_domains,
            &mut track,
        );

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

    let construct_len = track.entries.len();
    for entry in
        crate::chain_eval::holo_propagate::rebased_chain_ligand_entries(reader, &dom.template)
    {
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
        for &atom_idx16 in entry.contact_positions.as_ref() {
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
                track.entries[construct_q].cofactor_prefix =
                    pvault_core::epistasis::SiteLigandPrefix::from_cofactor_class(
                        entry.code.classify_cofactor(),
                    );
            }
        }
    }
}

struct NoSurfaceSpineEval {
    exp_pdb_authority: crate::structural_model::ExpPdbCoverageAuthority,
    any_heteromeric_assembly1: bool,
    holo_overlap: crate::structural_model::TemplateHoloOverlapOutcome,
    domain_completeness: DomainCompleteness,
    excised_active_sites: Vec<crate::chain_eval::excised_active_site::ExcisedActiveSiteEntry>,
}

fn evaluate_no_surface_spine_template<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    inp: &UnifiedDomain3dEvalInput<'_>,
) -> NoSurfaceSpineEval {
    let seq_len = inp.construct_slice.len();
    let spine = inp.spine;
    let Some(p3d) = spine.pre_resolved_3d.as_deref() else {
        return NoSurfaceSpineEval {
            exp_pdb_authority: crate::structural_model::ExpPdbCoverageAuthority::None,
            any_heteromeric_assembly1: false,
            holo_overlap: crate::structural_model::TemplateHoloOverlapOutcome::None,
            domain_completeness: inp.pdom.completeness,
            excised_active_sites: Vec::new(),
        };
    };
    let owned_proj;
    let proj_ref = if let Some(p) = spine.core.projection.as_ref() {
        p
    } else {
        owned_proj = AtomConstructProjection::build(p3d, inp.construct_slice.residues());
        &owned_proj
    };
    let mapped = proj_ref
        .construct_to_atom
        .iter()
        .filter(|slot| slot.is_some())
        .count();
    let heteromeric = is_p3d_chain_heteromeric_assembly1(p3d_reader, p3d);
    let modality = Domain3dModality::classify_with_reader(p3d, heteromeric, p3d_reader);
    let holo_overlap = if modality.is_experimental() {
        crate::chain_eval::holo_propagate::classify_template_holo_overlap(p3d, proj_ref, p3d_reader)
    } else {
        crate::structural_model::TemplateHoloOverlapOutcome::None
    };
    // INV-W9-SPAN-DISJOINT-8: evaluate DOMAK template completeness & excised active sites
    // even on short high-identity globular stubs (`12..=19 aa`, e.g., `19-aa CA2 stub` on
    // `6S9Z_A`) that are too short for full 3D surface evaluation (`surface_eligible == false`).
    let win_comp = crate::domak_3d::evaluate_construct_template_completeness(
        p3d,
        proj_ref,
        inp.construct_slice.residues(),
        true,
    );
    let domain_completeness = merge_domain_completeness(inp.pdom.completeness, win_comp);
    let excised_active_sites =
        crate::chain_eval::excised_active_site::detect_excised_metal_or_catalytic_sites(
            p3d_reader,
            p3d,
            proj_ref,
            inp.construct_slice.residues(),
            None,
        );
    NoSurfaceSpineEval {
        exp_pdb_authority: ChainStructuralModel::compute_single_template_exp_pdb_authority(
            modality,
            spine.sibling_apo_corroboration,
            mapped,
            seq_len,
        ),
        any_heteromeric_assembly1: modality.is_heteromeric_assembly1(),
        holo_overlap,
        domain_completeness,
        excised_active_sites,
    }
}

fn build_no_surface_3d_outcome<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    inp: &UnifiedDomain3dEvalInput<'_>,
) -> UnifiedDomain3dOutcome {
    let seq_len = inp.construct_slice.len();
    let spine = inp.spine;
    let mut disulfide_bonded_cys_1based = Vec::new();
    let mut redox_occupied_cys_1based = Vec::new();
    collect_spine_disulfide_and_redox_cys(
        spine,
        true,
        &[],
        &mut disulfide_bonded_cys_1based,
        &mut redox_occupied_cys_1based,
    );
    disulfide_bonded_cys_1based.sort_unstable();
    disulfide_bonded_cys_1based.dedup();
    redox_occupied_cys_1based.sort_unstable();
    redox_occupied_cys_1based.dedup();

    let NoSurfaceSpineEval {
        exp_pdb_authority,
        any_heteromeric_assembly1,
        holo_overlap,
        domain_completeness,
        excised_active_sites,
    } = evaluate_no_surface_spine_template(p3d_reader, inp);

    let mut site_track = pvault_core::epistasis::PerResidue3dSiteTrack::empty(seq_len);
    apply_1d_topology_and_disulfide_flags(
        &mut site_track,
        inp.topology_spans,
        &disulfide_bonded_cys_1based,
        &[],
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
            ambiguous_cryoem_disulfide_pairs: Vec::new(),
            excised_disulfide_partners: Vec::new(),
            excised_active_sites,
            evidence: Chain3dEvidence {
                cover_kind: TemplateCoverKind::None,
                exp_pdb_authority,
                sidechain_guard: SidechainGuardState::AllTrusted,
                any_heteromeric_assembly1,
                holo_overlap,
                nmr_afdb_idp_summary: None,
                ambiguous_cryoem_disulfide_cys_count: 0,
            },
            domain_completeness,
            #[cfg(test)]
            structural_regime: Structural3dRegime::resolve(false, 0, domain_completeness, None),
            site_track,
        },
    }
}

/// Cross-checks an unbound AFDB `pLDDT` track strictly when an admitted domain uses an
/// experimental NMR / bound-state template (`ExperimentalNmr` / `NmrOrBoundStateTemplate`,
/// e.g., α-synuclein `1XQ8_A` on SDS micelles), evaluating strictly over NMR-mapped mature
/// construct residues (excluding cleaved signal peptides such as `P01308` `1..24`) and
/// suppressing the micelle-induced IDP warning on verified disulfide-crosslinked folds
/// (`nmr_disulfide_pairs_total_count >= 2`, e.g., `P01308 2KQP_A` with 3 native disulfides;
/// `INV-W12-NMR-AFDB-IDP-CROSSCHECK-5`, `INV-W13-COORD-AND-NMR-HYGIENE-7`).
pub(crate) fn evaluate_nmr_afdb_idp_crosscheck(
    domains: &[ProjectedDomain3d],
    afdb_track: Option<&AfdbDisorderTrack>,
    construct_len: usize,
    nmr_disulfide_pairs_total_count: usize,
) -> Option<crate::structural_model::NmrBoundStateAfdbIdpSummary> {
    if nmr_disulfide_pairs_total_count >= 2
        || !domains
            .iter()
            .any(|d| matches!(d.modality, Domain3dModality::ExperimentalNmr { .. }))
    {
        return None;
    }
    let track = afdb_track?;
    let quality = track.p3d.quality_track();
    if !quality.is_predicted() || construct_len == 0 {
        return None;
    }
    let mut nmr_mapped = vec![false; construct_len];
    for d in domains {
        if !matches!(d.modality, Domain3dModality::ExperimentalNmr { .. }) {
            continue;
        }
        for (local0, slot) in d.projection.construct_to_atom.iter().enumerate() {
            if slot.is_some()
                && let Some(q0) = d.residue_map.local_to_construct0(local0)
                && q0 < construct_len
            {
                nmr_mapped[q0] = true;
            }
        }
    }
    let mut aligned = 0usize;
    let mut sum_plddt = 0u64;
    let mut disordered = 0usize;
    for (q0, &in_nmr_span) in nmr_mapped.iter().enumerate() {
        if !in_nmr_span {
            continue;
        }
        if let Some(a_idx) = track.projection.construct_to_atom_usize(q0)
            && let Some(plddt) = quality.decoded_predicted_plddt_at(a_idx)
        {
            aligned += 1;
            sum_plddt += u64::from(plddt);
            if plddt < 70 {
                disordered += 1;
            }
        }
    }
    if aligned < 20 {
        return None;
    }
    let mean_plddt =
        u8::try_from((sum_plddt + (aligned as u64) / 2) / (aligned as u64)).unwrap_or(100);
    let disordered_pct =
        u8::try_from((disordered.saturating_mul(100) + aligned / 2) / aligned).unwrap_or(100);
    let afdb_non_globular = track.p3d.disorder_contacts().fold_authority
        == pvault_3d::GlobularFoldAuthority::NonGlobularExtended;
    (mean_plddt < 70 || disordered_pct >= 50 || (afdb_non_globular && disordered_pct >= 25)).then(
        || crate::structural_model::NmrBoundStateAfdbIdpSummary {
            mean_plddt,
            disordered_pct,
            total_aligned_aa: u16::try_from(aligned).unwrap_or(u16::MAX),
        },
    )
}

fn build_chain_3d_evidence<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    cover_kind: TemplateCoverKind,
    domains: &[ProjectedDomain3d],
    afdb_track: Option<&AfdbDisorderTrack>,
    construct_len: usize,
    acc: &Domain3dEvalAccumulators,
) -> Chain3dEvidence {
    let exp_pdb_authority = ChainStructuralModel::compute_exp_pdb_authority(domains, construct_len);
    let any_heteromeric_assembly1 = domains
        .iter()
        .any(|d| d.modality.is_heteromeric_assembly1());
    let mut holo_overlap = crate::structural_model::TemplateHoloOverlapOutcome::None;
    for d in domains {
        if d.modality.is_experimental() {
            let dom_overlap = crate::chain_eval::holo_propagate::classify_template_holo_overlap(
                &d.template,
                &d.projection,
                p3d_reader,
            );
            holo_overlap = holo_overlap.merge(dom_overlap);
        }
    }
    let nmr_afdb_idp_summary = evaluate_nmr_afdb_idp_crosscheck(
        domains,
        afdb_track,
        construct_len,
        acc.nmr_disulfide_pairs_total_count,
    );
    let sidechain_guard = SidechainGuardState::from_domain_counts(
        acc.trusted_domain_count,
        acc.low_res_guarded_domain_count,
        acc.abstained_low_res_free_cys_count,
        acc.guarded_low_res_max_a_x100,
    );
    Chain3dEvidence {
        cover_kind,
        exp_pdb_authority,
        sidechain_guard,
        any_heteromeric_assembly1,
        holo_overlap,
        nmr_afdb_idp_summary,
        ambiguous_cryoem_disulfide_cys_count: 0,
    }
}

fn assemble_unified_structural_model<S: VaultStorage>(
    p3d_reader: Option<&pvault_storage::p3d::StructureVaultReader<S>>,
    inp: &UnifiedDomain3dEvalInput<'_>,
    cover_kind: TemplateCoverKind,
    domains: Vec<ProjectedDomain3d>,
    single_meta: Option<(&PrecomputedCluster3d, Option<u8>)>,
    mut acc: Domain3dEvalAccumulators,
    vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
) -> ChainStructuralModel {
    let site_track_mode = SiteTrackBuildMode::resolve(
        inp.suite.has_batch(),
        inp.explicit_parent_residues.is_some(),
    );
    let intrachain_disulfide_pairs: Vec<(ConstructPos1, ConstructPos1)> =
        if site_track_mode == SiteTrackBuildMode::Skip {
            Vec::new()
        } else {
            acc.surf_acc
                .disulfide_pairs
                .iter()
                .map(|p| (p.res_i_1based, p.res_j_1based))
                .collect()
        };
    let surface_audit =
        std::mem::take(&mut acc.surf_acc).finalize_untruncated_with_single_meta(single_meta);
    let construct_len = inp.construct_slice.len();
    let is_single_spine = cover_kind == TemplateCoverKind::SingleSpine;
    let primary_template = if is_single_spine {
        inp.spine.pre_resolved_3d.clone()
    } else {
        ChainStructuralModel::select_primary_domain_template(&domains)
    };
    let evidence = build_chain_3d_evidence(
        p3d_reader,
        cover_kind,
        &domains,
        inp.spine.core.afdb_disorder_track.as_ref(),
        construct_len,
        &acc,
    );
    #[cfg(test)]
    let effective_fold_authority = if acc.any_globular_compact_domain {
        Some(GlobularFoldAuthority::GlobularCompact)
    } else {
        inp.single_track_fold_authority.or_else(|| {
            domains
                .first()
                .map(|d| crate::structural_model::classify_3d_fold_authority(&d.template))
        })
    };
    #[cfg(test)]
    let structural_regime = Structural3dRegime::resolve(
        true,
        surface_audit.folded_surface_residues_count,
        acc.domain_completeness,
        effective_fold_authority,
    );
    let site_track = build_per_residue_3d_site_track(
        p3d_reader,
        &SiteTrackInputs {
            construct_residues: inp.construct_slice.residues(),
            explicit_parent_residues: inp.explicit_parent_residues,
            topology_spans: inp.topology_spans,
            labeled_domains: inp.labeled_domains,
            domains: &domains,
            verified_3d_cofactors: &acc.verified_3d_cofactors,
            disulfide_bonded_cys_1based: &acc.disulfide_bonded_cys_1based,
            intrachain_disulfide_pairs: &intrachain_disulfide_pairs,
            metal_coordinated_residues_1based: &surface_audit.metal_coordinated_residues,
            mode: site_track_mode,
        },
        vep_cache,
    );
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
        ambiguous_cryoem_disulfide_pairs: acc.ambiguous_cryoem_disulfide_pairs,
        excised_disulfide_partners: acc.excised_disulfide_partners,
        excised_active_sites: acc.excised_active_sites,
        evidence,
        domain_completeness: acc.domain_completeness,
        #[cfg(test)]
        structural_regime,
        site_track,
    }
}

fn build_unified_window_eval_shared<'a>(
    inp: &'a UnifiedDomain3dEvalInput<'a>,
    construct_residues: &'a [Residue],
    masks: &'a SurfaceTopologyMasks,
    is_composite_windows: bool,
) -> UnifiedWindowEvalShared<'a> {
    UnifiedWindowEvalShared {
        construct_residues,
        spine: inp.spine,
        full_excised_mask: &masks.excised,
        full_membrane_tm_mask: &masks.membrane_tm,
        labeled_domains: inp.labeled_domains,
        pdom_bounds: inp.pdom.bounds_presence,
        is_composite_windows,
        is_parent_anchored: inp.explicit_parent_residues.is_some(),
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// **Stage 3.3**: Unified `0..=N` factual 3D surface, holo-cofactor, and cysteine redox
    /// evaluator replacing both single-template and `composite_3d.rs` pathways
    /// (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-CLEAVAGE-CROP-SSOT-6`).
    pub(crate) fn evaluate_chain_domains_surface_and_rescue(
        self,
        admitted_chain: crate::structural_model::AdmittedChainDomains<'_>,
        inp: &UnifiedDomain3dEvalInput<'_>,
        vep_cache: &mut crate::chain_eval::pvvep::ChainVepCache,
    ) -> UnifiedDomain3dOutcome {
        let p3d_reader = self.structure_vault().map(Arc::as_ref);
        let crate::structural_model::AdmittedChainDomains {
            cover_kind,
            domains: admitted,
        } = admitted_chain;
        if !admitted.iter().any(|d| d.surface_eligible) {
            return build_no_surface_3d_outcome(p3d_reader, inp);
        }
        let construct_residues = inp.construct_slice.residues();
        let construct_len = construct_residues.len();
        let is_single_spine = admitted.len() == 1 && admitted[0].from_primary_spine;
        let eval_bounds = SurfaceEvalBounds::from_has_signal_peptide(inp.has_signal_peptide);
        let topo_masks = build_surface_topology_masks_for_bounds(
            inp.topology_spans,
            inp.signal_peptide_cleavage_pos,
            construct_len,
            eval_bounds,
        );
        let shared = build_unified_window_eval_shared(
            inp,
            construct_residues,
            &topo_masks,
            admitted.len() >= 2,
        );

        let mut acc = Domain3dEvalAccumulators::for_spine(
            inp.spine,
            is_single_spine,
            construct_len,
            inp.pdom.completeness,
        );

        let mut domains: Vec<ProjectedDomain3d> = Vec::with_capacity(admitted.len());
        let mut single_meta: Option<(Arc<PrecomputedCluster3d>, Option<u8>)> = None;
        for dom in admitted.into_iter().filter(|d| d.surface_eligible) {
            let step = evaluate_single_admitted_domain(p3d_reader, dom, &shared, &mut acc);
            if single_meta.is_none() {
                single_meta = step.single_meta;
            }
            domains.push(step.projected);
        }

        finalize_domain_accumulators(inp.spine, is_single_spine, &mut acc);
        let structural_model = assemble_unified_structural_model(
            p3d_reader,
            inp,
            cover_kind,
            domains,
            single_meta.as_ref().map(|(arc, cov)| (arc.as_ref(), *cov)),
            acc,
            vep_cache,
        );
        UnifiedDomain3dOutcome { structural_model }
    }
}

#[cfg(test)]
#[path = "surface_and_rescue_tests.rs"]
mod p1_3_mature_pdb_exemption_tests;
