//! Precomputed Per-Chain 3D Spines, Guarded Quaternary Interface Masks, and Homolog TM Refutation.

use super::frames::{
    CassetteStripKind, PreparedChain, ResolvedChainTemplateEntry, ResolvedTemplateCatalog,
    TemplateCatalogBuildInput, clone_dual_track, expand_bool_mask_at_offset,
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_packed,
    is_unmodeled_or_low_complexity_p3d_template, shift_usize_indices_at_offset,
};
use super::motifs::scan_sequence_motifs_with_projected_3di;
use super::{ChainAuditExecutionMode, PrecomputedChainSpine};
use crate::ExactMemberAnchor;
use crate::ExactMemberMatchFrame;
use crate::dto::{ConstructNoveltyStatus, SharedPdbAssemblyDto};
use crate::projection::AtomConstructProjection;
use crate::sibling_assembly::{
    MIN_QUATERNARY_CA_CONTACTS, QUATERNARY_CA_CONTACT_DIST_A, ResolvedAssemblyChain,
    SequenceEquivalencePartition, has_min_interchain_ca_contacts, transform_backbone_atoms,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, PrecomputedChainSpineCore,
    ResolvedDualTrackTemplates, SpineCoreBuildSpec, Tm3dRefutationOutcome,
    collect_non_signal_tm_spans,
};
use pvault_3d::PerResidue3dQuality;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, CleavageEvalOptions, ConstructCompartmentIntent, SignalPeptideOverride,
    SolubleCoreCropDto, SolubleCoreCropRequest, TmSpanOverride, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_ignoring_tm_with_sp,
    compute_soluble_core_crop_with_anchors_sp_and_intent, compute_soluble_core_crop_with_request,
    count_tm_helices_19_with_sp, evaluate_cleavage_and_mature_profile_with_options,
    resolve_signal_peptide_residues, signal_peptide_cleavage_pos,
};
use pvault_core::types::{
    ASM_OP_BIOMT_ASSEMBLY1, ClusterId, Construct, FrameMask, FrameMaskRef, ModelAtom, P3dChainId,
    PolypeptideSlice, RawAssemblyOp, RawChainAssemblyMeta, Residue, SeqHash64, SeqId,
    StructureSource, TOPOLOGY_TM_SENTINEL, unpack_topology_sp, unpack_topology_tm,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::{ChainClusterHitCsr, ChainStructuralHitCsr};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{
    AfdbDisorderRankKey, TemplateCoverageTier, TemplateIdentityTier, TemplateRankKey,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, CrossTableJoinKey, LocalP3dMmapStorage,
    P3dChainSelector, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Maximum experimental `.p3d` chains retained per chain inside [`ResolvedTemplateCatalog`]
/// (`primary_exp_cid` unconditionally reserved in slot 0, `INV-W4C-TEMPLATE-CATALOG-3`).
const MAX_CATALOG_EXP_CIDS_PER_CHAIN: usize = 16;

/// Cohesive inputs for Stage-5 solved-assembly template reconciliation & quaternary interface
/// masking (`INV-3`, `INV-W4C-CARGO-NORM-1`, `INV-W4C-TEMPLATE-CATALOG-3`, `INV-SEAM-5`,
/// `INV-PR1-TEMPLATE-AUTHORITY-1`).
pub(crate) struct AssemblyInterfaceMaskInput<'a> {
    pub(crate) prepared: &'a [PreparedChain],
    pub(crate) novelty_status: ConstructNoveltyStatus,
    pub(crate) shared_pdb_assemblies: &'a [SharedPdbAssemblyDto],
    pub(crate) resolved_assembly_chains: &'a BTreeMap<(String, String), ResolvedAssemblyChain>,
    pub(crate) partition: &'a SequenceEquivalencePartition,
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) template_catalog: Option<&'a ResolvedTemplateCatalog>,
}

/// Winning Stage-5 `AlreadySolved` experimental `.p3d` chain candidate for Phase C template
/// reconciliation (`INV-PR1-TEMPLATE-AUTHORITY-1`).
#[derive(Copy, Clone, Debug)]
struct SolvedTemplatePromotionTarget<'a> {
    source_cid: P3dChainId,
    pdb_id: &'a str,
}

/// Evaluated Stage-5 `AlreadySolved` experimental candidate selected across a `cargo_partition`
/// equivalence class (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-5`).
struct BestSolvedPromotionCandidate<'a> {
    target: SolvedTemplatePromotionTarget<'a>,
    arc: std::sync::Arc<PrecomputedCluster3d>,
    eff_cov: u8,
    pct_id_1d: u8,
}

/// Modeled-atom coverage tolerance (percentage points) allowing a Stage-5 `AlreadySolved`
/// co-complex or exact monomer chain with minor flexible-loop density gaps to supersede a
/// different experimental PDB crystal (`INV-PR1-TEMPLATE-AUTHORITY-1`).
const SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT: u8 = 10;

/// Cargo-frame and eval-frame curated signal-peptide / TM overrides resolved for one chain
/// (`INV-W4C-CARGO-NORM-1`, `INV-D1-EXACT-ANCHOR-4`).
#[derive(Copy, Clone, Debug)]
struct ChainCuratedSpResolution {
    cargo_sp_override: SignalPeptideOverride,
    eval_sp_override: SignalPeptideOverride,
    eval_curated_stored_tm: Option<u8>,
}

/// Cohesive eval-frame holo cofactor validation bundle produced by
/// `resolve_spine_holo_in_eval_frame` (`INV-COF-SSOT-1`).
struct SpineHoloEvalResult {
    cofactor_pocket_mask: FrameMask<Construct>,
    verified_3d_cofactors: Vec<pvault_core::types::CofactorCode>,
    verified_3d_cofactor_spans: Vec<super::holo_propagate::VerifiedHoloCofactor>,
    propagated_metal_cys_construct_indices: Vec<usize>,
    vetted_cofactor_contacts: super::holo_propagate::VettedCofactorContactsBuf,
    vetted_primary_atom_contacts: super::holo_propagate::VettedPrimaryAtomContactsBuf,
    direct_primary_verified_cofactors: Vec<pvault_core::types::CofactorCode>,
}

impl SpineHoloEvalResult {
    fn empty(eval_len: usize) -> Self {
        Self {
            cofactor_pocket_mask: FrameMask::falses(eval_len),
            verified_3d_cofactors: Vec::new(),
            verified_3d_cofactor_spans: Vec::new(),
            propagated_metal_cys_construct_indices: Vec::new(),
            vetted_cofactor_contacts: super::holo_propagate::VettedCofactorContactsBuf::empty(),
            vetted_primary_atom_contacts:
                super::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
            direct_primary_verified_cofactors: Vec::new(),
        }
    }
}

/// Cohesive parameter bundle for [`AuditSvc::build_fresh_catalog_entry`].
struct FreshCatalogEntrySpec<'a> {
    cargo_chain: &'a ParsedFastaChain,
    header_override: Option<&'a str>,
    sp_res: ChainCuratedSpResolution,
    target_cid: Option<ClusterId>,
    exact_anchor: Option<ExactMemberAnchor>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
    is_monomer: bool,
    multimer_has_shared_exact: bool,
}

/// Deterministic quality rank key for experimental `.p3d` chains inside [`ResolvedTemplateCatalog`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CatalogExpChainRank {
    inv_in_assembly1: core::cmp::Reverse<bool>,
    inv_span_len: core::cmp::Reverse<u16>,
    resolution_nulls_last: u16,
    chain_id: u32,
}

/// Borrowed coordinates, construct projection, and mutable interface + inter-chain disulfide masks
/// for one chain in a 3D contact pair (`INV-2`, `INV-3`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
///
/// Designed for reuse by both ASU chain pairs and virtual `SE(3)` biological-assembly mates.
pub(crate) struct InterfaceChainProjection<'a> {
    pub(crate) atoms: &'a [BackboneResidueAtoms],
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) projection: &'a AtomConstructProjection,
    pub(crate) mask: &'a mut FrameMask<Construct>,
    pub(crate) disulfide_mask: &'a mut FrameMask<Construct>,
}

fn prepare_interchain_disulfide_buffers<'a>(
    atoms: &[BackboneResidueAtoms],
    p3d_ctx: &'a PrecomputedCluster3d,
    construct_residues: &'a [Residue],
    proj: &AtomConstructProjection,
) -> (Cow<'a, [Residue]>, Option<Vec<bool>>) {
    let active = p3d_ctx.active_3d_residues();
    let atom_len = atoms.len();
    let overlaid = if proj.is_identity && construct_residues.len() >= atom_len {
        Cow::Borrowed(&construct_residues[..atom_len])
    } else {
        let mut buf = active[..atom_len.min(active.len())].to_vec();
        for (a_idx, &opt_q) in proj.atom_to_construct.iter().enumerate() {
            if let Some(q0) = opt_q
                && let (Some(dst), Some(&src)) =
                    (buf.get_mut(a_idx), construct_residues.get(q0.as_usize()))
            {
                *dst = src;
            }
        }
        Cow::Owned(buf)
    };
    let exclude_mask = (!proj.is_identity || construct_residues.len() < atom_len).then(|| {
        (0..atom_len)
            .map(|a| proj.atom_to_construct_usize(a).is_none())
            .collect()
    });
    (overlaid, exclude_mask)
}

fn project_interchain_3d_disulfide_pair(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) {
    let (res_a, excl_a) = prepare_interchain_disulfide_buffers(
        chain_a.atoms,
        chain_a.p3d_ctx,
        chain_a.construct_residues,
        chain_a.projection,
    );
    let (res_b, excl_b) = prepare_interchain_disulfide_buffers(
        chain_b.atoms,
        chain_b.p3d_ctx,
        chain_b.construct_residues,
        chain_b.projection,
    );
    let in_a = pvault_3d::InterchainDisulfideChainInput {
        atoms: chain_a.atoms,
        residues: res_a.as_ref(),
        chi_frame: Some(&chain_a.p3d_ctx.resolved_3d.ensemble.state0),
        native_residues: (!chain_a.projection.is_identity)
            .then_some(chain_a.p3d_ctx.active_3d_residues()),
        exclude_mask: excl_a.as_deref(),
    };
    let in_b = pvault_3d::InterchainDisulfideChainInput {
        atoms: chain_b.atoms,
        residues: res_b.as_ref(),
        chi_frame: Some(&chain_b.p3d_ctx.resolved_3d.ensemble.state0),
        native_residues: (!chain_b.projection.is_identity)
            .then_some(chain_b.p3d_ctx.active_3d_residues()),
        exclude_mask: excl_b.as_deref(),
    };
    if chain_a.projection.is_identity && chain_b.projection.is_identity {
        let _ = pvault_3d::mark_interchain_3d_disulfide_pair(
            &in_a,
            &in_b,
            chain_a.disulfide_mask.as_bool_mut_slice(),
            chain_b.disulfide_mask.as_bool_mut_slice(),
        );
    } else {
        let mut atom_ss_a = vec![false; chain_a.atoms.len()];
        let mut atom_ss_b = vec![false; chain_b.atoms.len()];
        if pvault_3d::mark_interchain_3d_disulfide_pair(
            &in_a,
            &in_b,
            &mut atom_ss_a,
            &mut atom_ss_b,
        ) > 0
        {
            chain_a.projection.project_atom_mask_to_construct(
                FrameMaskRef::<ModelAtom>::new(&atom_ss_a),
                chain_a.disulfide_mask,
            );
            chain_b.projection.project_atom_mask_to_construct(
                FrameMaskRef::<ModelAtom>::new(&atom_ss_b),
                chain_b.disulfide_mask,
            );
        }
    }
}

/// Projects inter-chain 3D contacts (`pvault_3d::mark_interchain_3d_interface_pair`) and covalent
/// inter-chain disulfide bridges (`pvault_3d::mark_interchain_3d_disulfide_pair`) onto both
/// construct masks strictly when the pair passes the `>= 10` inter-chain $C_\alpha \le 8.0\text{ \AA}$
/// crystal-packing guard (`INV-2`, `INV-3`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
pub(crate) fn project_interchain_3d_contact_pair(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) -> bool {
    if !has_min_interchain_ca_contacts(
        chain_a.atoms,
        chain_b.atoms,
        QUATERNARY_CA_CONTACT_DIST_A,
        MIN_QUATERNARY_CA_CONTACTS,
    ) {
        return false;
    }
    if chain_a.projection.is_identity && chain_b.projection.is_identity {
        pvault_3d::mark_interchain_3d_interface_pair(
            chain_a.atoms,
            chain_a.mask.as_bool_mut_slice(),
            chain_b.atoms,
            chain_b.mask.as_bool_mut_slice(),
        );
    } else {
        let mut atom_mask_a = vec![false; chain_a.atoms.len()];
        let mut atom_mask_b = vec![false; chain_b.atoms.len()];
        pvault_3d::mark_interchain_3d_interface_pair(
            chain_a.atoms,
            &mut atom_mask_a,
            chain_b.atoms,
            &mut atom_mask_b,
        );
        chain_a.projection.project_atom_mask_to_construct(
            FrameMaskRef::<ModelAtom>::new(&atom_mask_a),
            chain_a.mask,
        );
        chain_b.projection.project_atom_mask_to_construct(
            FrameMaskRef::<ModelAtom>::new(&atom_mask_b),
            chain_b.mask,
        );
    }
    project_interchain_3d_disulfide_pair(chain_a, chain_b);
    true
}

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
) -> Option<super::SolubleCropAbstentionReason> {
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
                    return Some(super::SolubleCropAbstentionReason::NoFoldedCytosolicCore);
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
        Some(super::SolubleCropAbstentionReason::NoFoldedCytosolicCore)
    } else {
        None
    }
}

type AssemblyChainArg<'a> = (
    usize,
    &'a PrecomputedCluster3d,
    &'a AtomConstructProjection,
    &'a [BackboneResidueAtoms],
);

fn project_ordered_assembly_pair(
    prepared: &[PreparedChain],
    spines: &mut [PrecomputedChainSpine],
    a: AssemblyChainArg<'_>,
    b: AssemblyChainArg<'_>,
    disulfide_only: bool,
) -> bool {
    let ((lo, p3d_lo, proj_lo, atoms_lo), (hi, p3d_hi, proj_hi, atoms_hi)) =
        if a.0 < b.0 { (a, b) } else { (b, a) };
    let (left, right) = spines.split_at_mut(hi);
    let mut ca = InterfaceChainProjection {
        atoms: atoms_lo,
        p3d_ctx: p3d_lo,
        construct_residues: &prepared[lo].eval_chain.residues,
        projection: proj_lo,
        mask: &mut left[lo].quaternary_interface_mask,
        disulfide_mask: &mut left[lo].interchain_disulfide_mask,
    };
    let mut cb = InterfaceChainProjection {
        atoms: atoms_hi,
        p3d_ctx: p3d_hi,
        construct_residues: &prepared[hi].eval_chain.residues,
        projection: proj_hi,
        mask: &mut right[0].quaternary_interface_mask,
        disulfide_mask: &mut right[0].interchain_disulfide_mask,
    };
    if disulfide_only {
        project_interchain_3d_disulfide_pair(&mut ca, &mut cb);
        false
    } else {
        project_interchain_3d_contact_pair(&mut ca, &mut cb)
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Separately resolves the strictly cargo-invariant `cargo_sp_override` (used by Phase A 3D
    /// template ranking on `cargo_chain`, independent of `cassette_strip_kind`) and the per-chain
    /// eval-frame `(eval_sp_override, eval_curated_stored_tm)` honoring `cassette_strip_kind` and
    /// `INV-D1-EXACT-ANCHOR-4` (`INV-W4C-CARGO-NORM-1`).
    fn resolve_cargo_and_eval_curated_sp_context(
        self,
        eval_residues: &[Residue],
        cargo_residues: &[Residue],
        top_hit: Option<&TransitiveClusterHit>,
        exact_member_anchor: Option<ExactMemberAnchor>,
        cassette_strip_kind: CassetteStripKind,
    ) -> ChainCuratedSpResolution {
        if !self.reader().has_curated_signal_peptide() {
            if let Some(hint) = self.lookup_reviewed_reference_hint(eval_residues, cargo_residues) {
                return ChainCuratedSpResolution {
                    cargo_sp_override: hint.cargo_sp_override,
                    eval_sp_override: hint.eval_sp_override,
                    eval_curated_stored_tm: hint.curated_stored_tm,
                };
            }
            return ChainCuratedSpResolution {
                cargo_sp_override: SignalPeptideOverride::Predicted,
                eval_sp_override: SignalPeptideOverride::Predicted,
                eval_curated_stored_tm: None,
            };
        }
        let anchor = exact_member_anchor.or_else(|| {
            top_hit
                .filter(|h| {
                    h.pct_id_aligned == 100
                        && h.cov_query == 100
                        && usize::from(h.centroid_len) == cargo_residues.len()
                })
                .map(|h| h.centroid_seq_id)
                .filter(|&sid| {
                    self.reader()
                        .decode_sequence(sid)
                        .is_ok_and(|seq| seq == cargo_residues)
                })
                .map(|seq_id| ExactMemberAnchor {
                    seq_id,
                    match_frame: cassette_strip_kind
                        .compose_exact_match_frame(ExactMemberMatchFrame::FullLengthVerbatim),
                })
        });
        let Some(anchor) = anchor else {
            return ChainCuratedSpResolution {
                cargo_sp_override: SignalPeptideOverride::Predicted,
                eval_sp_override: SignalPeptideOverride::Predicted,
                eval_curated_stored_tm: None,
            };
        };
        let view = self.reader().index_view();
        let Some(soa) = view.soa_biophys() else {
            return ChainCuratedSpResolution {
                cargo_sp_override: SignalPeptideOverride::Predicted,
                eval_sp_override: SignalPeptideOverride::Predicted,
                eval_curated_stored_tm: None,
            };
        };
        let raw = soa.raw_seq_biophys(anchor.seq_id.get() as usize);
        let sp_flag = unpack_topology_sp(raw.topology_q);
        let stored_tm = unpack_topology_tm(raw.topology_q);
        // Cargo-frame SP override is strictly cargo-invariant because `cargo_chain` begins at
        // native cargo residue 1 regardless of any stripped N-terminal cassette.
        let cargo_sp_override = SignalPeptideOverride::curated_flag(sp_flag);
        let (eval_sp_override, eval_curated_stored_tm) = match anchor.match_frame {
            ExactMemberMatchFrame::FullLengthVerbatim
            | ExactMemberMatchFrame::CTermCassetteStripped => (
                SignalPeptideOverride::curated_flag(sp_flag),
                (stored_tm < TOPOLOGY_TM_SENTINEL).then_some(stored_tm),
            ),
            // INV-D1-EXACT-ANCHOR-4 / INV-S2A-2: when an N-terminal synthetic cassette shifts
            // coordinates, always evaluate eval-frame residue 1 via SignalP-HMM (`Predicted`) so
            // exogenous secretory leaders (e.g., IgK-His6-TEV-CAH2) are never curated-suppressed.
            ExactMemberMatchFrame::NTermCassetteShifted => (SignalPeptideOverride::Predicted, None),
        };
        ChainCuratedSpResolution {
            cargo_sp_override,
            eval_sp_override,
            eval_curated_stored_tm,
        }
    }
}

const MAX_EXP_PROMOTION_CANDIDATES: usize = 8;
const MAX_AFDB_DISORDER_CANDIDATE_LOADS: usize = 2;

/// Closed 3-state FASTA header 3D template pinning classification (`INV-3D-TEMPLATE-TIER-RANK-1`,
/// `INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-PR1-COHERENCE-FIREWALL-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HeaderTemplatePin {
    /// `UniProt` accession/entry or arbitrary construct label; participates in unified tiered ranking.
    Unpinned = 0,
    /// Explicit `AlphaFold` selector (e.g., `AF-P01308-F1`).
    ExplicitAfdb = 1,
    /// Explicit `.p3d` chain ID (`chain_42`) or 4-character PDB chain (`2KQP_A`, `1BTL_A`).
    ExplicitChainOrPdb = 2,
}

const _: () = assert!(core::mem::size_of::<Option<HeaderTemplatePin>>() == 1);

fn is_explicit_pdb_chain_token(tok: &str) -> bool {
    let trimmed = tok
        .trim()
        .strip_prefix("pdb|")
        .or_else(|| tok.trim().strip_prefix("PDB|"))
        .unwrap_or_else(|| tok.trim());
    let base = trimmed.split('/').next().unwrap_or(trimmed);
    let Some((stem, chain)) = base.split_once('_') else {
        return false;
    };
    let sb = stem.as_bytes();
    sb.len() == 4
        && sb[0].is_ascii_digit()
        && sb[0] != b'0'
        && sb.iter().all(u8::is_ascii_alphanumeric)
        && !chain.is_empty()
        && chain.len() <= 4
        && chain.as_bytes().iter().all(u8::is_ascii_alphanumeric)
}

impl HeaderTemplatePin {
    pub(crate) fn classify(header: &str) -> (Self, Option<&str>) {
        let Some(tok) = header.split_whitespace().next() else {
            return (Self::Unpinned, None);
        };
        if AfdbModelSelector::parse(tok).is_some() {
            return (Self::ExplicitAfdb, Some(tok));
        }
        let is_explicit_chain_id = tok
            .get(..6)
            .is_some_and(|p| p.eq_ignore_ascii_case("chain_"))
            && matches!(
                P3dChainSelector::parse(tok),
                Some(P3dChainSelector::ByChainId(_))
            );
        if is_explicit_chain_id || is_explicit_pdb_chain_token(tok) {
            return (Self::ExplicitChainOrPdb, Some(tok));
        }
        (Self::Unpinned, Some(tok))
    }
}

/// Resolves the 0-based post-signal-peptide start index (`0` when absent or curated negative)
/// honoring N-terminal cassette tags such as `13-aa MGSSHHHHHHSSG` ahead of a buried signal
/// peptide (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-AUDIT-PARITY-3`).
fn resolve_cassette_aware_sp_cleavage_pos(
    construct_slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> usize {
    if matches!(
        sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            ..
        }
    ) || !construct_slice.termini().has_intact_n_term()
    {
        return 0;
    }
    let resolved_sp = resolve_signal_peptide_residues(construct_slice, sp_override);
    if resolved_sp.has_signal_peptide && resolved_sp.cleavage_end > 0 {
        return usize::from(resolved_sp.cleavage_end);
    }
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        construct_slice,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions {
            sp_override,
            ..CleavageEvalOptions::default()
        },
    );
    let residues = construct_slice.residues();
    let Some(core_span) = cleavage.target_core_span else {
        return 0;
    };
    let core_s0 = usize::from(core_span.start_1based().saturating_sub(1));
    if core_s0 == 0 || core_s0 >= residues.len() {
        return 0;
    }
    let Some(sp_rel) =
        signal_peptide_cleavage_pos(PolypeptideSlice::full_length(&residues[core_s0..]))
    else {
        return 0;
    };
    core_s0
        .saturating_add(usize::from(sp_rel))
        .min(residues.len())
}

/// Computes dimensionally homogeneous post-SP effective coverage for a Stage-5 structural hit.
fn structural_hit_effective_cov_pct(
    hit: &P3dStructuralSearchHitDto,
    construct_len: usize,
    sp_cleavage_pos: usize,
    is_experimental: bool,
) -> u8 {
    let raw_cov = hit.cov_query.min(100);
    let mature_len = construct_len.saturating_sub(sp_cleavage_pos);
    if !is_experimental || sp_cleavage_pos == 0 || mature_len == 0 || raw_cov < 50 {
        return raw_cov;
    }
    let q_s = usize::from(hit.query_span.start_1based());
    let q_e = usize::from(hit.query_span.end_1based());
    let mat_s = sp_cleavage_pos.saturating_add(1);
    let mat_e = construct_len;
    let overlap = if q_e >= mat_s && mat_e >= q_s {
        q_e.min(mat_e) - q_s.max(mat_s) + 1
    } else {
        0
    };
    let mature_aligned = overlap.min(hit.aln_len as usize);
    let mature_cov =
        u8::try_from(((mature_aligned.saturating_mul(100)) / mature_len).min(100)).unwrap_or(100);
    raw_cov.max(mature_cov)
}

fn optimistic_exp_cov_pct(span_len: u16, construct_len: usize, sp_cleavage_pos: usize) -> u8 {
    if construct_len == 0 {
        return 0;
    }
    let s = usize::from(span_len);
    let raw = u8::try_from(((s.min(construct_len).saturating_mul(100)) / construct_len).min(100))
        .unwrap_or(100);
    let mature_len = construct_len.saturating_sub(sp_cleavage_pos);
    if sp_cleavage_pos > 0 && mature_len > 0 && raw >= 50 {
        let mature = u8::try_from(((s.min(mature_len).saturating_mul(100)) / mature_len).min(100))
            .unwrap_or(100);
        raw.max(mature)
    } else {
        raw
    }
}

#[inline]
fn exact_target_cov_pct(aligned_pairs: usize, template_atom_len: usize) -> u8 {
    if template_atom_len == 0 {
        return 0;
    }
    u8::try_from((aligned_pairs.saturating_mul(100) / template_atom_len).min(100)).unwrap_or(100)
}

fn evaluate_precomputed_rank_key(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
) -> TemplateRankKey {
    let proj = AtomConstructProjection::<Construct>::build(p3d_ctx, construct_residues);
    let cov = proj.projected_identity_and_coverage(
        p3d_ctx.active_3d_residues(),
        construct_residues,
        sp_cleavage_pos,
    );
    let is_exp = p3d_ctx
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = exact_target_cov_pct(cov.aligned_pairs, p3d_ctx.atoms0.len());
    TemplateRankKey::from_precomputed_3d(
        p3d_ctx,
        cov.pct_id_1d,
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    )
}

fn filter_non_poly_unknown_holo_hits<'a>(
    p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
) -> Cow<'a, [P3dStructuralSearchHitDto]> {
    let Some(p3d) = p3d.filter(|p| p.has_packed_residues()) else {
        return Cow::Borrowed(structural_hits);
    };
    let mut any_rejected = false;
    for hit in structural_hits {
        if hit.pct_id_1d >= super::holo_propagate::HOLO_PROPAGATION_MIN_PCT_ID
            && let Some(cid) = P3dChainId::new(hit.chain_id)
            && is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid)
        {
            any_rejected = true;
            break;
        }
    }
    if !any_rejected {
        return Cow::Borrowed(structural_hits);
    }
    let filtered = structural_hits
        .iter()
        .filter(|hit| {
            hit.pct_id_1d < super::holo_propagate::HOLO_PROPAGATION_MIN_PCT_ID
                || P3dChainId::new(hit.chain_id)
                    .is_none_or(|cid| !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid))
        })
        .cloned()
        .collect();
    Cow::Owned(filtered)
}

/// Single-pass construct-to-template Gotoh projection that enforces the construct homology floor
/// (`>= 50%` coverage, `>= 40%` 1D identity) and computes the exact [`TemplateRankKey`] without
/// executing a duplicate alignment (`INV-3D-TEMPLATE-TIER-RANK-1`).
fn evaluate_verified_precomputed_rank_key(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
) -> Option<TemplateRankKey> {
    if is_unmodeled_or_low_complexity_p3d_template(p3d_ctx) {
        return None;
    }
    let proj = AtomConstructProjection::<Construct>::build(p3d_ctx, construct_residues);
    let cov = proj.projected_identity_and_coverage(
        p3d_ctx.active_3d_residues(),
        construct_residues,
        sp_cleavage_pos,
    );
    if !cov.meets_construct_homology(construct_residues.len()) {
        return None;
    }
    let is_exp = p3d_ctx
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = exact_target_cov_pct(cov.aligned_pairs, p3d_ctx.atoms0.len());
    Some(TemplateRankKey::from_precomputed_3d(
        p3d_ctx,
        cov.pct_id_1d,
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    ))
}

fn validate_afdb_disorder_candidate_arc(
    loaded: std::sync::Arc<PrecomputedCluster3d>,
    construct_residues: &[Residue],
) -> Option<AfdbDisorderTrack> {
    if is_unmodeled_or_low_complexity_p3d_template(&loaded) {
        return None;
    }
    if loaded
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental)
    {
        return None;
    }
    if !matches!(
        loaded.quality_track(),
        PerResidue3dQuality::PredictedPlddt(_)
    ) {
        return None;
    }
    let proj = AtomConstructProjection::build(&loaded, construct_residues);
    let cov =
        proj.projected_identity_and_coverage(loaded.active_3d_residues(), construct_residues, 0);
    if !cov.meets_afdb_disorder_gate(construct_residues.len()) {
        return None;
    }
    Some(AfdbDisorderTrack {
        p3d: loaded,
        projection: proj,
    })
}

fn validate_afdb_disorder_candidate(
    loaded: PrecomputedCluster3d,
    construct_residues: &[Residue],
) -> Option<AfdbDisorderTrack> {
    validate_afdb_disorder_candidate_arc(std::sync::Arc::new(loaded), construct_residues)
}

fn precomputed_template_matches_pdb_id(p3d_ctx: &PrecomputedCluster3d, pdb_id: &str) -> bool {
    let Some(acc) = p3d_ctx.resolved_3d.primary_accession.as_deref() else {
        return false;
    };
    let stem = pvault_query::service::colabfold::normalize_colabfold_template_id(
        acc,
        precomputed_chain_id(p3d_ctx).get(),
    );
    stem.len() == 4 && stem.eq_ignore_ascii_case(pdb_id)
}

fn extract_solved_promotion_targets<'a>(
    asm_input: &'a AssemblyInterfaceMaskInput<'a>,
) -> Vec<Option<SolvedTemplatePromotionTarget<'a>>> {
    let n = asm_input.prepared.len();
    let mut targets = vec![None; n];
    if asm_input.novelty_status != ConstructNoveltyStatus::AlreadySolved {
        return targets;
    }
    let Some(top_asm) = asm_input.shared_pdb_assemblies.first() else {
        return targets;
    };
    for mapping in &top_asm.subunit_mappings {
        let Some(q_idx) = mapping
            .query_chain_id
            .checked_sub(1)
            .and_then(|v| usize::try_from(v).ok())
        else {
            continue;
        };
        if q_idx >= n {
            continue;
        }
        if let Some(&resolved) = asm_input
            .resolved_assembly_chains
            .get(&(top_asm.pdb_id.clone(), mapping.pdb_chain.clone()))
        {
            targets[q_idx] = Some(SolvedTemplatePromotionTarget {
                source_cid: resolved.source_cid,
                pdb_id: top_asm.pdb_id.as_str(),
            });
        }
    }
    targets
}

/// Pools all unique Stage-5 `AlreadySolved` promotion candidates mapped to any member of a
/// `cargo_partition` equivalence class in deterministic ascending `P3dChainId` order so homomer
/// ASU density asymmetries and differently-tagged same-cargo copies remain strictly
/// permutation-invariant (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-5`).
fn pool_class_solved_targets<'a>(
    member_indices: &[usize],
    per_chain_targets: &[Option<SolvedTemplatePromotionTarget<'a>>],
) -> Vec<SolvedTemplatePromotionTarget<'a>> {
    let mut pooled: Vec<SolvedTemplatePromotionTarget<'a>> = member_indices
        .iter()
        .filter_map(|&idx| per_chain_targets.get(idx).copied().flatten())
        .collect();
    pooled.sort_unstable_by_key(|t| t.source_cid);
    pooled.dedup_by_key(|t| t.source_cid);
    pooled
}

fn seed_phase_c_p3d_cache(
    template_catalog: Option<&ResolvedTemplateCatalog>,
) -> BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>> {
    let mut cache = BTreeMap::new();
    let Some(cat) = template_catalog else {
        return cache;
    };
    for entry in cat.entries.iter().flatten() {
        if let Some(arc) = entry.dual_track.primary_3d.as_ref() {
            cache
                .entry(precomputed_chain_id(arc))
                .or_insert_with(|| std::sync::Arc::clone(arc));
        }
    }
    cache
}

fn precomputed_chain_id(p3d_ctx: &PrecomputedCluster3d) -> P3dChainId {
    let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } =
        p3d_ctx.resolved_3d.source;
    chain_id
}

fn push_unique_expanded_probes<'a>(raw: &'a str, out: &mut Vec<&'a str>) {
    let mut push = |tok: &'a str| {
        let t = tok.trim();
        if !t.is_empty() && !out.iter().any(|ex| ex.eq_ignore_ascii_case(t)) {
            out.push(t);
        }
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    for probe in AccessionDomainQuery::parse(trimmed).join_probes() {
        push(probe);
    }
    if let Some(af) = AfdbModelSelector::parse(trimmed) {
        push(af.ac);
    }
}

fn push_accession_probes_for_template<'a>(
    p3d_ctx: &'a PrecomputedCluster3d,
    out: &mut Vec<&'a str>,
) {
    if let Some(sec) = p3d_ctx.resolved_3d.secondary_accession.as_deref() {
        push_unique_expanded_probes(sec, out);
    }
    if let Some(prim) = p3d_ctx.resolved_3d.primary_accession.as_deref() {
        push_unique_expanded_probes(prim, out);
    }
}

fn for_each_accession_join_chain(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    raw_probe: &str,
    mut f: impl FnMut(P3dChainId),
) {
    let mut probes = Vec::new();
    push_unique_expanded_probes(raw_probe, &mut probes);
    for probe in probes {
        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
            f(cid);
        }
    }
}

struct FreshChainSpineBuildSpec<'a> {
    eval_chain: &'a ParsedFastaChain,
    cargo_chain: &'a ParsedFastaChain,
    header_agnostic: bool,
    cargo_offset_in_eval: u16,
    cassette_strip_kind: CassetteStripKind,
    execution_mode: ChainAuditExecutionMode,
    forced_cid: Option<ClusterId>,
    target_cid: Option<ClusterId>,
    top_cluster_hit: Option<&'a TransitiveClusterHit>,
    exact_member_anchor: Option<ExactMemberAnchor>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
    catalog_entry: Option<&'a ResolvedChainTemplateEntry>,
    solved_targets: &'a [SolvedTemplatePromotionTarget<'a>],
}

/// Cohesive cargo- and eval-frame template + signal-peptide resolution bundle returned by
/// `AuditSvc::resolve_spine_templates_and_sp`.
struct ResolvedSpineTemplatesAndSp {
    cargo_sp_override: SignalPeptideOverride,
    eval_sp_override: SignalPeptideOverride,
    eval_curated_stored_tm: Option<u8>,
    primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    afdb_disorder_track: Option<AfdbDisorderTrack>,
}

impl Default for ResolvedSpineTemplatesAndSp {
    fn default() -> Self {
        Self {
            cargo_sp_override: SignalPeptideOverride::Predicted,
            eval_sp_override: SignalPeptideOverride::Predicted,
            eval_curated_stored_tm: None,
            primary_3d: None,
            afdb_disorder_track: None,
        }
    }
}

/// Unpinned experimental template promotion candidates partitioned into certified
/// (`.p3djoin` / Stage-5 homology-verified) vs. unverified `ByAccession` fallback lists.
/// Candidate pair separating best-first heuristic ordering (`sort_key`) from a strict mathematical
/// lower-bound key (`lb_key <= exact_key`) for branch-and-bound pruning (`P0-3a`).
#[derive(Copy, Clone)]
struct RankedExpCandidate {
    cid: P3dChainId,
    sort_key: TemplateRankKey,
    lb_key: TemplateRankKey,
}

struct PartitionedExpCandidates {
    certified: Vec<RankedExpCandidate>,
    unverified: Vec<RankedExpCandidate>,
}

/// Builds a provable branch-and-bound lower-bound key (`lb_key <= exact_key`) for `cid` in
/// `p3d_view` using `(pct_id_1d = 100, eff_cov = optimistic_exp_cov_pct(span_len, ...),
/// cov_target_pct = optimistic_target_cov_pct(span_len, construct_len))` (`P0-3a`).
#[inline]
fn build_p3d_chain_lower_bound_key(
    cid: P3dChainId,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    construct_len: usize,
    sp_cleavage_pos: usize,
) -> TemplateRankKey {
    let span_len = p3d_view.chain_entry(cid).map_or(0, |e| e.span_len);
    let lb_eff_cov = optimistic_exp_cov_pct(span_len, construct_len, sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(span_len),
        u32::try_from(construct_len).unwrap_or(u32::MAX),
    );
    TemplateRankKey::from_p3d_chain_in_view(cid, p3d_view, 100, lb_eff_cov, lb_cov_target)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_stage5_structural_3d_fallback(
        self,
        chain_residues: &[Residue],
        structural_hits: &[P3dStructuralSearchHitDto],
        sp_cleavage_pos: usize,
    ) -> Option<(PrecomputedCluster3d, TemplateRankKey)> {
        let p3d_view = self.structure_vault().map(|p| p.index_view());
        let construct_len = chain_residues.len();
        let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
        let mut eligible: Vec<(&P3dStructuralSearchHitDto, TemplateRankKey, TemplateRankKey)> =
            structural_hits
                .iter()
                .filter(|h| h.pct_id_1d >= 40 && h.cov_query >= 50)
                .map(|h| {
                    let view_cid = p3d_view.as_ref().and_then(|v| {
                        P3dChainId::new(h.chain_id).filter(|&c| v.chain_entry(c).is_some())
                    });
                    let is_exp = p3d_view
                        .as_ref()
                        .and_then(|v| view_cid.and_then(|c| v.soa_3d().source(c.get() as usize)))
                        .map_or_else(
                            || StructureSource::is_experimental_label(&h.source),
                            StructureSource::is_experimental,
                        );
                    let eff_cov = structural_hit_effective_cov_pct(
                        h,
                        construct_len,
                        sp_cleavage_pos,
                        is_exp,
                    );
                    let sort_key = TemplateRankKey::from_structural_hit(
                        h,
                        p3d_view.as_ref(),
                        eff_cov,
                        h.cov_target,
                    );
                    let mut lb_key = if let (Some(v), Some(cid)) = (p3d_view.as_ref(), view_cid) {
                        build_p3d_chain_lower_bound_key(cid, v, construct_len, sp_cleavage_pos)
                    } else {
                        let target_span_len = u32::from(h.target_span.len_u16());
                        let opt_t = pvault_query::service::structure3d::optimistic_target_cov_pct(
                            target_span_len,
                            construct_len_u32,
                        );
                        let mut k =
                            TemplateRankKey::from_structural_hit(h, None, 100, opt_t.max(h.cov_target));
                        k.identity_tier =
                            pvault_query::service::structure3d::TemplateIdentityTier::IdenticalOrPointMutant;
                        k.neg_pct_id_1d = core::cmp::Reverse(100);
                        k
                    };
                    // Match `exact_key.neg_tm_milli` unconditionally so `lb_key <= exact_key`
                    // holds even on exact ties with finite `tm_score`.
                    lb_key.neg_tm_milli = sort_key.neg_tm_milli;
                    (h, sort_key, lb_key)
                })
                .collect();
        if eligible.is_empty() {
            return None;
        }
        eligible.sort_unstable_by_key(|&(_, sort_key, _)| sort_key);
        let mut best: Option<(PrecomputedCluster3d, TemplateRankKey)> = None;
        for (hit, sort_key, lb_key) in eligible.into_iter().take(MAX_EXP_PROMOTION_CANDIDATES) {
            if best.as_ref().is_some_and(|(_, bk)| lb_key >= *bk) {
                continue;
            }
            let Some(p3d_cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if self
                .structure_vault()
                .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, p3d_cid))
            {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(p3d_cid) else {
                continue;
            };
            let Some(mut exact_key) =
                evaluate_verified_precomputed_rank_key(&loaded, chain_residues, sp_cleavage_pos)
            else {
                continue;
            };
            exact_key.neg_tm_milli = sort_key.neg_tm_milli;
            if best.as_ref().is_none_or(|(_, bk)| exact_key < *bk) {
                best = Some((loaded, exact_key));
            }
        }
        best
    }
}

struct ExpPromotionState {
    best_primary: Option<PrecomputedCluster3d>,
    best_key: Option<TemplateRankKey>,
    cached_predicted: Option<PrecomputedCluster3d>,
}

fn push_ranked_exp_cid(
    dst: &mut Vec<RankedExpCandidate>,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    incumbent_cid: Option<P3dChainId>,
    cid: P3dChainId,
    (est_pct_id, explicit_cov, explicit_cov_target): (u8, Option<u8>, Option<u8>),
    (construct_len, sp_cleavage_pos): (usize, usize),
) {
    if Some(cid) == incumbent_cid {
        return;
    }
    let c_idx = cid.get() as usize;
    if !p3d_view
        .soa_3d()
        .source(c_idx)
        .is_some_and(StructureSource::is_experimental)
    {
        return;
    }
    let span_len = p3d_view.chains().get(c_idx).map_or(0, |e| e.span_len);
    let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
    let lb_eff_cov = optimistic_exp_cov_pct(span_len, construct_len, sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(span_len),
        construct_len_u32,
    );
    let sort_key = TemplateRankKey::from_p3d_chain_in_view(
        cid,
        p3d_view,
        est_pct_id,
        explicit_cov.unwrap_or(lb_eff_cov),
        explicit_cov_target.unwrap_or(lb_cov_target),
    );
    let lb_key =
        TemplateRankKey::from_p3d_chain_in_view(cid, p3d_view, 100, lb_eff_cov, lb_cov_target);
    dst.push(RankedExpCandidate {
        cid,
        sort_key,
        lb_key,
    });
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Collects unpinned experimental promotion candidates split into:
    /// 1. `certified`: `.p3djoin`-certified & Stage-5 homology-verified `structural_hits`
    ///    (guaranteed never to be starved by unverified chimeric `ByAccession` fusions).
    /// 2. `unverified`: additional `ByAccession` experimental chains not already in `certified`.
    fn collect_unpinned_exp_candidates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: &DualTrackTemplateResolveSpec<'_>,
        incumbent: Option<&PrecomputedCluster3d>,
        structural_hits: &[P3dStructuralSearchHitDto],
        sp_cleavage_pos: usize,
    ) -> PartitionedExpCandidates {
        let construct_len = spec.construct_slice.residues().len();
        let p3d_view = p3d.index_view();
        let incumbent_cid = incumbent.map(precomputed_chain_id);
        let mut certified: Vec<RankedExpCandidate> = Vec::new();
        let mut unverified: Vec<RankedExpCandidate> = Vec::new();

        self.collect_join_and_hit_exp_candidates(
            &p3d_view,
            spec,
            incumbent_cid,
            structural_hits,
            (construct_len, sp_cleavage_pos),
            &mut certified,
        );

        certified.sort_unstable_by_key(|c| (c.cid.get(), c.sort_key));
        certified.dedup_by_key(|c| c.cid);

        if let Some(inc) = incumbent {
            let mut probes = Vec::new();
            push_accession_probes_for_template(inc, &mut probes);
            for probe in probes {
                for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if certified
                        .binary_search_by_key(&cid.get(), |c| c.cid.get())
                        .is_err()
                    {
                        push_ranked_exp_cid(
                            &mut unverified,
                            &p3d_view,
                            incumbent_cid,
                            cid,
                            (100, None, None),
                            (construct_len, sp_cleavage_pos),
                        );
                    }
                }
            }
        }

        certified.sort_unstable_by_key(|c| c.sort_key);
        unverified.sort_unstable_by_key(|c| (c.cid.get(), c.lb_key));
        unverified.dedup_by_key(|c| c.cid);
        unverified.sort_unstable_by_key(|c| c.lb_key);
        PartitionedExpCandidates {
            certified,
            unverified,
        }
    }

    fn collect_join_and_hit_exp_candidates(
        self,
        p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
        spec: &DualTrackTemplateResolveSpec<'_>,
        incumbent_cid: Option<P3dChainId>,
        structural_hits: &[P3dStructuralSearchHitDto],
        (construct_len, sp_cleavage_pos): (usize, usize),
        certified: &mut Vec<RankedExpCandidate>,
    ) {
        let soa = p3d_view.soa_3d();
        let chains = p3d_view.chains();
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                spec.exact_member_anchor.map(|a| a.seq_id),
                spec.target_cid
                    .and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
                    let est_id = if e.flags.is_near_exact_mutant() {
                        95
                    } else {
                        100
                    };
                    let est_cov =
                        optimistic_exp_cov_pct(e.chain_atom_len, construct_len, sp_cleavage_pos);
                    let span_len = chains
                        .get(e.chain_id.get() as usize)
                        .map_or(e.chain_atom_len, |c| c.span_len);
                    let est_cov_target =
                        pvault_query::service::structure3d::optimistic_target_cov_pct(
                            u32::from(span_len),
                            u32::from(e.chain_atom_len),
                        );
                    push_ranked_exp_cid(
                        certified,
                        p3d_view,
                        incumbent_cid,
                        e.chain_id,
                        (est_id, Some(est_cov), Some(est_cov_target)),
                        (construct_len, sp_cleavage_pos),
                    );
                }
            }
        }
        for hit in structural_hits {
            if hit.pct_id_1d < 40 || hit.cov_query < 50 {
                continue;
            }
            let Some(cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if Some(cid) == incumbent_cid
                || !soa
                    .source(cid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            let eff_cov =
                structural_hit_effective_cov_pct(hit, construct_len, sp_cleavage_pos, true);
            let sort_key =
                TemplateRankKey::from_structural_hit(hit, Some(p3d_view), eff_cov, hit.cov_target);
            let lb_key =
                build_p3d_chain_lower_bound_key(cid, p3d_view, construct_len, sp_cleavage_pos);
            certified.push(RankedExpCandidate {
                cid,
                sort_key,
                lb_key,
            });
        }
    }

    fn promote_best_experimental_candidate(
        self,
        candidates: Vec<RankedExpCandidate>,
        sorted_by_lb_key: bool,
        residues: &[Residue],
        sp_cleavage_pos: usize,
        state: &mut ExpPromotionState,
    ) {
        for cand in candidates.into_iter().take(MAX_EXP_PROMOTION_CANDIDATES) {
            if state.best_key.is_some_and(|bk| cand.lb_key >= bk) {
                if sorted_by_lb_key {
                    break;
                }
                continue;
            }
            if self
                .structure_vault()
                .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cand.cid))
            {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cand.cid) else {
                continue;
            };
            let Some(exact_key) =
                evaluate_verified_precomputed_rank_key(&loaded, residues, sp_cleavage_pos)
            else {
                continue;
            };
            if state.best_key.is_none_or(|bk| exact_key < bk) {
                if state.cached_predicted.is_none()
                    && state.best_primary.as_ref().is_some_and(|prev| {
                        !prev
                            .resolved_3d
                            .structure_source
                            .is_some_and(StructureSource::is_experimental)
                    })
                {
                    state.cached_predicted = state.best_primary.take();
                }
                state.best_primary = Some(loaded);
                state.best_key = Some(exact_key);
            }
        }
    }

    fn resolve_parallel_afdb_disorder_track(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        primary_exp: &PrecomputedCluster3d,
        cached_predicted: Option<PrecomputedCluster3d>,
    ) -> Option<AfdbDisorderTrack> {
        let residues = spec.construct_slice.residues();
        if let Some(cached) = cached_predicted
            && let Some(track) = validate_afdb_disorder_candidate(cached, residues)
        {
            return Some(track);
        }
        let p3d = self.structure_vault()?;
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let construct_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
        let mut cids: Vec<P3dChainId> = Vec::new();

        let mut push_pred_cid = |cid: P3dChainId| {
            if !soa
                .source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
            {
                cids.push(cid);
            }
        };

        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(residues))) {
            push_pred_cid(cid);
        }
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                spec.exact_member_anchor.map(|a| a.seq_id),
                spec.target_cid
                    .and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
                    push_pred_cid(e.chain_id);
                }
            }
        }
        if let Some(sec) = primary_exp.resolved_3d.secondary_accession.as_deref() {
            for_each_accession_join_chain(p3d, sec, &mut push_pred_cid);
        }
        for hit in spec.structural_hits {
            if hit.pct_id_1d >= 85
                && !StructureSource::is_experimental_label(&hit.source)
                && let Some(cid) = P3dChainId::new(hit.chain_id)
            {
                push_pred_cid(cid);
            }
        }
        if cids.is_empty() {
            return None;
        }
        cids.sort_unstable_by_key(|cid| cid.get());
        cids.dedup();
        cids.sort_unstable_by_key(|&cid| {
            AfdbDisorderRankKey::from_p3d_chain_in_view(cid, &p3d_view, construct_len_u16)
        });
        for cid in cids.into_iter().take(MAX_AFDB_DISORDER_CANDIDATE_LOADS) {
            if is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if let Some(track) = validate_afdb_disorder_candidate(loaded, residues) {
                return Some(track);
            }
        }
        None
    }

    fn finish_dual_track_resolution(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        primary: PrecomputedCluster3d,
        cached_predicted: Option<PrecomputedCluster3d>,
    ) -> ResolvedDualTrackTemplates {
        let afdb_disorder_track = if primary
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        {
            self.resolve_parallel_afdb_disorder_track(spec, &primary, cached_predicted)
        } else {
            None
        };
        ResolvedDualTrackTemplates {
            primary_3d: Some(std::sync::Arc::new(primary)),
            afdb_disorder_track,
        }
    }

    /// Resolves the primary (experimental-preferred) 3D template and optional parallel AFDB
    /// disorder track under [`TemplateRankKey`] (`INV-3D-TEMPLATE-TIER-RANK-1`,
    /// `INV-3D-DUAL-TRACK-DISORDER-2`, `INV-AUDIT-PARITY-3`).
    pub(crate) fn resolve_primary_and_disorder_3d_templates(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
    ) -> ResolvedDualTrackTemplates {
        let residues = spec.construct_slice.residues();
        if is_low_complexity_sequence(residues) {
            return ResolvedDualTrackTemplates {
                primary_3d: None,
                afdb_disorder_track: None,
            };
        }
        let sp_cleavage_pos =
            resolve_cassette_aware_sp_cleavage_pos(spec.construct_slice, spec.sp_override);
        let (pin, header_tok) = HeaderTemplatePin::classify(spec.header);

        if pin != HeaderTemplatePin::Unpinned
            && let Some(tok) = header_tok
            && let Some(pinned) = self.load_canonical_p3d_chain_as_precomputed(tok)
            && !is_unmodeled_or_low_complexity_p3d_template(&pinned)
            && VaultService::<S>::precomputed_3d_matches_construct_homology(&pinned, residues)
        {
            return self.finish_dual_track_resolution(spec, pinned, None);
        }

        let (mut best_primary, best_key, stage5_evaluated) = if let Some(initial) = self
            .resolve_chain_precomputed_3d(spec.header, residues, spec.target_cid)
            .filter(|loaded| !is_unmodeled_or_low_complexity_p3d_template(loaded))
        {
            let key = evaluate_precomputed_rank_key(&initial, residues, sp_cleavage_pos);
            (Some(initial), Some(key), false)
        } else if let Some((stage5, key)) = self.resolve_stage5_structural_3d_fallback(
            residues,
            spec.structural_hits,
            sp_cleavage_pos,
        ) {
            (Some(stage5), Some(key), true)
        } else {
            (None, None, true)
        };
        let mut cached_predicted: Option<PrecomputedCluster3d> = None;

        if let Some(p3d) = self.structure_vault() {
            let extra_hits = if stage5_evaluated {
                &[][..]
            } else {
                spec.structural_hits
            };
            let PartitionedExpCandidates {
                certified: certified_exp,
                unverified: unverified_exp,
            } = self.collect_unpinned_exp_candidates(
                p3d,
                spec,
                best_primary.as_ref(),
                extra_hits,
                sp_cleavage_pos,
            );
            let mut promo_state = ExpPromotionState {
                best_primary,
                best_key,
                cached_predicted,
            };
            self.promote_best_experimental_candidate(
                certified_exp,
                false,
                residues,
                sp_cleavage_pos,
                &mut promo_state,
            );
            self.promote_best_experimental_candidate(
                unverified_exp,
                true,
                residues,
                sp_cleavage_pos,
                &mut promo_state,
            );
            best_primary = promo_state.best_primary;
            cached_predicted = promo_state.cached_predicted;
        }

        let Some(primary) = best_primary else {
            return ResolvedDualTrackTemplates {
                primary_3d: None,
                afdb_disorder_track: None,
            };
        };
        self.finish_dual_track_resolution(spec, primary, cached_predicted)
    }

    fn collect_catalog_experimental_cids(
        self,
        cargo_residues: &[Residue],
        target_cid: Option<ClusterId>,
        exact_member_anchor: Option<ExactMemberAnchor>,
        primary_exp_cid: Option<P3dChainId>,
    ) -> Vec<P3dChainId> {
        let Some(p3d) = self.structure_vault() else {
            return primary_exp_cid.into_iter().collect();
        };
        if is_low_complexity_sequence(cargo_residues) {
            return Vec::new();
        }
        let view = p3d.index_view();
        let soa = view.soa_3d();
        let chains = view.chains();
        let mut ranked: Vec<(CatalogExpChainRank, P3dChainId)> = Vec::new();
        let mut push_if_exp = |cid: P3dChainId| {
            if Some(cid) == primary_exp_cid {
                return;
            }
            let c_idx = cid.get() as usize;
            if !soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental)
            {
                return;
            }
            let in_asm1 = soa
                .chain_assembly_meta(c_idx)
                .is_some_and(RawChainAssemblyMeta::in_assembly1);
            let span_len = chains.get(c_idx).map_or(0, |c| c.span_len);
            let res_nulls_last = soa.resolution(c_idx).map_or(
                u16::MAX,
                pvault_core::types::ExperimentalResolution::hundredths,
            );
            ranked.push((
                CatalogExpChainRank {
                    inv_in_assembly1: core::cmp::Reverse(in_asm1),
                    inv_span_len: core::cmp::Reverse(span_len),
                    resolution_nulls_last: res_nulls_last,
                    chain_id: cid.get(),
                },
                cid,
            ));
        };

        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
            cargo_residues,
        ))) {
            push_if_exp(cid);
        }
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                exact_member_anchor.map(|a| a.seq_id),
                target_cid.and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
                    push_if_exp(e.chain_id);
                }
            }
        }
        ranked.sort_unstable_by_key(|&(rank, cid)| (cid.get(), rank));
        ranked.dedup_by_key(|(_, cid)| *cid);
        ranked.sort_unstable_by_key(|&(rank, _)| rank);

        let mut out = Vec::with_capacity(MAX_CATALOG_EXP_CIDS_PER_CHAIN);
        if let Some(prim) = primary_exp_cid
            && !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, prim)
        {
            out.push(prim);
        }
        for (_, cid) in ranked {
            if out.len() >= MAX_CATALOG_EXP_CIDS_PER_CHAIN {
                break;
            }
            if !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
                out.push(cid);
            }
        }
        out
    }

    fn collect_pooled_class_pinned_exp_cids(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        members: &[usize],
        prepared: &[PreparedChain],
        cargo_residues: &[Residue],
    ) -> Vec<P3dChainId> {
        let mut pooled: Vec<P3dChainId> = Vec::new();
        for &m in members {
            let (pin, tok_opt) = HeaderTemplatePin::classify(&prepared[m].cargo_chain.header);
            if pin != HeaderTemplatePin::ExplicitChainOrPdb {
                continue;
            }
            let Some(tok) = tok_opt else {
                continue;
            };
            let Some(cid) = p3d.resolve_primary_chain_id_for_selector(tok) else {
                continue;
            };
            if is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if loaded
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
                && !is_unmodeled_or_low_complexity_p3d_template(&loaded)
                && VaultService::<S>::precomputed_3d_matches_construct_homology(
                    &loaded,
                    cargo_residues,
                )
            {
                pooled.push(cid);
            }
        }
        pooled.sort_unstable_by_key(|c| c.get());
        pooled.dedup();
        pooled
    }

    fn build_fresh_catalog_entry(
        self,
        spec: &FreshCatalogEntrySpec<'_>,
    ) -> ResolvedChainTemplateEntry {
        let dual_track =
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: spec.header_override.unwrap_or(&spec.cargo_chain.header),
                construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                sp_override: spec.sp_res.cargo_sp_override,
                target_cid: spec.target_cid,
                exact_member_anchor: spec.exact_anchor,
                structural_hits: spec.structural_hits,
            });
        let primary_exp_cid = dual_track
            .primary_3d
            .as_deref()
            .filter(|p| {
                p.resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental)
            })
            .map(precomputed_chain_id);
        let experimental_cids = if let Some(prim) = primary_exp_cid
            && (spec.is_monomer
                || (spec.multimer_has_shared_exact
                    && spec
                        .structural_hits
                        .iter()
                        .any(|h| h.chain_id == prim.get())))
        {
            vec![prim]
        } else if spec.is_monomer
            && self.structure_vault().is_some_and(|p3d| {
                let packed_table = p3d.packed_residue_table();
                spec.structural_hits.iter().any(|h| {
                    crate::multimer::is_solved_experimental_hit(p3d, packed_table.as_ref(), h)
                })
            })
        {
            Vec::new()
        } else if !spec.is_monomer && spec.multimer_has_shared_exact {
            primary_exp_cid.into_iter().collect()
        } else {
            self.collect_catalog_experimental_cids(
                &spec.cargo_chain.residues,
                spec.target_cid,
                spec.exact_anchor,
                primary_exp_cid,
            )
        };
        ResolvedChainTemplateEntry {
            dual_track,
            primary_exp_cid,
            experimental_cids,
            cargo_sp_override: spec.sp_res.cargo_sp_override,
            eval_sp_override: spec.sp_res.eval_sp_override,
            eval_curated_stored_tm: spec.sp_res.eval_curated_stored_tm,
        }
    }

    fn resolve_member_curated_sp_reusing_rep(
        self,
        input: &TemplateCatalogBuildInput<'_>,
        rep_prep: &PreparedChain,
        rep_anchor: Option<ExactMemberAnchor>,
        rep_sp_res: ChainCuratedSpResolution,
        member_idx: usize,
    ) -> ChainCuratedSpResolution {
        let m_prep = &input.prepared[member_idx];
        let m_anchor = input
            .exact_member_anchors
            .get(member_idx)
            .copied()
            .flatten();
        if m_prep.cassette_strip_kind == rep_prep.cassette_strip_kind
            && m_prep.eval_chain.residues == rep_prep.eval_chain.residues
            && m_anchor == rep_anchor
        {
            rep_sp_res
        } else {
            self.resolve_cargo_and_eval_curated_sp_context(
                &m_prep.eval_chain.residues,
                &m_prep.cargo_chain.residues,
                input.primary_clusters.hits_for_chain(member_idx).first(),
                m_anchor,
                m_prep.cassette_strip_kind,
            )
        }
    }

    fn group_catalog_members_by_exact_cargo(
        active_members: &[usize],
        prepared: &[PreparedChain],
    ) -> Vec<(usize, Vec<usize>)> {
        let mut exact_subgroups: Vec<(usize, Vec<usize>)> = Vec::new();
        for &m in active_members {
            let seq = prepared[m].cargo_chain.residues.as_slice();
            if let Some((_, members)) = exact_subgroups
                .iter_mut()
                .find(|(rep, _)| prepared[*rep].cargo_chain.residues.as_slice() == seq)
            {
                members.push(m);
            } else {
                exact_subgroups.push((m, vec![m]));
            }
        }
        exact_subgroups
    }

    fn append_pooled_pinned_cids(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        active_members: &[usize],
        prepared: &[PreparedChain],
        cargo_residues: &[Residue],
        dest: &mut Vec<P3dChainId>,
    ) {
        let pooled = self.collect_pooled_class_pinned_exp_cids(
            p3d,
            active_members,
            prepared,
            cargo_residues,
        );
        for cid in pooled {
            if dest.len() >= MAX_CATALOG_EXP_CIDS_PER_CHAIN {
                break;
            }
            if !dest.contains(&cid) {
                dest.push(cid);
            }
        }
    }

    /// Resolves per-chain primary/disorder 3D templates and bounded experimental `.p3d` candidate
    /// lists once per `cargo_partition` equivalence class (Phase A, `INV-W4C-TEMPLATE-CATALOG-3`,
    /// `INV-W4C-CARGO-NORM-1`, `INV-SEAM-5`), resolving multi-copy classes header-agnostically
    /// while pooling explicit pinned PDB hints across all members and separating cargo-invariant
    /// `cargo_sp_override` from per-chain eval-frame `(eval_sp_override, eval_curated_stored_tm)`.
    pub(crate) fn resolve_chain_template_catalog(
        self,
        input: &TemplateCatalogBuildInput<'_>,
    ) -> ResolvedTemplateCatalog {
        let n = input.prepared.len();
        let mut entries: Vec<Option<ResolvedChainTemplateEntry>> = (0..n).map(|_| None).collect();
        let Some(p3d) = self.structure_vault() else {
            return ResolvedTemplateCatalog { entries };
        };
        if n == 0 {
            return ResolvedTemplateCatalog { entries };
        }
        let is_monomer = n == 1;
        let chain_modes: Vec<ChainAuditExecutionMode> =
            input.prepared.iter().map(|p| p.execution_mode).collect();
        let multimer_has_shared_exact = n > 1
            && crate::multimer::multimer_hits_already_have_exact_shared_stem(
                p3d,
                input.cargo_chains,
                &chain_modes,
                input.per_chain_hits,
            );

        for class in input.cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&m| {
                    input.prepared[m].execution_mode == ChainAuditExecutionMode::FullProtein
                })
                .collect();
            if active_members.is_empty() {
                continue;
            }
            let is_multi_copy = class.is_multi_copy();
            for (sub_rep_idx, sub_members) in
                Self::group_catalog_members_by_exact_cargo(&active_members, input.prepared)
            {
                let rep_prep = &input.prepared[sub_rep_idx];
                let forced_cid = (sub_rep_idx == 0 && is_monomer)
                    .then_some(input.explicit_cid)
                    .flatten();
                let target_cid = forced_cid.or_else(|| {
                    input
                        .primary_clusters
                        .hits_for_chain(sub_rep_idx)
                        .first()
                        .map(|h| h.cluster_id)
                });
                let rep_anchor = input
                    .exact_member_anchors
                    .get(sub_rep_idx)
                    .copied()
                    .flatten();
                let rep_sp_res = self.resolve_cargo_and_eval_curated_sp_context(
                    &rep_prep.eval_chain.residues,
                    &rep_prep.cargo_chain.residues,
                    input.primary_clusters.hits_for_chain(sub_rep_idx).first(),
                    rep_anchor,
                    rep_prep.cassette_strip_kind,
                );
                let mut rep_entry = self.build_fresh_catalog_entry(&FreshCatalogEntrySpec {
                    cargo_chain: &rep_prep.cargo_chain,
                    header_override: is_multi_copy.then_some(""),
                    sp_res: rep_sp_res,
                    target_cid,
                    exact_anchor: rep_anchor,
                    structural_hits: input.per_chain_hits.hits_for_chain(sub_rep_idx),
                    is_monomer,
                    multimer_has_shared_exact,
                });
                if is_multi_copy {
                    self.append_pooled_pinned_cids(
                        p3d,
                        &active_members,
                        input.prepared,
                        &rep_prep.cargo_chain.residues,
                        &mut rep_entry.experimental_cids,
                    );
                }
                for &m in sub_members.iter().skip(1) {
                    let m_sp_res = self.resolve_member_curated_sp_reusing_rep(
                        input, rep_prep, rep_anchor, rep_sp_res, m,
                    );
                    entries[m] = Some(ResolvedChainTemplateEntry {
                        dual_track: clone_dual_track(&rep_entry.dual_track),
                        primary_exp_cid: rep_entry.primary_exp_cid,
                        experimental_cids: rep_entry.experimental_cids.clone(),
                        cargo_sp_override: m_sp_res.cargo_sp_override,
                        eval_sp_override: m_sp_res.eval_sp_override,
                        eval_curated_stored_tm: m_sp_res.eval_curated_stored_tm,
                    });
                }
                entries[sub_rep_idx] = Some(rep_entry);
            }
        }
        ResolvedTemplateCatalog { entries }
    }

    fn load_cached_valid_p3d_arc(
        self,
        cid: P3dChainId,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<std::sync::Arc<PrecomputedCluster3d>> {
        if let Some(cached) = p3d_cache.get(&cid) {
            return (!is_unmodeled_or_low_complexity_p3d_template(cached))
                .then(|| std::sync::Arc::clone(cached));
        }
        if self
            .structure_vault()
            .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid))
        {
            return None;
        }
        let loaded = self.load_p3d_chain_as_precomputed(cid)?;
        if is_unmodeled_or_low_complexity_p3d_template(&loaded) {
            return None;
        }
        let arc = std::sync::Arc::new(loaded);
        p3d_cache.insert(cid, std::sync::Arc::clone(&arc));
        Some(arc)
    }

    fn select_best_solved_promotion_candidate<'a>(
        self,
        targets: &[SolvedTemplatePromotionTarget<'a>],
        cargo_residues: &[Residue],
        sp_cleavage_pos: usize,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<BestSolvedPromotionCandidate<'a>> {
        let mut best: Option<BestSolvedPromotionCandidate<'a>> = None;
        for &target in targets {
            let Some(arc) = self.load_cached_valid_p3d_arc(target.source_cid, p3d_cache) else {
                continue;
            };
            if !arc
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            let proj = AtomConstructProjection::<Construct>::build(&arc, cargo_residues);
            let cov = proj.projected_identity_and_coverage(
                arc.active_3d_residues(),
                cargo_residues,
                sp_cleavage_pos,
            );
            if !cov.meets_construct_homology(cargo_residues.len()) {
                continue;
            }
            let eff_cov = cov.effective_cov_pct(true);
            let pct_id_1d = cov.pct_id_1d;
            let cand_key = (eff_cov, pct_id_1d, core::cmp::Reverse(target.source_cid));
            let dominates = best.as_ref().is_none_or(|b| {
                cand_key
                    > (
                        b.eff_cov,
                        b.pct_id_1d,
                        core::cmp::Reverse(b.target.source_cid),
                    )
            });
            if dominates {
                best = Some(BestSolvedPromotionCandidate {
                    target,
                    arc,
                    eff_cov,
                    pct_id_1d,
                });
            }
        }
        best
    }

    /// Reconciles Phase A's independently ranked `primary_3d` against the class-pooled Stage-5
    /// `AlreadySolved` assembly/monomer candidates BEFORE NeRF-decoding surface, disulfides, and
    /// holo cofactors (`INV-PR1-TEMPLATE-AUTHORITY-1`). Preserves explicit `--cluster-id`,
    /// explicit FASTA header pins (`AF-*`, `XXXX_Y`, `chain_<id>`), and AFDB dual-track disorder
    /// handling, while ensuring permutation invariance across homomer ASU density asymmetries and
    /// differently-tagged copies of the same cargo.
    fn reconcile_solved_primary_template(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        resolved: &mut ResolvedSpineTemplatesAndSp,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) {
        if spec.solved_targets.is_empty() || spec.forced_cid.is_some() {
            return;
        }
        if !spec.header_agnostic
            && HeaderTemplatePin::classify(&spec.cargo_chain.header).0
                != HeaderTemplatePin::Unpinned
        {
            return;
        }
        let cargo_residues = spec.cargo_chain.residues.as_slice();
        let sp_cleavage_pos = resolve_cassette_aware_sp_cleavage_pos(
            spec.cargo_chain.as_polypeptide_slice(),
            resolved.cargo_sp_override,
        );
        let Some(best) = self.select_best_solved_promotion_candidate(
            spec.solved_targets,
            cargo_residues,
            sp_cleavage_pos,
            p3d_cache,
        ) else {
            return;
        };
        if resolved
            .primary_3d
            .as_deref()
            .is_some_and(|inc| precomputed_chain_id(inc) == best.target.source_cid)
        {
            return;
        }
        let should_promote = match resolved.primary_3d.as_deref() {
            None => true,
            Some(inc)
                if !inc
                    .resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental) =>
            {
                let inc_proj = AtomConstructProjection::<Construct>::build(inc, cargo_residues);
                let inc_cov = inc_proj.projected_identity_and_coverage(
                    inc.active_3d_residues(),
                    cargo_residues,
                    sp_cleavage_pos,
                );
                let solved_tier = (
                    TemplateIdentityTier::from_pct_id(best.pct_id_1d),
                    TemplateCoverageTier::from_pct(best.eff_cov),
                );
                let inc_tier = (
                    TemplateIdentityTier::from_pct_id(inc_cov.pct_id_1d),
                    TemplateCoverageTier::from_pct(inc_cov.effective_cov_pct(false)),
                );
                solved_tier <= inc_tier
            }
            Some(inc) => {
                let inc_proj = AtomConstructProjection::<Construct>::build(inc, cargo_residues);
                let inc_eff_cov = inc_proj
                    .projected_identity_and_coverage(
                        inc.active_3d_residues(),
                        cargo_residues,
                        sp_cleavage_pos,
                    )
                    .effective_cov_pct(true);
                if precomputed_template_matches_pdb_id(inc, best.target.pdb_id) {
                    best.eff_cov > inc_eff_cov
                } else {
                    best.eff_cov
                        .saturating_add(SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT)
                        >= inc_eff_cov
                }
            }
        };
        if !should_promote {
            return;
        }
        if let Some(prev) = resolved.primary_3d.replace(best.arc)
            && resolved.afdb_disorder_track.is_none()
            && !prev
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        {
            resolved.afdb_disorder_track =
                validate_afdb_disorder_candidate_arc(prev, cargo_residues);
        }
    }

    fn resolve_spine_templates_and_sp(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> ResolvedSpineTemplatesAndSp {
        if spec.execution_mode != ChainAuditExecutionMode::FullProtein {
            return ResolvedSpineTemplatesAndSp::default();
        }
        let mut resolved = if let Some(entry) = spec.catalog_entry {
            ResolvedSpineTemplatesAndSp {
                cargo_sp_override: entry.cargo_sp_override,
                eval_sp_override: entry.eval_sp_override,
                eval_curated_stored_tm: entry.eval_curated_stored_tm,
                primary_3d: entry.dual_track.primary_3d.clone(),
                afdb_disorder_track: entry.dual_track.afdb_disorder_track.clone(),
            }
        } else {
            let sp_res = self.resolve_cargo_and_eval_curated_sp_context(
                &spec.eval_chain.residues,
                &spec.cargo_chain.residues,
                spec.top_cluster_hit,
                spec.exact_member_anchor,
                spec.cassette_strip_kind,
            );
            let dual =
                self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                    header: if spec.header_agnostic {
                        ""
                    } else {
                        &spec.cargo_chain.header
                    },
                    construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                    sp_override: sp_res.cargo_sp_override,
                    target_cid: spec.target_cid,
                    exact_member_anchor: spec.exact_member_anchor,
                    structural_hits: spec.structural_hits,
                });
            ResolvedSpineTemplatesAndSp {
                cargo_sp_override: sp_res.cargo_sp_override,
                eval_sp_override: sp_res.eval_sp_override,
                eval_curated_stored_tm: sp_res.eval_curated_stored_tm,
                primary_3d: dual.primary_3d,
                afdb_disorder_track: dual.afdb_disorder_track,
            }
        };
        if let Some(arc) = resolved.primary_3d.as_ref() {
            p3d_cache
                .entry(precomputed_chain_id(arc))
                .or_insert_with(|| std::sync::Arc::clone(arc));
        }
        self.reconcile_solved_primary_template(spec, &mut resolved, p3d_cache);
        resolved
    }

    fn resolve_spine_holo_in_eval_frame(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        cargo_sp_override: SignalPeptideOverride,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        afdb_p3d: Option<&PrecomputedCluster3d>,
    ) -> SpineHoloEvalResult {
        let eval_len = spec.eval_chain.residues.len();
        if spec.execution_mode != ChainAuditExecutionMode::FullProtein {
            return SpineHoloEvalResult::empty(eval_len);
        }
        let cargo_offset0 = usize::from(spec.cargo_offset_in_eval);
        let needs_rebase = cargo_offset0 > 0 || spec.cargo_chain.residues.len() != eval_len;
        let safe_holo_hits = filter_non_poly_unknown_holo_hits(
            self.structure_vault().map(std::sync::Arc::as_ref),
            spec.structural_hits,
        );
        // INV-CMM-3 + INV-W4C-CARGO-NORM-1: derive Stage-1 secretory redox context strictly in the
        // cargo frame via boolean `has_signal_peptide` (honoring unlocalized curated SPs and
        // ensuring N-terminal expression cassettes never perturb GSH redox-adduct gating).
        let cargo_has_sp = resolve_signal_peptide_residues(
            spec.cargo_chain.as_polypeptide_slice(),
            cargo_sp_override,
        )
        .has_signal_peptide;
        let redox_ctx =
            super::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(cargo_has_sp);
        let holo = self.resolve_validated_chain_holo_cofactors(
            &spec.cargo_chain.residues,
            pre_resolved_3d,
            afdb_p3d,
            safe_holo_hits.as_ref(),
            redox_ctx,
        );
        let cofactor_pocket_mask = if needs_rebase {
            FrameMask::from_vec(expand_bool_mask_at_offset(
                &holo.cofactor_pocket_mask,
                cargo_offset0,
                eval_len,
            ))
        } else {
            FrameMask::from_vec(holo.cofactor_pocket_mask)
        };
        let propagated_metal_cys_construct_indices = if needs_rebase {
            shift_usize_indices_at_offset(
                &holo.propagated_metal_cys_construct_indices,
                cargo_offset0,
                eval_len,
            )
        } else {
            holo.propagated_metal_cys_construct_indices
        };
        let verified_3d_cofactor_spans: Vec<super::holo_propagate::VerifiedHoloCofactor> =
            if needs_rebase {
                holo.verified_cofactor_spans
                    .into_iter()
                    .map(|e| e.shift_by(cargo_offset0, eval_len))
                    .collect()
            } else {
                holo.verified_cofactor_spans
            };
        let vetted_cofactor_contacts = if needs_rebase {
            holo.vetted_construct_contacts
                .shift_by(cargo_offset0, eval_len)
        } else {
            holo.vetted_construct_contacts
        };
        SpineHoloEvalResult {
            cofactor_pocket_mask,
            verified_3d_cofactors: holo.verified_cofactors,
            verified_3d_cofactor_spans,
            propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
        }
    }

    fn build_fresh_chain_spine(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> PrecomputedChainSpine {
        let chain = spec.eval_chain;
        let eval_len = chain.residues.len();
        if spec.execution_mode.is_short_circuit() {
            return PrecomputedChainSpine::empty_short_circuit(eval_len);
        }
        let cargo_offset0 = usize::from(spec.cargo_offset_in_eval);
        let resolved = self.resolve_spine_templates_and_sp(spec, p3d_cache);
        let needs_rebase = cargo_offset0 > 0 || spec.cargo_chain.residues.len() != eval_len;
        let afdb_disorder_track = resolved.afdb_disorder_track.map(|mut track| {
            if needs_rebase {
                track.projection = track
                    .projection
                    .rebase_into_eval_frame(cargo_offset0, eval_len);
            }
            track
        });
        let holo = self.resolve_spine_holo_in_eval_frame(
            spec,
            resolved.cargo_sp_override,
            resolved.primary_3d.as_deref(),
            afdb_disorder_track.as_ref().map(|t| t.p3d.as_ref()),
        );

        let chain_slice = chain.as_polypeptide_slice();
        // INV-D2-DISULFIDE-METAL-PRECEDENCE-1 + INV-COF-SSOT-1: pass validated propagated holo
        // metal-Cys indices and direct-primary vetted contacts/codes into
        // `PrecomputedChainSpineCore::build_with_spec` BEFORE Step 2 `sg_disulfide_cys_mask`,
        // `anchors`, and `soluble_core_crop` execute.
        let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice: chain_slice,
            pre_resolved_3d: resolved.primary_3d.as_deref(),
            afdb_disorder_track,
            sp_override: resolved.eval_sp_override,
            curated_stored_tm_helices: resolved.eval_curated_stored_tm,
            propagated_metal_cys_construct_indices: &holo.propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts: holo.vetted_cofactor_contacts.as_ref(),
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        let matched_motifs = scan_sequence_motifs_with_projected_3di(
            chain_slice,
            resolved.primary_3d.as_deref(),
            core.projection.as_ref(),
        );
        PrecomputedChainSpine {
            matched_motifs,
            pre_resolved_3d: resolved.primary_3d,
            core,
            quaternary_interface_mask: FrameMask::falses(eval_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(eval_len),
            cofactor_pocket_mask: holo.cofactor_pocket_mask,
            vetted_cofactor_contacts: holo.vetted_cofactor_contacts,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
            propagated_metal_cys_construct_indices: holo.propagated_metal_cys_construct_indices,
            verified_3d_cofactors: holo.verified_3d_cofactors,
            verified_3d_cofactor_spans: holo.verified_3d_cofactor_spans,
            has_shared_3d_co_complex: false,
        }
    }

    fn clone_reusable_chain_spine(
        rep: &PrecomputedChainSpine,
        eval_len: usize,
    ) -> PrecomputedChainSpine {
        PrecomputedChainSpine {
            matched_motifs: rep.matched_motifs.clone(),
            pre_resolved_3d: rep.pre_resolved_3d.clone(),
            core: rep.core.clone(),
            quaternary_interface_mask: FrameMask::falses(eval_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(eval_len),
            cofactor_pocket_mask: rep.cofactor_pocket_mask.clone(),
            vetted_cofactor_contacts: rep.vetted_cofactor_contacts.clone(),
            vetted_primary_atom_contacts: rep.vetted_primary_atom_contacts.clone(),
            direct_primary_verified_cofactors: rep.direct_primary_verified_cofactors.clone(),
            propagated_metal_cys_construct_indices: rep
                .propagated_metal_cys_construct_indices
                .clone(),
            verified_3d_cofactors: rep.verified_3d_cofactors.clone(),
            verified_3d_cofactor_spans: rep.verified_3d_cofactor_spans.clone(),
            has_shared_3d_co_complex: false,
        }
    }

    fn finalize_spine_quaternary_and_coiled_coil_masks(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) {
        mark_pairwise_interchain_3d_interfaces(
            asm_input.prepared,
            spines,
            self.structure_vault().map(std::sync::Arc::as_ref),
        );
        self.mark_solved_assembly_interchain_3d_interfaces(asm_input, spines, p3d_cache);
        propagate_homotypic_partial_template_masks(asm_input.prepared, asm_input.partition, spines);

        for (sp, prep) in spines.iter_mut().zip(asm_input.prepared) {
            if !prep.execution_mode.is_valid_protein() {
                continue;
            }
            sp.interchain_3d_mask
                .clone_from(&sp.quaternary_interface_mask);
            sp.core
                .soluble_core_crop
                .mark_canonical_coiled_coil_heptad_mask(
                    &prep.eval_chain.residues,
                    sp.quaternary_interface_mask.as_bool_mut_slice(),
                );
        }
    }

    pub(crate) fn precompute_chain_spines(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        primary_clusters: &ChainClusterHitCsr,
        exact_member_anchors: &[Option<ExactMemberAnchor>],
        explicit_cid: Option<ClusterId>,
    ) -> Vec<PrecomputedChainSpine> {
        #[derive(Copy, Clone, PartialEq, Eq)]
        struct SpineClassKey {
            execution_mode: ChainAuditExecutionMode,
            cassette_strip_kind: CassetteStripKind,
            cargo_offset_in_eval: u16,
            target_cid: Option<ClusterId>,
        }

        let n = asm_input.prepared.len();
        let is_monomer = n == 1;
        let solved_targets = extract_solved_promotion_targets(asm_input);
        let mut p3d_cache = seed_phase_c_p3d_cache(asm_input.template_catalog);
        let mut spine_slots: Vec<Option<PrecomputedChainSpine>> = (0..n).map(|_| None).collect();

        for class in asm_input.partition.classes() {
            let class_solved_targets =
                pool_class_solved_targets(&class.member_indices, &solved_targets);
            let mut class_built: Vec<(SpineClassKey, usize)> = Vec::new();
            for &idx in &class.member_indices {
                let prep = &asm_input.prepared[idx];
                let eval_len = prep.eval_chain.residues.len();
                if prep.execution_mode.is_short_circuit() {
                    spine_slots[idx] = Some(PrecomputedChainSpine::empty_short_circuit(eval_len));
                    continue;
                }
                let forced_cid = (idx == 0 && is_monomer).then_some(explicit_cid).flatten();
                let target_cid = forced_cid.or_else(|| {
                    primary_clusters
                        .hits_for_chain(idx)
                        .first()
                        .map(|h| h.cluster_id)
                });
                let key = SpineClassKey {
                    execution_mode: prep.execution_mode,
                    cassette_strip_kind: prep.cassette_strip_kind,
                    cargo_offset_in_eval: prep.cargo_offset_in_eval,
                    target_cid,
                };
                if let Some(&(_, donor_idx)) = class_built.iter().find(|&&(k, donor_idx)| {
                    k == key
                        && asm_input.prepared[donor_idx].eval_chain.residues
                            == prep.eval_chain.residues
                }) && let Some(donor) = spine_slots[donor_idx].as_ref()
                {
                    spine_slots[idx] = Some(Self::clone_reusable_chain_spine(donor, eval_len));
                    continue;
                }
                let catalog_entry = asm_input
                    .template_catalog
                    .and_then(|cat| cat.entries.get(idx))
                    .and_then(Option::as_ref);
                let spine = self.build_fresh_chain_spine(
                    &FreshChainSpineBuildSpec {
                        eval_chain: &prep.eval_chain,
                        cargo_chain: &prep.cargo_chain,
                        header_agnostic: class.is_multi_copy(),
                        cargo_offset_in_eval: prep.cargo_offset_in_eval,
                        cassette_strip_kind: prep.cassette_strip_kind,
                        execution_mode: prep.execution_mode,
                        forced_cid,
                        target_cid,
                        top_cluster_hit: primary_clusters.hits_for_chain(idx).first(),
                        exact_member_anchor: exact_member_anchors.get(idx).copied().flatten(),
                        structural_hits: asm_input.per_chain_hits.hits_for_chain(idx),
                        catalog_entry,
                        solved_targets: &class_solved_targets,
                    },
                    &mut p3d_cache,
                );
                spine_slots[idx] = Some(spine);
                class_built.push((key, idx));
            }
        }

        let mut spines: Vec<PrecomputedChainSpine> = spine_slots
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                s.unwrap_or_else(|| {
                    PrecomputedChainSpine::empty_short_circuit(
                        asm_input.prepared[i].eval_chain.residues.len(),
                    )
                })
            })
            .collect();
        self.finalize_spine_quaternary_and_coiled_coil_masks(
            asm_input,
            &mut spines,
            &mut p3d_cache,
        );
        spines
    }

    fn mark_solved_assembly_interchain_3d_interfaces(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) {
        if asm_input.prepared.len() < 2 || asm_input.shared_pdb_assemblies.is_empty() {
            return;
        }
        // Prioritize solved co-complex assemblies with the highest minimum subunit coverage so
        // full-length crystal complexes (e.g., Fab complexes modeling terminal CH1–CL hinge Cys)
        // are applied ahead of truncated complexes with disordered termini.
        let mut order: Vec<usize> = (0..asm_input.shared_pdb_assemblies.len()).collect();
        order.sort_by(|&ia, &ib| {
            let a = &asm_input.shared_pdb_assemblies[ia];
            let b = &asm_input.shared_pdb_assemblies[ib];
            let min_cov_a = a
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .min()
                .unwrap_or(0);
            let min_cov_b = b
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .min()
                .unwrap_or(0);
            let sum_cov_a: u32 = a
                .subunit_mappings
                .iter()
                .map(|m| u32::from(m.cov_query))
                .sum();
            let sum_cov_b: u32 = b
                .subunit_mappings
                .iter()
                .map(|m| u32::from(m.cov_query))
                .sum();
            min_cov_b
                .cmp(&min_cov_a)
                .then_with(|| sum_cov_b.cmp(&sum_cov_a))
                .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
                .then_with(|| ia.cmp(&ib))
        });

        let mut applied_assemblies = 0usize;
        for idx in order {
            let asm = &asm_input.shared_pdb_assemblies[idx];
            if asm.subunit_mappings.len() < 2 {
                continue;
            }
            let first_pdb_chain = &asm.subunit_mappings[0].pdb_chain;
            if !asm
                .subunit_mappings
                .iter()
                .any(|m| m.pdb_chain != *first_pdb_chain)
            {
                continue;
            }
            if applied_assemblies < 2 {
                let applied =
                    self.apply_solved_assembly_interfaces(asm_input, asm, spines, p3d_cache, false);
                if applied {
                    applied_assemblies += 1;
                }
            } else {
                let min_id = asm
                    .subunit_mappings
                    .iter()
                    .map(|m| m.pct_id_1d)
                    .min()
                    .unwrap_or(0);
                let any_unmarked_cys =
                    asm_input.prepared.iter().zip(spines.iter()).any(|(p, sp)| {
                        p.eval_chain.residues.iter().enumerate().any(|(i, &r)| {
                            r == Residue::C
                                && !sp
                                    .interchain_disulfide_mask
                                    .as_bool_slice()
                                    .get(i)
                                    .copied()
                                    .unwrap_or(false)
                        })
                    });
                if min_id >= 80 && any_unmarked_cys {
                    let _ = self
                        .apply_solved_assembly_interfaces(asm_input, asm, spines, p3d_cache, true);
                }
            }
        }
    }

    fn apply_solved_assembly_interfaces(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        asm: &SharedPdbAssemblyDto,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
        disulfide_only: bool,
    ) -> bool {
        let mut entries: Vec<(
            usize,
            &str,
            ResolvedAssemblyChain,
            std::sync::Arc<PrecomputedCluster3d>,
            AtomConstructProjection,
        )> = Vec::with_capacity(asm.subunit_mappings.len());

        for mapping in &asm.subunit_mappings {
            let Some(q_idx) = mapping
                .query_chain_id
                .checked_sub(1)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if q_idx >= asm_input.prepared.len() || q_idx >= spines.len() {
                continue;
            }
            let Some(&resolved) = asm_input
                .resolved_assembly_chains
                .get(&(asm.pdb_id.clone(), mapping.pdb_chain.clone()))
            else {
                continue;
            };
            let Some(p3d_arc) = self.load_cached_valid_p3d_arc(resolved.source_cid, p3d_cache)
            else {
                continue;
            };
            let proj = AtomConstructProjection::build(
                &p3d_arc,
                &asm_input.prepared[q_idx].eval_chain.residues,
            );
            entries.push((q_idx, mapping.pdb_chain.as_str(), resolved, p3d_arc, proj));
        }

        let entry_atoms: Vec<Cow<'_, [BackboneResidueAtoms]>> = entries
            .iter()
            .map(|(_, _, resolved, p3d_arc, _)| match resolved.se3_op {
                Some(op) => Cow::Owned(transform_backbone_atoms(&p3d_arc.atoms0, &op)),
                None => Cow::Borrowed(p3d_arc.atoms0.as_slice()),
            })
            .collect();

        let mut any_contact = false;
        for a in 0..entries.len() {
            for b in (a + 1)..entries.len() {
                let (ci, chain_i, _, ref p3d_i, ref proj_i) = entries[a];
                let (cj, chain_j, _, ref p3d_j, ref proj_j) = entries[b];
                if ci == cj || chain_i == chain_j {
                    continue;
                }
                spines[ci].has_shared_3d_co_complex = true;
                spines[cj].has_shared_3d_co_complex = true;
                if project_ordered_assembly_pair(
                    asm_input.prepared,
                    spines,
                    (ci, p3d_i, proj_i, entry_atoms[a].as_ref()),
                    (cj, p3d_j, proj_j, entry_atoms[b].as_ref()),
                    disulfide_only,
                ) {
                    any_contact = true;
                }
            }
        }
        any_contact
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
        let (mut crop, tm_refutation) =
            crate::surface_and_rescue::build_spine_crop_with_3d_tm_guard(
                construct_slice,
                &spine.core.anchors,
                (&p3d_ctx.atoms0, gap_runs),
                proj,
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

#[inline]
fn raw_span_overlaps(a: [u16; 2], b: [u16; 2]) -> bool {
    a[0] <= b[1] && b[0] <= a[1]
}

/// Returns `true` iff a polymer chain break (`PolymerGapRun::atom_idx`, the 0-based `ModelAtomIdx0`
/// immediately following the break per `raw_p3d/mod.rs`) lies strictly between `prev` and `a_idx`.
#[inline]
fn span_transition_crosses_gap(
    prev: usize,
    a_idx: usize,
    gap_runs: &[pvault_3d::PolymerGapRun],
) -> bool {
    let (lo, hi) = if prev <= a_idx {
        (prev, a_idx)
    } else {
        (a_idx, prev)
    };
    gap_runs.iter().any(|g| {
        let gs = usize::from(g.atom_idx);
        lo < gs && gs <= hi
    })
}

fn collect_modeled_ca_atoms_in_span(
    track: crate::crop_3d::Tm3dTemplateTrack<'_>,
    span: [u16; 2],
) -> (Vec<[f32; 3]>, usize, bool) {
    let s0 = usize::from(span[0].saturating_sub(1));
    let e0 = usize::from(span[1]);
    let atoms0 = &track.p3d_ctx.atoms0;
    let gap_runs = &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
    let mut coords = Vec::new();
    let mut prev_atom: Option<usize> = None;
    let mut crosses_gap = false;
    for q0 in s0..e0 {
        if let Some(a_idx) = track.proj.construct_to_atom_usize(q0)
            && let Some(atom) = atoms0.get(a_idx)
            && atom.ca.iter().all(|c| c.is_finite())
        {
            if let Some(prev) = prev_atom
                && span_transition_crosses_gap(prev, a_idx, gap_runs)
            {
                crosses_gap = true;
            }
            prev_atom = Some(a_idx);
            coords.push(atom.ca);
        }
    }
    let span_len = e0.saturating_sub(s0).max(1);
    (coords, span_len, crosses_gap)
}

fn count_inter_helix_ca_contacts(a: &[[f32; 3]], b: &[[f32; 3]], cutoff_sq: f32) -> usize {
    let mut contacts = 0usize;
    for ca_i in a {
        for ca_j in b {
            let dx = ca_i[0] - ca_j[0];
            let dy = ca_i[1] - ca_j[1];
            let dz = ca_i[2] - ca_j[2];
            if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                contacts += 1;
            }
        }
    }
    contacts
}

fn primary_tracks_span_as_beta_sheet_majority(
    primary: crate::crop_3d::Tm3dTemplateTrack<'_>,
    span: [u16; 2],
    dssp_cache: &mut Option<Vec<pvault_core::types::SecondaryStructure>>,
) -> bool {
    let atoms0 = &primary.p3d_ctx.atoms0;
    let states = dssp_cache.get_or_insert_with(|| {
        let gap_runs = &primary.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
        pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(atoms0, None, gap_runs).states
    });
    let s0 = usize::from(span[0].saturating_sub(1));
    let e0 = usize::from(span[1]);
    let mut modeled = 0usize;
    let mut sheet = 0usize;
    for q0 in s0..e0 {
        if let Some(a_idx) = primary.proj.construct_to_atom_usize(q0)
            && let Some(&ss) = states.get(a_idx)
        {
            modeled += 1;
            if ss == pvault_core::types::SecondaryStructure::Sheet {
                sheet += 1;
            }
        }
    }
    modeled > 0 && sheet.saturating_mul(2) >= modeled
}

/// Experimental-first dual-track AFDB rescue merger (`INV-W2A-TM-COOP-DSSP-3`): merges strictly
/// newly rescued AFDB spans (disjoint from both `initial_tms` and `primary_spans`) when `primary`
/// either leaves `< 50%` modeled / crosses a polymer gap, OR models `>= 50%` without β-sheet
/// contradiction while packing (`>= 3` Cα–Cα contacts `<= 12.0 Å`) against the primary TM bundle
/// (rescuing cryo-EM kinked `NPxxY` TM7 on `7DHI_R`).
fn merge_afdb_rescued_spans_into_primary(
    initial_tms: &[[u16; 2]],
    primary_spans: &mut Vec<pvault_core::biophysics::TopologySpanDto>,
    afdb_spans: &[pvault_core::biophysics::TopologySpanDto],
    primary: crate::crop_3d::Tm3dTemplateTrack<'_>,
    rescued_spans_out: &mut Vec<[u16; 2]>,
) -> bool {
    let primary_tm_coords: Vec<Vec<[f32; 3]>> = primary_spans
        .iter()
        .map(|s| {
            collect_modeled_ca_atoms_in_span(primary, [s.span.start_1based(), s.span.end_1based()])
                .0
        })
        .collect();
    let mut dssp_cache = None;
    let mut added = false;
    for cand in afdb_spans {
        let cand_raw = [cand.span.start_1based(), cand.span.end_1based()];
        if initial_tms
            .iter()
            .any(|&init| raw_span_overlaps(cand_raw, init))
            || primary_spans
                .iter()
                .any(|p| raw_span_overlaps(cand_raw, [p.span.start_1based(), p.span.end_1based()]))
        {
            continue;
        }
        let (cand_coords, span_len, crosses_gap) =
            collect_modeled_ca_atoms_in_span(primary, cand_raw);
        let sparse_or_gapped = crosses_gap || cand_coords.len().saturating_mul(2) < span_len;
        let packs_against_bundle = !sparse_or_gapped
            && !primary_tracks_span_as_beta_sheet_majority(primary, cand_raw, &mut dssp_cache)
            && primary_tm_coords
                .iter()
                .any(|other| count_inter_helix_ca_contacts(&cand_coords, other, 144.0) >= 3);
        if sparse_or_gapped || packs_against_bundle {
            primary_spans.push(*cand);
            rescued_spans_out.push(cand_raw);
            added = true;
        }
    }
    if added {
        primary_spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    }
    added
}

fn corroborate_crop_tm_spans_with_spine_3d(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    has_signal_peptide: bool,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> (bool, Vec<[u16; 2]>) {
    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb_fallback =
        spine
            .core
            .afdb_disorder_track
            .as_ref()
            .map(|t| crate::crop_3d::Tm3dTemplateTrack {
                p3d_ctx: t.p3d.as_ref(),
                proj: &t.projection,
            });
    let initial_tms: Vec<[u16; 2]> = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .map(|s| [s.span.start_1based(), s.span.end_1based()])
        .collect();
    let mut outcome = crate::crop_3d::corroborate_tm_spans_with_3d(
        construct_slice.residues(),
        crop,
        has_signal_peptide,
        primary,
        afdb_fallback,
    );
    let mut rescued_spans: Vec<[u16; 2]> = outcome
        .tm_spans
        .iter()
        .map(|s| [s.span.start_1based(), s.span.end_1based()])
        .filter(|&raw| !initial_tms.iter().any(|&init| raw_span_overlaps(raw, init)))
        .collect();
    let mut merged_afdb = false;
    if let (Some(prim_track), Some(afdb_track)) = (primary, afdb_fallback)
        && outcome.tm_spans.len() >= 2
    {
        let outcome_afdb = crate::crop_3d::corroborate_tm_spans_with_3d(
            construct_slice.residues(),
            crop,
            has_signal_peptide,
            Some(afdb_track),
            None,
        );
        if outcome_afdb.rescued_multipass_count > 0 {
            merged_afdb = merge_afdb_rescued_spans_into_primary(
                &initial_tms,
                &mut outcome.tm_spans,
                &outcome_afdb.tm_spans,
                prim_track,
                &mut rescued_spans,
            );
        }
    }
    if !outcome.modified() && !merged_afdb {
        return (false, rescued_spans);
    }
    *crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: construct_slice,
        explicit_anchors: &spine.core.anchors,
        sp_override: effective_sp_override,
        intent,
        tm_override: TmSpanOverride::Corroborated3d(&outcome.tm_spans),
    });
    if let Some(track) = spine.disorder_track() {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            crop,
            construct_slice.len(),
            track,
            &spine.core.anchors,
            None,
        );
    }
    (true, rescued_spans)
}

fn span_ca_end_to_end_vec_and_sq(coords: &[[f32; 3]]) -> Option<([f32; 3], f32)> {
    let first = *coords.first()?;
    let last = *coords.last()?;
    let dx = last[0] - first[0];
    let dy = last[1] - first[1];
    let dz = last[2] - first[2];
    Some(([dx, dy, dz], dx * dx + dy * dy + dz * dz))
}

fn helix_axes_bilayer_aligned(v1: [f32; 3], sq1: f32, v2: [f32; 3], sq2: f32) -> bool {
    const MIN_ABS_COS: f32 = 0.45;
    if sq1 <= 0.0 || sq2 <= 0.0 {
        return false;
    }
    let dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    (dot * dot) >= (MIN_ABS_COS * MIN_ABS_COS) * sq1 * sq2
}

fn classify_tm_helix_3d_slab_evidence(
    tm_idx: usize,
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
    rescued_spans: &[[u16; 2]],
    spine: &PrecomputedChainSpine,
) -> pvault_core::biophysics::Tm3dSlabEvidence {
    use pvault_core::biophysics::Tm3dSlabEvidence;

    // White & Wimley (1999) / Hessa (2007): hydrocarbon bilayer core (~30 A); genuine spanning
    // TM helices (including proline-kinked GPCR TM7 >= 22 A) exceed 18.0 A end-to-end Ca span,
    // whereas folded globular/surface hairpin loops (< 16.0 A, e.g. CYP3A4 F-G loop ~11.9 A)
    // physically cannot traverse the lipid bilayer.
    const MIN_BILAYER_SPAN_SQ: f32 = 18.0 * 18.0;
    const MAX_NON_SPANNING_LOOP_SQ: f32 = 16.0 * 16.0;

    let raw = [
        tm_spans[tm_idx].span.start_1based(),
        tm_spans[tm_idx].span.end_1based(),
    ];
    if rescued_spans.iter().any(|&r| raw_span_overlaps(raw, r)) {
        return Tm3dSlabEvidence::CorroboratedByBundleSlab;
    }
    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb = spine
        .core
        .afdb_disorder_track
        .as_ref()
        .map(|t| crate::crop_3d::Tm3dTemplateTrack {
            p3d_ctx: t.p3d.as_ref(),
            proj: &t.projection,
        });
    for track in [primary, afdb].into_iter().flatten() {
        let (coords_i, len_i, crosses_gap_i) = collect_modeled_ca_atoms_in_span(track, raw);
        if coords_i.len().saturating_mul(10) < len_i.saturating_mul(7) {
            continue;
        }
        let Some((vec_i, sq_i)) = span_ca_end_to_end_vec_and_sq(&coords_i) else {
            continue;
        };
        if !crosses_gap_i && coords_i.len() >= 15 && sq_i < MAX_NON_SPANNING_LOOP_SQ {
            return Tm3dSlabEvidence::DisprovedSolubleNonSlab;
        }
        if tm_spans.len() < 2 || sq_i < MIN_BILAYER_SPAN_SQ {
            continue;
        }
        for (j, other) in tm_spans.iter().enumerate() {
            if j == tm_idx {
                continue;
            }
            // Isolated 2-helix pairs in soluble α-solenoids (e.g. Huntingtin HEAT repeats with
            // Hessa ΔG_app = +1.56 & -0.20 kcal/mol) pack antiparallel at ~28 Å without forming a
            // membrane bundle; require at least one genuinely hydrophobic helix (ΔG_app <= -0.50)
            // before stamping a 2-span-only pair as `CorroboratedByBundleSlab`.
            if tm_spans.len() == 2 && tm_spans[tm_idx].peak_score.max(other.peak_score) < 0.50 {
                continue;
            }
            let (coords_j, len_j, _) = collect_modeled_ca_atoms_in_span(
                track,
                [other.span.start_1based(), other.span.end_1based()],
            );
            if coords_j.len().saturating_mul(10) < len_j.saturating_mul(7) {
                continue;
            }
            let Some((vec_j, sq_j)) = span_ca_end_to_end_vec_and_sq(&coords_j) else {
                continue;
            };
            if sq_j >= MIN_BILAYER_SPAN_SQ
                && helix_axes_bilayer_aligned(vec_i, sq_i, vec_j, sq_j)
                && count_inter_helix_ca_contacts(&coords_i, &coords_j, 196.0) >= 3
            {
                return Tm3dSlabEvidence::CorroboratedByBundleSlab;
            }
        }
    }
    Tm3dSlabEvidence::Unmodeled
}

fn pdom_span_is_modeled_globular_3d(
    pdom_span: [u16; 2],
    tm_span: [u16; 2],
    spine: &PrecomputedChainSpine,
) -> bool {
    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb = spine
        .core
        .afdb_disorder_track
        .as_ref()
        .map(|t| crate::crop_3d::Tm3dTemplateTrack {
            p3d_ctx: t.p3d.as_ref(),
            proj: &t.projection,
        });
    let s0 = usize::from(pdom_span[0].saturating_sub(1));
    let e0 = usize::from(pdom_span[1]);
    let tm_s0 = usize::from(tm_span[0].saturating_sub(1));
    let tm_e0 = usize::from(tm_span[1]);
    let dom_len = e0.saturating_sub(s0).max(1);
    for track in [primary, afdb].into_iter().flatten() {
        let mut modeled = 0usize;
        let mut n_flank_modeled = 0usize;
        let mut c_flank_modeled = 0usize;
        for q0 in s0..e0 {
            if track.proj.construct_to_atom_usize(q0).is_some() {
                modeled += 1;
                if q0 < tm_s0 {
                    n_flank_modeled += 1;
                } else if q0 >= tm_e0 {
                    c_flank_modeled += 1;
                }
            }
        }
        if modeled >= 100
            && modeled.saturating_mul(10) >= dom_len.saturating_mul(7)
            && n_flank_modeled >= 15
            && c_flank_modeled >= 15
        {
            return true;
        }
    }
    false
}

fn tm_span_is_embedded_in_3d_globular_fold(
    tm_span: [u16; 2],
    all_tms: &[pvault_core::biophysics::TopologySpanDto],
    spine: &PrecomputedChainSpine,
) -> bool {
    const MIN_TOTAL_STRUCTURED_AA: usize = 200;
    const MIN_FLANK_STRUCTURED_AA: usize = 60;
    const JUXTAMEMBRANE_TIP_TRIM_AA: usize = 4;
    const MIN_CORE_TM_ATOMS: usize = 9;
    const NON_TM_CONTACT_DIST_SQ_A2: f32 = 8.0 * 8.0;
    const NON_TM_SEQ_EXCLUSION_AA: u16 = 8;
    const MIN_NON_TM_PACKING_CONTACTS: usize = 10;

    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb = spine
        .core
        .afdb_disorder_track
        .as_ref()
        .map(|t| crate::crop_3d::Tm3dTemplateTrack {
            p3d_ctx: t.p3d.as_ref(),
            proj: &t.projection,
        });
    let tm_s0 = usize::from(tm_span[0].saturating_sub(1));
    let tm_e0 = usize::from(tm_span[1]);
    for track in [primary, afdb].into_iter().flatten() {
        let (tm_coords, tm_len, _) = collect_modeled_ca_atoms_in_span(track, tm_span);
        if tm_coords.len() < JUXTAMEMBRANE_TIP_TRIM_AA * 2 + MIN_CORE_TM_ATOMS
            || tm_coords.len().saturating_mul(10) < tm_len.saturating_mul(7)
        {
            continue;
        }
        // Measure packing strictly against the mid-bilayer central core (trimming N/C tips) so
        // real single-pass 1-TM helices cannot accumulate contacts from juxtamembrane/ectodomain
        // interfaces or vacuum helix-end geometry.
        let core_tm_coords =
            &tm_coords[JUXTAMEMBRANE_TIP_TRIM_AA..(tm_coords.len() - JUXTAMEMBRANE_TIP_TRIM_AA)];
        let quality = track.p3d_ctx.quality_track();
        let exp_z = match quality {
            pvault_3d::PerResidue3dQuality::ExperimentalHalfBFactor(qs) => Some(
                pvault_3d::compute_experimental_bfactor_z_scores(qs, track.p3d_ctx.atoms0.len()),
            ),
            pvault_3d::PerResidue3dQuality::Unannotated
            | pvault_3d::PerResidue3dQuality::PredictedPlddt(_) => None,
        };
        let n_construct = track.proj.construct_to_atom.len();
        let mut total_structured = 0usize;
        let mut n_flank_structured = 0usize;
        let mut c_flank_structured = 0usize;
        let mut non_tm_contacts = 0usize;
        for q0 in 0..n_construct {
            let Some(a_idx) = track.proj.construct_to_atom_usize(q0) else {
                continue;
            };
            let Some(atom) = track.p3d_ctx.atoms0.get(a_idx) else {
                continue;
            };
            if !atom.ca.iter().all(|c| c.is_finite())
                || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
            {
                continue;
            }
            total_structured += 1;
            if q0 < tm_s0 {
                n_flank_structured += 1;
            } else if q0 >= tm_e0 {
                c_flank_structured += 1;
            }
            if non_tm_contacts >= MIN_NON_TM_PACKING_CONTACTS {
                continue;
            }
            let q1 = u16::try_from(q0 + 1).unwrap_or(u16::MAX);
            let near_any_tm = all_tms.iter().any(|t| {
                q1 >= t
                    .span
                    .start_1based()
                    .saturating_sub(NON_TM_SEQ_EXCLUSION_AA)
                    && q1 <= t.span.end_1based().saturating_add(NON_TM_SEQ_EXCLUSION_AA)
            });
            if !near_any_tm
                && core_tm_coords.iter().any(|&c| {
                    let dx = atom.ca[0] - c[0];
                    let dy = atom.ca[1] - c[1];
                    let dz = atom.ca[2] - c[2];
                    dx * dx + dy * dy + dz * dz <= NON_TM_CONTACT_DIST_SQ_A2
                })
            {
                non_tm_contacts += 1;
            }
        }
        if total_structured >= MIN_TOTAL_STRUCTURED_AA
            && n_flank_structured >= MIN_FLANK_STRUCTURED_AA
            && c_flank_structured >= MIN_FLANK_STRUCTURED_AA
            && non_tm_contacts >= MIN_NON_TM_PACKING_CONTACTS
        {
            return true;
        }
    }
    false
}

fn classify_tm_helix_domain_context(
    tm_span: [u16; 2],
    all_tms: &[pvault_core::biophysics::TopologySpanDto],
    slab_3d: pvault_core::biophysics::Tm3dSlabEvidence,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
) -> pvault_core::biophysics::TmHelixDomainContext {
    use pvault_core::biophysics::{Tm3dSlabEvidence, TmHelixDomainContext};

    if slab_3d == Tm3dSlabEvidence::CorroboratedByBundleSlab
        || pre_domak_pdom
            .family_summary
            .has_outer_membrane_beta_barrel()
    {
        return TmHelixDomainContext::None;
    }
    for dom in &pre_domak_pdom.spans {
        let [p_s, p_e] = dom.span;
        let p_len = p_e.saturating_sub(p_s).saturating_add(1);
        if p_len < 120 || tm_span[0] < p_s.saturating_add(25) || tm_span[1].saturating_add(25) > p_e
        {
            continue;
        }
        let strong_tms_in_pdom = all_tms
            .iter()
            .filter(|t| {
                let ts = t.span.start_1based();
                let te = t.span.end_1based();
                let dg = -t.peak_score;
                ts >= p_s && te <= p_e && dg <= -1.0
            })
            .count();
        if strong_tms_in_pdom < 2 {
            return if pdom_span_is_modeled_globular_3d(dom.span, tm_span, spine) {
                TmHelixDomainContext::InsidePfamAnd3dGlobular
            } else {
                TmHelixDomainContext::InsideGlobularPfam
            };
        }
    }
    // 3D-modeled soluble fold/solenoid context (e.g. Huntingtin HEAT repeats where Pfam ends 1 aa
    // before the buried hydrophobic helix, yet the continuous cryo-EM fold packs the helix against
    // >= 10 non-TM residues with >= 60 modeled flank residues on both sides).
    let strong_tms_on_chain = all_tms.iter().filter(|t| -t.peak_score <= -1.0).count();
    if strong_tms_on_chain < 2 && tm_span_is_embedded_in_3d_globular_fold(tm_span, all_tms, spine) {
        return TmHelixDomainContext::Inside3dGlobularFold;
    }
    TmHelixDomainContext::None
}

/// Prunes candidate TM helices carrying negative globular-domain or 3D-soluble disproof evidence
/// whose `fuse_single_tm_helix_posterior` classifies as `ConfidentNegative` (`p_tm <= 0.20`),
/// while preserving 1D Hessa Fig. 4 cooperative multi-pass helices (`domain_context == None`) and
/// 3D-rescued polar helices (`CorroboratedByBundleSlab`) (`CYP3A4 PF00067` fix).
fn filter_globular_false_tm_spans_bayesian(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    rescued_spans: &[[u16; 2]],
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> bool {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, Tm3dSlabEvidence, TmHelixDomainContext,
        TmHelixEvidenceInput, TmInsertionContext, fuse_single_tm_helix_posterior,
    };

    let tm_spans: Vec<pvault_core::biophysics::TopologySpanDto> = crop
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    if tm_spans.is_empty()
        || (pre_domak_pdom.spans.is_empty()
            && spine.pre_resolved_3d.is_none()
            && spine.core.afdb_disorder_track.is_none())
    {
        return false;
    }
    let slabs: Vec<Tm3dSlabEvidence> = (0..tm_spans.len())
        .map(|i| classify_tm_helix_3d_slab_evidence(i, &tm_spans, rescued_spans, spine))
        .collect();
    let domains: Vec<TmHelixDomainContext> = tm_spans
        .iter()
        .enumerate()
        .map(|(i, s)| {
            classify_tm_helix_domain_context(
                [s.span.start_1based(), s.span.end_1based()],
                &tm_spans,
                slabs[i],
                pre_domak_pdom,
                spine,
            )
        })
        .collect();
    let corroborated_or_strong = tm_spans
        .iter()
        .enumerate()
        .filter(|&(i, s)| {
            slabs[i] == Tm3dSlabEvidence::CorroboratedByBundleSlab
                || (domains[i] == TmHelixDomainContext::None && -s.peak_score <= -0.5)
        })
        .count();
    let insertion_context = if corroborated_or_strong >= 2 {
        TmInsertionContext::MultiPassCooperative
    } else {
        TmInsertionContext::Standalone
    };
    let mut kept: Vec<pvault_core::biophysics::TopologySpanDto> =
        Vec::with_capacity(tm_spans.len());
    for (i, &span) in tm_spans.iter().enumerate() {
        let has_negative_disproof = domains[i] != TmHelixDomainContext::None
            || slabs[i] == Tm3dSlabEvidence::DisprovedSolubleNonSlab;
        if has_negative_disproof && slabs[i] != Tm3dSlabEvidence::CorroboratedByBundleSlab {
            let post = fuse_single_tm_helix_posterior(
                TmHelixEvidenceInput {
                    hessa_dg_kcal: -span.peak_score,
                    domain_context: domains[i],
                    slab_3d: slabs[i],
                    insertion_context,
                },
                DecisionCostProfile::HighFpCostWarningOrCrop,
            );
            if post.tier == BayesianDecisionTier::ConfidentNegative {
                continue;
            }
        }
        kept.push(span);
    }
    if kept.len() == tm_spans.len() {
        return false;
    }
    // Hessa (2007) Fig. 4 cooperative-only helices (`peak_score < 0.0`, ΔG_app > 0 kcal/mol)
    // cannot stand alone once every primary hydrophobic TM anchor (`peak_score >= 0.0`) has been
    // pruned by 3D/Pfam globular disproof (e.g., Huntingtin HEAT repeat 284..302 at ΔG = +1.56).
    if kept.iter().all(|s| s.peak_score < 0.0) {
        kept.clear();
    }
    *crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: construct_slice,
        explicit_anchors: &spine.core.anchors,
        sp_override: effective_sp_override,
        intent,
        tm_override: TmSpanOverride::Corroborated3d(&kept),
    });
    if let Some(track) = spine.disorder_track() {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            crop,
            construct_slice.len(),
            track,
            &spine.core.anchors,
            None,
        );
    }
    true
}

fn collect_loop_kr_evidence_inputs(
    residues: &[Residue],
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
    sp_end0: usize,
) -> Vec<pvault_core::biophysics::LoopEvidenceInput> {
    use pvault_core::biophysics::LoopEvidenceInput;

    const KR_FLANK_WINDOW: usize = 15;
    let m = tm_spans.len();
    let mut loops = Vec::with_capacity(m + 1);
    for k in 0..=m {
        let seg_start0 = if k == 0 {
            sp_end0
        } else {
            usize::from(tm_spans[k - 1].span.end_1based()).min(residues.len())
        };
        let seg_end0 = if k == m {
            residues.len()
        } else {
            usize::from(tm_spans[k].span.start_1based().saturating_sub(1)).min(residues.len())
        };
        let loop_ev = if m == 0 || seg_end0 <= seg_start0 {
            LoopEvidenceInput::default()
        } else {
            let (kr, win_len) = if k == 0 {
                let w_s = seg_end0.saturating_sub(KR_FLANK_WINDOW).max(seg_start0);
                let kr_cnt = residues[w_s..seg_end0]
                    .iter()
                    .filter(|&&r| matches!(r, Residue::K | Residue::R))
                    .count();
                (kr_cnt, seg_end0 - w_s)
            } else if k == m {
                let w_e = seg_start0.saturating_add(KR_FLANK_WINDOW).min(seg_end0);
                let kr_cnt = residues[seg_start0..w_e]
                    .iter()
                    .filter(|&&r| matches!(r, Residue::K | Residue::R))
                    .count();
                (kr_cnt, w_e - seg_start0)
            } else {
                let left_e = seg_start0.saturating_add(KR_FLANK_WINDOW).min(seg_end0);
                let right_s = seg_end0.saturating_sub(KR_FLANK_WINDOW).max(left_e);
                let kr_cnt = residues[seg_start0..left_e]
                    .iter()
                    .chain(residues[right_s..seg_end0].iter())
                    .filter(|&&r| matches!(r, Residue::K | Residue::R))
                    .count();
                (kr_cnt, (left_e - seg_start0) + (seg_end0 - right_s))
            };
            LoopEvidenceInput {
                flanking_kr_count: u16::try_from(kr).unwrap_or(u16::MAX),
                flanking_window_len: u16::try_from(win_len).unwrap_or(u16::MAX),
            }
        };
        loops.push(loop_ev);
    }
    loops
}

/// Cohesive input descriptor for [`evaluate_chain_tm_loop_sidedness_posteriors`], keeping
/// expressed-frame SP evaluation strictly separate from cargo-frame TM/loop coordinates on
/// bifurcated fusion constructs (`INV-S2A-3`, `INV-W2A-THREE-PHASE-BIFURCATION-2`).
pub(super) struct ChainLoopSidednessInput<'a> {
    pub(super) cargo_slice: PolypeptideSlice<'a>,
    pub(super) expressed_slice: PolypeptideSlice<'a>,
    pub(super) topology_spans: &'a [pvault_core::biophysics::TopologySpanDto],
    pub(super) rescued_tm_spans: &'a [[u16; 2]],
    pub(super) resolved_sp: super::biology::ResolvedSignalPeptide,
    pub(super) expressed_sp_override: SignalPeptideOverride,
    pub(super) cargo_sp_end0: usize,
    pub(super) spine: &'a PrecomputedChainSpine,
}

fn resolve_loop_bp_sp_posterior(input: &ChainLoopSidednessInput<'_>) -> f32 {
    use pvault_core::biophysics::{
        CHOW_LOW_COST_INFO_POSITIVE_MIN, SignalPeptideProvenance,
        resolve_signal_peptide_posterior_residues,
    };

    let has_sp = input.resolved_sp.is_active();
    if input.resolved_sp.provenance() == Some(SignalPeptideProvenance::Curated) {
        return if has_sp { 1.0_f32 } else { 0.0_f32 };
    }
    if matches!(
        input.resolved_sp,
        super::biology::ResolvedSignalPeptide::SuppressedCytoplasmic { .. }
    ) {
        return 0.0_f32;
    }
    let (_, _, post) = resolve_signal_peptide_posterior_residues(
        input.expressed_slice,
        input.expressed_sp_override,
    );
    if has_sp {
        post.p_sp.max(0.80)
    } else if post.p_sp >= CHOW_LOW_COST_INFO_POSITIVE_MIN {
        // Predicted SP was explicitly retracted upstream (e.g. `.pdom`/disulfide clamp):
        // inject exact `0.0` rather than a residual `0.20` lumenal anchor bias.
        0.0_f32
    } else {
        post.p_sp.min(0.20)
    }
}

/// Evaluates exact log-domain 2-state Belief Propagation loop-sidedness posteriors and reconciles
/// `MembraneNTermTopology` on the retained TM topology spans (`INV-S2A-3`).
pub(super) fn evaluate_chain_tm_loop_sidedness_posteriors(
    input: &ChainLoopSidednessInput<'_>,
) -> (
    Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    pvault_core::biophysics::MembraneNTermTopology,
) {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, MembraneNTermTopology, TailAnchoredPrior,
        Tm3dSlabEvidence, TmHelixDomainContext, TmHelixEvidenceInput, TmInsertionContext,
        TmTopologyFusionInput, fuse_tm_helix_and_loop_sidedness,
    };

    let residues = input.cargo_slice.residues();
    let mut tm_spans: Vec<pvault_core::biophysics::TopologySpanDto> = input
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    tm_spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));

    let has_sp = input.resolved_sp.is_active();
    let sp_posterior = resolve_loop_bp_sp_posterior(input);

    let m = tm_spans.len();
    let insertion_context = if m >= 2 {
        TmInsertionContext::MultiPassCooperative
    } else {
        TmInsertionContext::Standalone
    };
    let helices: Vec<TmHelixEvidenceInput> = tm_spans
        .iter()
        .enumerate()
        .map(|(i, &span)| {
            // Retained TM helices MUST satisfy `l_tm >= 0.0` (`q >= 0.50`) so `propagate_flip_log_odds`
            // never inverts compartment parity across a retained helix: clamp `DisprovedSolubleNonSlab`
            // (`-2.20` nats) to neutral `Unmodeled` here after per-helix pruning has completed.
            let slab_3d = match classify_tm_helix_3d_slab_evidence(
                i,
                &tm_spans,
                input.rescued_tm_spans,
                input.spine,
            ) {
                Tm3dSlabEvidence::CorroboratedByBundleSlab => {
                    Tm3dSlabEvidence::CorroboratedByBundleSlab
                }
                Tm3dSlabEvidence::Unmodeled | Tm3dSlabEvidence::DisprovedSolubleNonSlab => {
                    Tm3dSlabEvidence::Unmodeled
                }
            };
            let raw_dg = -span.peak_score;
            let eff_dg = if slab_3d == Tm3dSlabEvidence::CorroboratedByBundleSlab {
                raw_dg.min(0.0)
            } else if insertion_context == TmInsertionContext::MultiPassCooperative {
                raw_dg.min(0.98)
            } else {
                raw_dg.min(0.0)
            };
            TmHelixEvidenceInput {
                hessa_dg_kcal: eff_dg,
                domain_context: TmHelixDomainContext::None,
                slab_3d,
                insertion_context,
            }
        })
        .collect();

    let sp_end0 = input.cargo_sp_end0.min(residues.len());
    let loops = collect_loop_kr_evidence_inputs(residues, &tm_spans, sp_end0);

    let tail_anchored_prior = if m == 1 && !has_sp {
        let n_flank_len = usize::from(tm_spans[0].span.start_1based().saturating_sub(1));
        let c_tail_len = residues
            .len()
            .saturating_sub(usize::from(tm_spans[0].span.end_1based()));
        if c_tail_len <= 30 && n_flank_len > c_tail_len && n_flank_len >= 30 {
            TailAnchoredPrior::TypeIvTailAnchor
        } else {
            TailAnchoredPrior::None
        }
    } else {
        TailAnchoredPrior::None
    };

    let fusion = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
        helices: &helices,
        loops: &loops,
        sp_posterior,
        tail_anchored_prior,
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let n_term_topo = if m == 0 {
        if has_sp
            || fusion
                .loops
                .first()
                .is_some_and(|l| l.tier == BayesianDecisionTier::ConfidentPositive)
        {
            MembraneNTermTopology::LumenalOrPeriplasmicOutside
        } else {
            MembraneNTermTopology::Indeterminate
        }
    } else {
        match fusion.loops.first().map(|l| l.tier) {
            Some(BayesianDecisionTier::ConfidentPositive) => {
                MembraneNTermTopology::LumenalOrPeriplasmicOutside
            }
            Some(BayesianDecisionTier::ConfidentNegative) => MembraneNTermTopology::CytosolicInside,
            _ => MembraneNTermTopology::Indeterminate,
        }
    };
    (fusion.loops, n_term_topo)
}

fn apply_3d_tm_corroboration_and_globular_filter(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
    bio: &mut BiophysicsSummaryDto,
) -> Vec<[u16; 2]> {
    let (corroborated_3d, rescued_spans) = corroborate_crop_tm_spans_with_spine_3d(
        construct_slice,
        intent,
        effective_sp_override,
        bio.has_signal_peptide,
        spine,
        crop,
    );
    let pruned_globular = filter_globular_false_tm_spans_bayesian(
        construct_slice,
        intent,
        effective_sp_override,
        pre_domak_pdom,
        &rescued_spans,
        spine,
        crop,
    );
    if !corroborated_3d
        && !pruned_globular
        && let Some(stored_tm) = spine.core.curated_stored_tm_helices
        && bio.has_signal_peptide
        && crop.signal_peptide_cleavage_pos.is_none()
    {
        bio.tm_helices = stored_tm;
    } else {
        let tm_count = crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
    }
    rescued_spans
}

pub(super) struct InitialCropTmSpec<'a> {
    pub(super) construct_slice: PolypeptideSlice<'a>,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) effective_sp_override: SignalPeptideOverride,
    pub(super) top_hit: Option<&'a TransitiveClusterHit>,
    pub(super) pre_domak_pdom: &'a crate::linkers_orthologs::PreDomakPdomResult,
    pub(super) compartment_hints: &'a [String],
    pub(super) spine: &'a PrecomputedChainSpine,
}

pub(super) struct InitialCropTmResolution {
    pub(super) crop: SolubleCoreCropDto,
    pub(super) pre_abstention_reason: Option<super::SolubleCropAbstentionReason>,
    pub(super) rescued_tm_spans: Vec<[u16; 2]>,
}

struct HomologTmRefuteSpec<'a> {
    residues: &'a [Residue],
    tm_spans: &'a [pvault_core::biophysics::TopologySpanDto],
    rescued_tm_spans: &'a [[u16; 2]],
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
    pub(super) fn resolve_initial_crop_and_tm_refutation(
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
        // INV-W0-2: when upstream `SuppressedCytoplasmic` overrides `spine.core.sp_override`,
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
        rescued_tm_spans: &[[u16; 2]],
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
        let mut eligible = Vec::with_capacity(spec.tm_spans.len());
        let mut eligible_count = 0usize;
        for (i, &span) in spec.tm_spans.iter().enumerate() {
            let tm_s = span.span.start_1based();
            let tm_e = span.span.end_1based();
            let is_internal = tm_s > 35 && usize::from(tm_e).saturating_add(15) < seq_len;
            let is_borderline = span.peak_score < 2.50;
            let is_covered = tm_span_covered_by_hit(span, spec.top_hit.query_span);
            let is_bundle_corroborated = classify_tm_helix_3d_slab_evidence(
                i,
                spec.tm_spans,
                spec.rescued_tm_spans,
                spec.spine,
            ) == Tm3dSlabEvidence::CorroboratedByBundleSlab;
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

/// Unconditionally unions quaternary interface masks, inter-chain disulfide masks, and
/// `has_shared_3d_co_complex` across EVERY member of every multi-copy equivalence class in
/// `partition` (`INV-SEAM-5`, `INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`, `RW-13`), aligning
/// heterotagged chains strictly in cargo coordinates (`eval_idx = cargo_offset_in_eval + met_delta + k`)
/// so identical-length classes preserve `Met1` symmetry while mixed 1-aa `Met1`-delta classes
/// propagate interface and disulfide masks without ±1 coordinate drift.
fn propagate_homotypic_partial_template_masks(
    prepared: &[PreparedChain],
    partition: &SequenceEquivalencePartition,
    spines: &mut [PrecomputedChainSpine],
) {
    for class in partition.classes() {
        let members: Vec<usize> = class
            .member_indices
            .iter()
            .copied()
            .filter(|&i| {
                i < spines.len()
                    && i < prepared.len()
                    && prepared[i].execution_mode.is_valid_protein()
            })
            .collect();
        if members.len() < 2 {
            continue;
        }
        if members.iter().any(|&m| spines[m].has_shared_3d_co_complex) {
            for &m in &members {
                spines[m].has_shared_3d_co_complex = true;
            }
        }
        let common_cargo_len = members
            .iter()
            .map(|&m| prepared[m].cargo_chain.residues.len())
            .min()
            .unwrap_or(0);
        if common_cargo_len == 0 {
            continue;
        }
        let mut union_mask = vec![false; common_cargo_len];
        let mut union_ss_mask = vec![false; common_cargo_len];
        let mut any_set = false;
        for &m in &members {
            let prep = &prepared[m];
            let met_delta = prep
                .cargo_chain
                .residues
                .len()
                .saturating_sub(common_cargo_len);
            let start0 = usize::from(prep.cargo_offset_in_eval).saturating_add(met_delta);
            let q_slice = spines[m].quaternary_interface_mask.as_bool_slice();
            if start0 < q_slice.len() {
                let end0 = start0.saturating_add(common_cargo_len).min(q_slice.len());
                for (dst, &src) in union_mask.iter_mut().zip(&q_slice[start0..end0]) {
                    if src {
                        *dst = true;
                        any_set = true;
                    }
                }
            }
            let ss_slice = spines[m].interchain_disulfide_mask.as_bool_slice();
            if start0 < ss_slice.len() {
                let end0 = start0.saturating_add(common_cargo_len).min(ss_slice.len());
                for (dst, &src) in union_ss_mask.iter_mut().zip(&ss_slice[start0..end0]) {
                    if src {
                        *dst = true;
                        any_set = true;
                    }
                }
            }
        }
        if !any_set {
            continue;
        }
        for &m in &members {
            let prep = &prepared[m];
            let met_delta = prep
                .cargo_chain
                .residues
                .len()
                .saturating_sub(common_cargo_len);
            let start0 = usize::from(prep.cargo_offset_in_eval).saturating_add(met_delta);
            let q_mut = spines[m].quaternary_interface_mask.as_bool_mut_slice();
            if start0 < q_mut.len() {
                let end0 = start0.saturating_add(common_cargo_len).min(q_mut.len());
                for (dst, &src) in q_mut[start0..end0].iter_mut().zip(&union_mask) {
                    if src {
                        *dst = true;
                    }
                }
            }
            let ss_mut = spines[m].interchain_disulfide_mask.as_bool_mut_slice();
            if start0 < ss_mut.len() {
                let end0 = start0.saturating_add(common_cargo_len).min(ss_mut.len());
                for (dst, &src) in ss_mut[start0..end0].iter_mut().zip(&union_ss_mask) {
                    if src {
                        *dst = true;
                    }
                }
            }
        }
    }
}

#[inline]
fn is_exact_identity_op(op: &RawAssemblyOp) -> bool {
    const IDENTITY_ROT: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    op.rot_3x3
        .iter()
        .zip(IDENTITY_ROT)
        .all(|(&a, b)| (a - b).abs() <= f32::EPSILON)
        && op.trans.iter().all(|&v| v.abs() <= f32::EPSILON)
}

fn resolve_precomputed_p3d_cid_and_meta(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pre: &PrecomputedCluster3d,
) -> Option<(P3dChainId, RawChainAssemblyMeta)> {
    let prim = pre.resolved_3d.primary_accession.as_deref()?;
    let cid = p3d
        .metadata()
        .lookup_accession(prim)
        .and_then(|sid| P3dChainId::new(sid.get()))?;
    let meta = p3d.chain_assembly_meta(cid)?;
    Some((cid, meta))
}

/// Canonical permutation-invariant pairwise expansion limits (`<= 64` pairs total, `INV-ASM-ENTRY-4`).
///
/// Orders `(len_i, cid_i)` vs. `(len_j, cid_j)` canonically so `[A, B]` and `[B, A]` FASTA
/// submissions evaluate the exact same `(op_i, op_j)` Cartesian subset.
#[inline]
fn canonical_pairwise_op_caps(
    len_i: usize,
    cid_i: P3dChainId,
    len_j: usize,
    cid_j: P3dChainId,
) -> (usize, usize) {
    const MAX_OUTER: usize = 8;
    const MAX_PAIR_BUDGET: usize = 64;
    if (len_i, cid_i) <= (len_j, cid_j) {
        let max_i = len_i.min(MAX_OUTER);
        let max_j = MAX_PAIR_BUDGET
            .checked_div(max_i)
            .map_or(0, |cap| len_j.min(cap));
        (max_i, max_j)
    } else {
        let max_j = len_j.min(MAX_OUTER);
        let max_i = MAX_PAIR_BUDGET
            .checked_div(max_j)
            .map_or(0, |cap| len_i.min(cap));
        (max_i, max_j)
    }
}

fn transform_ops_to_world_atoms<'a>(
    base_atoms: &'a [BackboneResidueAtoms],
    ops: &[RawAssemblyOp],
) -> Vec<Cow<'a, [BackboneResidueAtoms]>> {
    ops.iter()
        .map(|op| {
            if is_exact_identity_op(op) {
                Cow::Borrowed(base_atoms)
            } else {
                Cow::Owned(transform_backbone_atoms(base_atoms, op))
            }
        })
        .collect()
}

fn project_shared_entry_pairwise_interfaces(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    entry_id: u32,
    cid_i: P3dChainId,
    cid_j: P3dChainId,
    chain_i: &mut InterfaceChainProjection<'_>,
    chain_j: &mut InterfaceChainProjection<'_>,
) -> bool {
    let entry_ops = p3d.assembly_ops_for_entry(entry_id);
    let mut ops_i: Vec<RawAssemblyOp> = Vec::new();
    let mut ops_j: Vec<RawAssemblyOp> = Vec::new();
    for &op in entry_ops {
        if (op.flags & ASM_OP_BIOMT_ASSEMBLY1) == 0 || !op.is_valid_proper_se3() {
            continue;
        }
        if op.source_chain_id == cid_i.get() {
            ops_i.push(op);
        } else if op.source_chain_id == cid_j.get() {
            ops_j.push(op);
        }
    }
    if ops_i.is_empty() || ops_j.is_empty() {
        return false;
    }
    let (max_i, max_j) = canonical_pairwise_op_caps(ops_i.len(), cid_i, ops_j.len(), cid_j);
    let world_i = transform_ops_to_world_atoms(chain_i.atoms, &ops_i[..max_i]);
    let world_j = transform_ops_to_world_atoms(chain_j.atoms, &ops_j[..max_j]);
    for atoms_i in &world_i {
        for atoms_j in &world_j {
            let _ = project_interchain_3d_contact_pair(
                &mut InterfaceChainProjection {
                    atoms: atoms_i.as_ref(),
                    p3d_ctx: chain_i.p3d_ctx,
                    construct_residues: chain_i.construct_residues,
                    projection: chain_i.projection,
                    mask: chain_i.mask,
                    disulfide_mask: chain_i.disulfide_mask,
                },
                &mut InterfaceChainProjection {
                    atoms: atoms_j.as_ref(),
                    p3d_ctx: chain_j.p3d_ctx,
                    construct_residues: chain_j.construct_residues,
                    projection: chain_j.projection,
                    mask: chain_j.mask,
                    disulfide_mask: chain_j.disulfide_mask,
                },
            );
        }
    }
    true
}

fn mark_pairwise_interchain_3d_interfaces(
    prepared: &[PreparedChain],
    spines: &mut [PrecomputedChainSpine],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) {
    for i in 0..spines.len() {
        for j in (i + 1)..spines.len() {
            let (left, right) = spines.split_at_mut(j);
            let sp_i = &mut left[i];
            let sp_j = &mut right[0];
            let (Some(p3d_i), Some(p3d_j), Some(proj_i), Some(proj_j)) = (
                sp_i.pre_resolved_3d.as_ref(),
                sp_j.pre_resolved_3d.as_ref(),
                sp_i.core.projection.as_ref(),
                sp_j.core.projection.as_ref(),
            ) else {
                continue;
            };
            let (Some((stem_i, chain_i)), Some((stem_j, chain_j))) = (
                p3d_i.pdb_entry_and_chain_id(),
                p3d_j.pdb_entry_and_chain_id(),
            ) else {
                continue;
            };
            if stem_i != stem_j || chain_i == chain_j {
                continue;
            }
            let mut iface_i = InterfaceChainProjection {
                atoms: &p3d_i.atoms0,
                p3d_ctx: p3d_i.as_ref(),
                construct_residues: &prepared[i].eval_chain.residues,
                projection: proj_i,
                mask: &mut sp_i.quaternary_interface_mask,
                disulfide_mask: &mut sp_i.interchain_disulfide_mask,
            };
            let mut iface_j = InterfaceChainProjection {
                atoms: &p3d_j.atoms0,
                p3d_ctx: p3d_j.as_ref(),
                construct_residues: &prepared[j].eval_chain.residues,
                projection: proj_j,
                mask: &mut sp_j.quaternary_interface_mask,
                disulfide_mask: &mut sp_j.interchain_disulfide_mask,
            };
            if let Some(p3d) = p3d_opt
                && let (Some((cid_i, meta_i)), Some((cid_j, meta_j))) = (
                    resolve_precomputed_p3d_cid_and_meta(p3d, p3d_i),
                    resolve_precomputed_p3d_cid_and_meta(p3d, p3d_j),
                )
                && (meta_i.has_assembly1_meta() || meta_j.has_assembly1_meta())
            {
                if !meta_i.in_assembly1() || !meta_j.in_assembly1() {
                    continue;
                }
                let eid_i = p3d.assembly_entry_id(cid_i);
                let eid_j = p3d.assembly_entry_id(cid_j);
                if let (Some(ei), Some(ej)) = (eid_i, eid_j)
                    && ei == ej
                    && project_shared_entry_pairwise_interfaces(
                        p3d,
                        ei,
                        cid_i,
                        cid_j,
                        &mut iface_i,
                        &mut iface_j,
                    )
                {
                    sp_i.has_shared_3d_co_complex = true;
                    sp_j.has_shared_3d_co_complex = true;
                    continue;
                }
                if !meta_i.ops_truncated()
                    && !meta_j.ops_truncated()
                    && (eid_i.is_some()
                        || eid_j.is_some()
                        || meta_i.assembly1_total_chains <= 1
                        || meta_j.assembly1_total_chains <= 1)
                {
                    continue;
                }
            }
            sp_i.has_shared_3d_co_complex = true;
            sp_j.has_shared_3d_co_complex = true;
            let _ = project_interchain_3d_contact_pair(&mut iface_i, &mut iface_j);
        }
    }
}

#[cfg(test)]
mod commit6_bayesian_tm_tests {
    use super::*;
    use crate::linkers_orthologs::{LabeledDomainSpan, PreDomakPdomResult};
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, Tm3dSlabEvidence, TmHelixDomainContext,
        TmHelixEvidenceInput, TmInsertionContext, TopologySpanDto, fuse_single_tm_helix_posterior,
    };

    fn mk_tm(start: u16, end: u16, peak_score: f32) -> TopologySpanDto {
        TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: pvault_core::types::ConstructSpan1::from_raw_1based(start, end)
                .expect("valid span"),
            peak_score,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }
    }

    #[test]
    fn bilayer_span_geometry_distinguishes_tm_helix_from_surface_hairpin() {
        // Straight 28.5 A TM helix along Z vs 11.5 A folded surface U-turn loop (CYP3A4 F-G loop)
        let straight_tm = [[0.0_f32, 0.0, 0.0], [0.0, 0.0, 14.25], [0.0, 0.0, 28.5]];
        let antiparallel_tm = [[8.0_f32, 0.0, 28.0], [8.0, 0.0, 14.0], [8.0, 0.0, 0.0]];
        let surface_loop = [[0.0_f32, 0.0, 0.0], [6.0, 4.0, 8.0], [11.5, 0.0, 0.0]];

        let (v1, sq1) = span_ca_end_to_end_vec_and_sq(&straight_tm).expect("v1");
        let (v2, sq2) = span_ca_end_to_end_vec_and_sq(&antiparallel_tm).expect("v2");
        let (_v3, sq3) = span_ca_end_to_end_vec_and_sq(&surface_loop).expect("v3");

        assert!(sq1 >= 18.0 * 18.0);
        assert!(sq2 >= 18.0 * 18.0);
        assert!(sq3 < 16.0 * 16.0);
        assert!(helix_axes_bilayer_aligned(v1, sq1, v2, sq2));
    }

    #[test]
    fn cyp3a4_marginal_internal_helix_inside_pf00067_pruned_while_n_anchor_and_gpcr_preserved() {
        let pdom_cyp = PreDomakPdomResult {
            spans: vec![LabeledDomainSpan {
                span: [38, 493],
                family_name: Some("PF00067".to_owned()),
            }],
            sea_spans: Vec::new(),
            cofactors: Vec::new(),
            family_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        };
        let cyp_tms = [mk_tm(7, 27, 2.11), mk_tm(219, 241, -0.48)];
        let empty_spine = PrecomputedChainSpine::empty_short_circuit(503);

        let ctx_n_anchor = classify_tm_helix_domain_context(
            [7, 27],
            &cyp_tms,
            Tm3dSlabEvidence::Unmodeled,
            &pdom_cyp,
            &empty_spine,
        );
        let ctx_internal = classify_tm_helix_domain_context(
            [219, 241],
            &cyp_tms,
            Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            &pdom_cyp,
            &empty_spine,
        );
        assert_eq!(ctx_n_anchor, TmHelixDomainContext::None);
        assert_eq!(ctx_internal, TmHelixDomainContext::InsideGlobularPfam);

        let post_internal = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: 0.48,
                domain_context: ctx_internal,
                slab_3d: Tm3dSlabEvidence::DisprovedSolubleNonSlab,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_eq!(post_internal.tier, BayesianDecisionTier::ConfidentNegative);

        // Multi-pass 7TM GPCR Pfam (`PF00001` with >=2 strong TMs inside) MUST NOT be labeled globular
        let pdom_gpcr = PreDomakPdomResult {
            spans: vec![LabeledDomainSpan {
                span: [35, 340],
                family_name: Some("PF00001".to_owned()),
            }],
            sea_spans: Vec::new(),
            cofactors: Vec::new(),
            family_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        };
        let gpcr_tms = [
            mk_tm(39, 61, 1.80),
            mk_tm(70, 92, 1.50),
            mk_tm(108, 129, 1.40),
            mk_tm(307, 328, -4.01),
        ];
        let ctx_gpcr = classify_tm_helix_domain_context(
            [307, 328],
            &gpcr_tms,
            Tm3dSlabEvidence::Unmodeled,
            &pdom_gpcr,
            &empty_spine,
        );
        assert_eq!(ctx_gpcr, TmHelixDomainContext::None);
    }

    #[test]
    fn loop_kr_windows_extract_15aa_flanks_for_positive_inside_bp() {
        let mut seq = vec![Residue::A; 120];
        // Cytosolic-like K/R enrichment flanking TM1 on the C-side (aa 61..75)
        for slot in &mut seq[60..70] {
            *slot = Residue::K;
        }
        let tms = [mk_tm(40, 60, 2.0)];
        let loops = collect_loop_kr_evidence_inputs(&seq, &tms, 0);
        assert_eq!(loops.len(), 2);
        assert_eq!(loops[0].flanking_kr_count, 0);
        assert_eq!(loops[0].flanking_window_len, 15);
        assert_eq!(loops[1].flanking_kr_count, 10);
        assert_eq!(loops[1].flanking_window_len, 15);
    }

    #[test]
    fn loop_sidedness_bp_rescues_polar_tm7_and_avoids_suppressed_sp_lumenal_bias() {
        use super::super::biology::ResolvedSignalPeptide;
        use pvault_core::biophysics::{MembraneNTermTopology, SignalPeptideProvenance};

        // 7-TM GPCR with polar 3D-rescued TM7 (`peak_score = -4.01`, `dg = +4.01`): passing
        // `rescued_tm_spans = &[[307, 328]]` promotes TM7 to `CorroboratedByBundleSlab` so
        // loop-7 flips cleanly to cytosolic (`p_lumenal < 0.20`) instead of attenuating to 0.50.
        let mut gpcr = vec![Residue::A; 380];
        // Positive-inside K/R enrichment on intracellular loops 2, 4, 6 (cytosolic)
        for &(s, e) in &[(62usize, 69usize), (130, 145), (225, 250), (330, 342)] {
            for slot in &mut gpcr[s..e] {
                *slot = Residue::K;
            }
        }
        let gpcr_tms = [
            mk_tm(39, 61, 1.80),
            mk_tm(70, 92, 1.50),
            mk_tm(108, 129, 1.40),
            mk_tm(149, 167, 0.80),
            mk_tm(205, 223, 0.90),
            mk_tm(271, 292, 1.10),
            mk_tm(307, 328, -4.01),
        ];
        let empty_spine = PrecomputedChainSpine::empty_short_circuit(gpcr.len());
        let (loops, n_topo) =
            evaluate_chain_tm_loop_sidedness_posteriors(&ChainLoopSidednessInput {
                cargo_slice: PolypeptideSlice::full_length(&gpcr),
                expressed_slice: PolypeptideSlice::full_length(&gpcr),
                topology_spans: &gpcr_tms,
                rescued_tm_spans: &[[307, 328]],
                resolved_sp: ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted),
                expressed_sp_override: SignalPeptideOverride::Predicted,
                cargo_sp_end0: 0,
                spine: &empty_spine,
            });
        assert_eq!(n_topo, MembraneNTermTopology::LumenalOrPeriplasmicOutside);
        assert_eq!(loops.len(), 8);
        assert_eq!(loops[0].tier, BayesianDecisionTier::ConfidentPositive);
        assert_eq!(loops[7].tier, BayesianDecisionTier::ConfidentNegative);

        // SuppressedCytoplasmic SP with 0 TMs must inject exact `sp_posterior = 0.0` (not `0.20`)
        let igk_like: Vec<Residue> =
            "METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN"
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("res"))
                .collect();
        let sp_spine = PrecomputedChainSpine::empty_short_circuit(igk_like.len());
        let (suppressed_loops, suppressed_topo) =
            evaluate_chain_tm_loop_sidedness_posteriors(&ChainLoopSidednessInput {
                cargo_slice: PolypeptideSlice::full_length(&igk_like),
                expressed_slice: PolypeptideSlice::full_length(&igk_like),
                topology_spans: &[],
                rescued_tm_spans: &[],
                resolved_sp: ResolvedSignalPeptide::SuppressedCytoplasmic {
                    raw_cleavage_pos: pvault_core::types::ConstructPos1::new(21).expect("pos"),
                },
                expressed_sp_override: SignalPeptideOverride::Predicted,
                cargo_sp_end0: 0,
                spine: &sp_spine,
            });
        assert_eq!(suppressed_topo, MembraneNTermTopology::Indeterminate);
        assert_eq!(suppressed_loops.len(), 1);
        assert!(
            suppressed_loops[0].p_lumenal < 0.01,
            "SuppressedCytoplasmic SP must inject sp_posterior=0.0, got {}",
            suppressed_loops[0].p_lumenal
        );
    }

    #[test]
    fn polymer_gap_run_boundary_semantics_avoid_leading_fp_and_catch_trailing_break() {
        // Per `raw_p3d/mod.rs`, `PolymerGapRun::atom_idx` is the 0-based atom immediately
        // AFTER the break (between `atom_idx - 1` and `atom_idx`).
        let leading_gap = [pvault_3d::PolymerGapRun {
            atom_idx: 10,
            missing_residues: 5,
        }];
        // Span covering modeled atoms 10..=20: gap immediately BEFORE atom 10 must NOT cross span
        for a in 11..=20 {
            assert!(!span_transition_crosses_gap(a - 1, a, &leading_gap));
        }
        // Gap immediately BEFORE final atom 20 (`atom_idx == 20`) MUST be detected at (19 -> 20)
        let trailing_gap = [pvault_3d::PolymerGapRun {
            atom_idx: 20,
            missing_residues: 4,
        }];
        assert!(!span_transition_crosses_gap(18, 19, &trailing_gap));
        assert!(span_transition_crosses_gap(19, 20, &trailing_gap));
    }
}
