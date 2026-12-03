//! 4-Layer 3D/MSA Deterministic Soluble Core Auto-Cropper (`RM-116` Wave 6).
//!
//! Replaces blind 1D `LowComplexityIdr` tail cutting with a conservative 4-layer gate:
//! 1. **Abstention Gate**: Requires `.p3d` per-residue confidence/B-factor coverage over candidate
//!    terminal overhangs (`< 10` unmodeled overhang residues and `>= 70%` low-confidence/mobile
//!    excised overhang), distinguishing modeled floating spaghetti from partial crystal templates.
//! 2. **Conservative Anchor Mask (`is_anchored[0..L]`)**: Union of `>= 4`-residue globular
//!    structured runs, long-range 3D tertiary contacts ($d_{C_\alpha} < 8.0\text{ \AA}$,
//!    $|i - j| \ge 12$), corroborated 3D metal/disulfide/cofactor shells, `CoiledCoil` spans,
//!    non-exempt `quaternary_interface_mask`, and `neff >= 30.0` MSA conserved islands.
//! 3. **Minimum Trim & Loop Cushion**: Requires `>= 15 aa` removed per trimmed terminus while
//!    preserving a `6 aa` (`[4..=8]` clamped) unstructured loop cushion outside `[first_anchor..=last_anchor]`.
//! 4. **Micro-Snap (`±3 aa` within loop cushion)**: Minimizes Varshavsky N-degrons, `Pro` at
//!    `P1'`/`P2'`, and hydrophobic/reactive-Cys C-terminal plugs, recording excised terminal
//!    signaling motifs in `SolubleCoreCropDto::removed_functional_motifs`.

use super::chain_eval::holo_propagate::VettedCofactorContactsBuf;
use super::chain_eval::outcomes::{
    CropAbstentionKind, CropAbstentionReason, CropDecision, CropReason,
};
use super::chain_eval::{ChainTopologyClass, PrecomputedChainSpine, TaxonomicKingdom};
use super::domak_3d::{Domak3dInput, DsspSource, template_crop_induces_domain_truncation};
use super::linkers_orthologs::LabeledDomainSpan;
use super::projection::AtomConstructProjection;
use super::structural_model::{AdmittedDomainTemplate, DomainResidueMap};
use pvault_3d::math::{dist_sq, sym3x3_eigenvalues_desc};
use pvault_3d::{
    MembraneSlabClass, MembraneSlabInput, MembraneSlabResult, PerResidue3dQuality,
    detect_membrane_slab,
};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, CleavageMatureProfileDto, ConstructCompartmentIntent, CoreAnchorKind,
    DisorderSpanProvenance, ExpressionHost, IDR_UNION_GAP_BRIDGE_RESIDUES, MembraneNTermTopology,
    NDegronStabilityTier, ProtectedCoreAnchor, RemovedFunctionalMotifDto, SolubleCoreCropDto,
    TopologySpanDto, TopologySpanKind, anchors_bisected_by_crop_with_topology,
    best_hessa_window_dg_kcal_overlapping, classify_ecoli_exposed_n_terminus,
    classify_eukaryotic_exposed_n_terminus, evaluate_membrane_n_term_topology_evidence,
};
use pvault_core::prosite::ExcisedFunctionalMotifId;
use pvault_core::types::{
    CentroidCol0, ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue, SecondaryStructure,
    canonicalize_polymer_gap_runs,
};
use pvault_query::reader::CladeConservationProfile;
use std::borrow::Cow;

const MIN_TRIM_PER_TERMINUS_AA: u16 = 15;
const MIN_FOLDED_CORE_AA: usize = 30;
const MIN_CLAMPED_PREDICTED_SP_LEN: u16 = 15;
const MIN_MULTIPASS_SOLUBLE_FRAGMENT_FOLDED_AA: usize = 60;
const MAX_MULTIPASS_SOLUBLE_FRAGMENT_HYDRO_19: f32 = 1.6;
const NOMINAL_LOOP_CUSHION_AA: u16 = 6;
const MIN_LOOP_CUSHION_AA: u16 = 4;
const MAX_LOOP_CUSHION_AA: u16 = 8;
const MICRO_SNAP_RADIUS_AA: u16 = 3;
const MAX_UNMODELED_OVERHANG_AA: usize = 10;
const TERMINAL_IDR_BOUNDARY_MARGIN_AA: u16 = 10;
const MIN_MSA_ANCHOR_NEFF: f32 = 30.0;

/// Packed 1-byte per-residue 3D structural/disorder bitflags consolidating the 6 parallel
/// `Vec<bool>` masks previously allocated in [`PreparedCrop3dSurface`] (`INV-AUDIT-STAGE-SSOT-6`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct Residue3dFlags(u8);

const _: () = assert!(core::mem::size_of::<Residue3dFlags>() == 1);

impl Residue3dFlags {
    const DISORDER_MODELED: u8 = 1 << 0;
    const ANY_TRACK_MODELED: u8 = 1 << 1;
    const MOBILE_3D: u8 = 1 << 2;
    const FOLDED_3D: u8 = 1 << 3;
    const STRUCTURED_3D: u8 = 1 << 4;
    const CONFIRMED_DISORDER: u8 = 1 << 5;
    const COFACTOR_POCKET: u8 = 1 << 6;

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }
}

#[inline]
fn has_native_sp_at_pos1(crop: &SolubleCoreCropDto, span: ConstructSpan1) -> bool {
    let Some(sp_end) = crop.signal_peptide_cleavage_pos else {
        return false;
    };
    let sp_starts_at_1 = crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide)
        .is_none_or(|s| s.span.start_1based() == 1);
    sp_starts_at_1 && span.start_1based() == sp_end.get().saturating_add(1)
}

fn longest_terminal_idr_span(
    crop: &SolubleCoreCropDto,
    active_bio_window: Option<ConstructSpan1>,
) -> Option<ConstructSpan1> {
    let fallback_win = crop.recommended_span.and_then(|rec| {
        let mut s = rec.start_1based();
        let e = rec.end_1based();
        if let Some(sp) = crop.signal_peptide_cleavage_pos {
            let post_sp = sp.get().saturating_add(1);
            if post_sp > s && post_sp <= e {
                s = post_sp;
            }
        }
        ConstructSpan1::from_raw_1based(s, e)
    });
    let win = active_bio_window.or(fallback_win)?;
    crop.contiguous_idr_union_spans()
        .into_iter()
        .filter(|idr| {
            if idr.end_1based() < win.start_1based() || idr.start_1based() > win.end_1based() {
                return false;
            }
            let s = idr.start_1based().max(win.start_1based());
            let e = idr.end_1based().min(win.end_1based());
            s <= win
                .start_1based()
                .saturating_add(TERMINAL_IDR_BOUNDARY_MARGIN_AA)
                || e.saturating_add(TERMINAL_IDR_BOUNDARY_MARGIN_AA) >= win.end_1based()
        })
        .max_by_key(|s| (s.len(), core::cmp::Reverse(s.start())))
}

/// Single-source-of-truth intent-aware [`CropDecision`] resolver shared by `crop_3d`,
/// `diagnostics/`, and `variants.rs` (`INV-W4B-CROP-INTENT-1`).
///
/// - Under `Secreted` or `Membrane` intent, a native residue-1 `SignalPeptideOnly` trim resolves
///   to [`CropDecision::NotNeeded`] so required secretory/membrane leaders are never stripped.
/// - Under `Secreted` or `Membrane` intent with a native residue-1 SP plus C-terminal TM/IDR
///   truncation, sets `preserve_native_sp_in_variant = true` so cloneable variants retain `1..=end`.
/// - Under `Membrane` intent, allows `emit_variant = true` even when `crop` retains intact TM
///   helices (e.g., disordered terminal tail crops on 7-TM GPCRs like `ADRB2`).
/// - Under `Abstained`, attaches strictly the longest terminal IDR span relative to
///   `active_bio_window` (never an internal linker span).
#[must_use]
pub(crate) fn resolve_intent_crop_decision(
    crop: &SolubleCoreCropDto,
    intent: ConstructCompartmentIntent,
    abstention: Option<(CropAbstentionKind, &str)>,
    active_bio_window: Option<ConstructSpan1>,
) -> CropDecision {
    if let Some((kind, reason)) = abstention {
        let terminal_span = longest_terminal_idr_span(crop, active_bio_window);
        return CropDecision::abstained(CropAbstentionReason::new(kind, reason, terminal_span));
    }
    match CropDecision::from_crop_dto(crop, None) {
        CropDecision::Recommended { span, reason, .. } => {
            let native_sp = has_native_sp_at_pos1(crop, span);
            let preserves_leader_intent = matches!(
                intent,
                ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
            );
            if preserves_leader_intent && reason == CropReason::SignalPeptideOnly && native_sp {
                return CropDecision::NotNeeded;
            }
            let emit_variant = intent == ConstructCompartmentIntent::Membrane
                || !crop.contains_transmembrane_helix();
            CropDecision::Recommended {
                span,
                reason,
                preserve_native_sp_in_variant: preserves_leader_intent && native_sp,
                emit_variant,
            }
        }
        other => other,
    }
}

/// Returns the cloneable 1-based variant/action span for a [`CropDecision::Recommended`]:
/// `1..=span.end_1based()` when `preserve_native_sp_in_variant` is `true`, otherwise `span`.
#[inline]
#[must_use]
pub(crate) fn crop_decision_variant_span(decision: &CropDecision) -> Option<ConstructSpan1> {
    match *decision {
        CropDecision::Recommended {
            span,
            preserve_native_sp_in_variant,
            emit_variant: true,
            ..
        } => {
            if preserve_native_sp_in_variant {
                ConstructSpan1::from_raw_1based(1, span.end_1based())
            } else {
                Some(span)
            }
        }
        CropDecision::NotNeeded
        | CropDecision::Abstained { .. }
        | CropDecision::Recommended {
            emit_variant: false,
            ..
        } => None,
    }
}

#[inline]
fn has_effective_crop(crop: &SolubleCoreCropDto, intent: ConstructCompartmentIntent) -> bool {
    matches!(
        resolve_intent_crop_decision(crop, intent, None, None),
        CropDecision::Recommended { .. }
    )
}

fn reset_sp_only_non_crop_for_secretory_intent(crop: &mut SolubleCoreCropDto, seq_len_u16: u16) {
    crop.crop_applied = false;
    crop.recommended_span = ConstructSpan1::from_raw_1based(1, seq_len_u16);
    crop.trimmed_n_term_residues = 0;
    crop.trimmed_c_term_residues = 0;
    crop.rationale
        .retain(|r| !r.starts_with(pvault_core::biophysics::SP_TRIM_RATIONALE_PREFIX));
    crop.removed_functional_motifs.clear();
}
const MSA_ISLAND_WINDOW: usize = 5;
const MIN_MSA_ISLAND_OCCUPANCY: f32 = 0.70;
const MAX_MSA_ISLAND_ENTROPY_BITS: f32 = 1.20;

/// Single-authority outcome of clamping a **predicted** (`SignalPeptideProvenance::Predicted`)
/// N-terminal signal peptide against `.pdom` domain starts and 3D structural disulfide bridges
/// (`von Heijne 1986`, `Teufel 2022`, `INV-W1B-SP-CLAMP-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PredictedSpClampOutcome {
    Unchanged,
    Clamped {
        raw_cleavage_pos: ConstructPos1,
        new_cleavage_pos: ConstructPos1,
    },
    RetractedBelowMinLength {
        raw_cleavage_pos: ConstructPos1,
    },
}

/// Computes the domain- and 3D-disulfide-safe clamp outcome for a predicted N-terminal SP
/// cleavage position (`INV-W1B-SP-CLAMP-1`).
///
/// Uses saturating subtraction over every proper `.pdom` domain start (`start - 1`, skipping only
/// whole-sequence `[1..=seq_len]` full-precursor envelopes such as `Q14118/1-895` Stockholm records
/// that encompass both leader and mature chain, while unconditionally clamping every sub-domain
/// including N-terminal `[1..=end]` where `end < seq_len`) and every 3D `DisulfideBridge` anchor
/// (`core_start_pos - 3`, leaving `>= 2` mature residues before the disulfide Cys), retracting
/// the predicted SP when `max_sp_end < 15`.
#[must_use]
pub(crate) fn evaluate_predicted_sp_clamp(
    raw_cleavage_pos: ConstructPos1,
    seq_len: u16,
    pdom_spans: &[LabeledDomainSpan],
    anchors: &[ProtectedCoreAnchor],
) -> PredictedSpClampOutcome {
    let raw_end = raw_cleavage_pos.get();
    let mut max_sp_end = u16::MAX;
    for dom in pdom_spans {
        if dom.span.start_1based() == 1 && dom.span.end_1based() >= seq_len {
            continue;
        }
        max_sp_end = max_sp_end.min(dom.span.start_1based().saturating_sub(1));
    }
    for anchor in anchors {
        if anchor.kind == CoreAnchorKind::DisulfideBridge {
            max_sp_end = max_sp_end.min(anchor.core_start_pos().saturating_sub(3));
        }
    }
    if raw_end <= max_sp_end {
        return PredictedSpClampOutcome::Unchanged;
    }
    if max_sp_end < MIN_CLAMPED_PREDICTED_SP_LEN {
        return PredictedSpClampOutcome::RetractedBelowMinLength { raw_cleavage_pos };
    }
    match ConstructPos1::new(max_sp_end) {
        Some(new_cleavage_pos) => PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos,
            new_cleavage_pos,
        },
        None => PredictedSpClampOutcome::RetractedBelowMinLength { raw_cleavage_pos },
    }
}

/// Reconciles `base_crop` in-place after clamping a predicted N-terminal SP (`INV-W1B-SP-CLAMP-1`),
/// rebasing SP-driven `recommended_span` starts (including Type-I ectodomain crops) to
/// `new_cleavage_pos + 1` so domain and disulfide boundaries remain intact.
pub(crate) fn apply_predicted_sp_clamp_to_crop(
    crop: &mut SolubleCoreCropDto,
    clamp: PredictedSpClampOutcome,
    construct_slice: PolypeptideSlice<'_>,
) {
    let seq_len_u16 = u16::try_from(construct_slice.len()).unwrap_or(u16::MAX);
    if seq_len_u16 == 0 {
        return;
    }
    match clamp {
        PredictedSpClampOutcome::Unchanged => {}
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos,
            new_cleavage_pos,
        } => {
            let raw_end = raw_cleavage_pos.get();
            let new_end = new_cleavage_pos.get();
            crop.signal_peptide_cleavage_pos = Some(new_cleavage_pos);
            for sp in &mut crop.topology_spans {
                if sp.kind == TopologySpanKind::SignalPeptide
                    && sp.span.start_1based() == 1
                    && let Some(clamped_sp) = ConstructSpan1::from_raw_1based(1, new_end)
                {
                    sp.span = clamped_sp;
                    sp.peak_score = f32::from(new_end);
                }
            }
            if let Some(rec) = crop.recommended_span
                && rec.start_1based() == raw_end.saturating_add(1)
                && let Some(rebased) =
                    ConstructSpan1::from_raw_1based(new_end.saturating_add(1), rec.end_1based())
            {
                crop.recommended_span = Some(rebased);
                crop.trimmed_n_term_residues = rebased.start_1based().saturating_sub(1);
                crop.trimmed_c_term_residues = seq_len_u16.saturating_sub(rebased.end_1based());
                crop.crop_applied =
                    crop.trimmed_n_term_residues > 0 || crop.trimmed_c_term_residues > 0;
            }
            for note in &mut crop.rationale {
                let raw_tag = format!("(aa 1..{raw_end})");
                if note.contains(&raw_tag) {
                    *note = note.replace(
                        &raw_tag,
                        &format!("(aa 1..{new_end}, clamped before domain/disulfide)"),
                    );
                }
            }
            crop.populate_removed_functional_motifs(construct_slice);
        }
        PredictedSpClampOutcome::RetractedBelowMinLength { raw_cleavage_pos } => {
            let raw_end = raw_cleavage_pos.get();
            crop.signal_peptide_cleavage_pos = None;
            crop.topology_spans
                .retain(|s| s.kind != TopologySpanKind::SignalPeptide);
            if let Some(rec) = crop.recommended_span
                && rec.start_1based() == raw_end.saturating_add(1)
                && let Some(rebased) = ConstructSpan1::from_raw_1based(1, rec.end_1based())
            {
                crop.recommended_span = Some(rebased);
                crop.trimmed_n_term_residues = 0;
                crop.trimmed_c_term_residues = seq_len_u16.saturating_sub(rebased.end_1based());
                crop.crop_applied = crop.trimmed_c_term_residues > 0;
            }
            crop.rationale
                .retain(|r| !r.starts_with(pvault_core::biophysics::SP_TRIM_RATIONALE_PREFIX));
            crop.populate_removed_functional_motifs(construct_slice);
        }
    }
}

/// Cohesive biological & compartment context for evaluating excised terminal functional motif
/// plausibility (`INV-W1B-MEMBRANE-HYGIENE-4`, `INV-W1B-COFACTOR-MOTIF-7`,
/// `INV-CROP-PROKARYOTIC-NUCLEAR-MOTIF-1`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct RemovedMotifPlausibilityCtx {
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(crate) has_signal_peptide: bool,
    pub(crate) requested_host: ExpressionHost,
    pub(crate) taxonomic_kingdom: TaxonomicKingdom,
}

/// Returns `true` iff an excised terminal signaling motif is compartment- and kingdom-plausible
/// under the chain's expression intent, requested host, taxonomy, signal peptide presence, and
/// membrane topology (`Farazi 2001`, `von Heijne 1992`, `Xu et al. 2012`;
/// `INV-W1B-MEMBRANE-HYGIENE-4`, `INV-W1B-COFACTOR-MOTIF-7`,
/// `INV-CROP-PROKARYOTIC-NUCLEAR-MOTIF-1`).
#[must_use]
pub(crate) fn is_removed_functional_motif_compartment_plausible(
    motif: &RemovedFunctionalMotifDto,
    topology_spans: &[TopologySpanDto],
    ctx: RemovedMotifPlausibilityCtx,
) -> bool {
    // INV-CROP-PROKARYOTIC-NUCLEAR-MOTIF-1: prokaryotes lack a nuclear envelope, Ran-GTPase
    // gradient, and CRM1/importin machinery; suppress eukaryotic nuclear signals (`NLS`/`NES`)
    // whenever the user explicitly targets `EColi` or the protein's taxonomy is prokaryotic.
    if (ctx.requested_host == ExpressionHost::EColi || ctx.taxonomic_kingdom.is_prokaryotic())
        && ExcisedFunctionalMotifId::from_id_str(&motif.motif_id)
            .is_some_and(ExcisedFunctionalMotifId::is_eukaryotic_nuclear)
    {
        return false;
    }
    let effective_sp = ctx.has_signal_peptide
        || topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide);
    if motif.motif_id == "myristoylation_n_gly" {
        return ctx.raw_membrane_n_term_topology
            != MembraneNTermTopology::LumenalOrPeriplasmicOutside
            && ctx.intent != ConstructCompartmentIntent::Secreted
            && !effective_sp;
    }
    if motif.motif_id == "nuclear_export_nes" {
        // Excluded from automatic construct audit (`INV-TRUST-NO-NES-AUDIT-1`): the 1D hydrophobic
        // CRM1 NES regex produces high false-positive rates on cytosolic globular helices/tails.
        return false;
    }
    true
}

/// Filters compartment- and kingdom-implausible excised terminal motifs (`N_out`
/// `myristoylation_n_gly`, secreted/extracellular `nuclear_export_nes`, and prokaryotic
/// eukaryotic-nuclear `NLS`/`CRM1 NES`) out of `crop.removed_functional_motifs`.
pub(crate) fn filter_compartment_implausible_removed_motifs(
    crop: &mut SolubleCoreCropDto,
    ctx: RemovedMotifPlausibilityCtx,
) {
    let spans = &crop.topology_spans;
    crop.removed_functional_motifs
        .retain(|m| is_removed_functional_motif_compartment_plausible(m, spans, ctx));
}

fn reset_rejected_soluble_core_crop(
    crop: &mut SolubleCoreCropDto,
    seq_len_u16: u16,
    rationale_note: &'static str,
) {
    crop.crop_applied = false;
    crop.recommended_span = ConstructSpan1::from_raw_1based(1, seq_len_u16);
    crop.trimmed_n_term_residues = 0;
    crop.trimmed_c_term_residues = 0;
    crop.rationale.clear();
    crop.rationale.push(rationale_note.to_owned());
    crop.removed_functional_motifs.clear();
}

/// Output of 4-layer 3D/MSA soluble-core cropping and Two-Branch 3D disorder authority.
pub(super) struct FourLayerCropOutcome {
    pub(super) crop: SolubleCoreCropDto,
    pub(super) abstention: Option<(CropAbstentionKind, Cow<'static, str>)>,
    pub(super) fold_authority: Option<GlobularFoldAuthority>,
}

pub(super) struct FourLayerCropInput<'a> {
    pub(super) construct_slice: PolypeptideSlice<'a>,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) requested_host: ExpressionHost,
    pub(super) taxonomic_kingdom: TaxonomicKingdom,
    pub(super) topology_class: ChainTopologyClass,
    pub(super) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(super) has_signal_peptide: bool,
    pub(super) base_crop: SolubleCoreCropDto,
    pub(super) pre_abstention_reason: Option<crate::chain_eval::SolubleCropAbstentionReason>,
    pub(super) spine: &'a PrecomputedChainSpine,
    pub(super) admitted_domains: &'a [AdmittedDomainTemplate<'a>],
    pub(super) clade_profile: Option<&'a CladeConservationProfile>,
    pub(super) aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    pub(super) cargo_cleavage_profile: &'a CleavageMatureProfileDto,
}

struct BioTargetWindow {
    bio_span: ConstructSpan1,
    bio_s0: usize,
    bio_e0: usize,
    has_1d_nterm_idr: bool,
    has_1d_cterm_idr: bool,
}

impl BioTargetWindow {
    #[inline]
    const fn has_1d_terminal_idr(&self) -> bool {
        self.has_1d_nterm_idr || self.has_1d_cterm_idr
    }
}

const ANCHOR_FOLDED_3D: u8 = 1 << 0;
const ANCHOR_CORROBORATED_CORE: u8 = 1 << 1;
const ANCHOR_COFACTOR_POCKET: u8 = 1 << 2;
const ANCHOR_COILED_COIL: u8 = 1 << 3;
const ANCHOR_QUATERNARY_INTERFACE: u8 = 1 << 4;
const ANCHOR_MSA_ISLAND: u8 = 1 << 5;
const ANCHOR_TM_HELIX: u8 = 1 << 6;
const ANCHOR_NON_MSA_MASK: u8 = ANCHOR_FOLDED_3D
    | ANCHOR_CORROBORATED_CORE
    | ANCHOR_COFACTOR_POCKET
    | ANCHOR_COILED_COIL
    | ANCHOR_QUATERNARY_INTERFACE
    | ANCHOR_TM_HELIX;
const ANCHOR_ANY_MASK: u8 = ANCHOR_NON_MSA_MASK | ANCHOR_MSA_ISLAND;

struct AnchorMasks {
    layer_bits: Vec<u8>,
    has_msa_layer: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PartialTrimStopAnchor {
    TransmembraneHelix(ConstructSpan1),
    QuaternaryInterface(ConstructSpan1),
    CofactorPocket(ConstructSpan1),
    CorroboratedCore(ConstructSpan1),
    CoiledCoil(ConstructSpan1),
    MsaConservedIsland(ConstructSpan1),
}

impl PartialTrimStopAnchor {
    fn format_suffix(self) -> String {
        let format_span = |sp: ConstructSpan1| {
            if sp.start_1based() == sp.end_1based() {
                format!("aa {}", sp.start_1based())
            } else {
                format!("aa {}..={}", sp.start_1based(), sp.end_1based())
            }
        };
        match self {
            Self::TransmembraneHelix(sp) => {
                format!(
                    "; halted before transmembrane helix anchor ({})",
                    format_span(sp)
                )
            }
            Self::QuaternaryInterface(sp) => {
                format!(
                    "; halted before interchain interface anchor ({})",
                    format_span(sp)
                )
            }
            Self::CofactorPocket(sp) => {
                format!(
                    "; halted before cofactor pocket anchor ({})",
                    format_span(sp)
                )
            }
            Self::CorroboratedCore(sp) => format!(
                "; halted before corroborated 3D metal/disulfide anchor ({})",
                format_span(sp)
            ),
            Self::CoiledCoil(sp) => {
                format!("; halted before coiled-coil anchor ({})", format_span(sp))
            }
            Self::MsaConservedIsland(sp) => {
                format!("; halted before conserved MSA island ({})", format_span(sp))
            }
        }
    }
}

struct TrimStopReasons {
    nterm: Option<PartialTrimStopAnchor>,
    cterm: Option<PartialTrimStopAnchor>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TerminusCropRejection {
    MsaConservedMotifAnchor { span: ConstructSpan1 },
    Moderate3dConfidenceOverhang,
    CoreAnchorWithinMinTrim,
}

impl TerminusCropRejection {
    #[inline]
    const fn precedence(self) -> u8 {
        match self {
            Self::MsaConservedMotifAnchor { .. } => 3,
            Self::Moderate3dConfidenceOverhang => 2,
            Self::CoreAnchorWithinMinTrim => 1,
        }
    }

    fn into_abstention(self) -> (CropAbstentionKind, Cow<'static, str>) {
        match self {
            Self::MsaConservedMotifAnchor { span } => (
                CropAbstentionKind::MsaConservedMotifAnchor,
                Cow::Owned(format!(
                    "Candidate 1D terminal IDR contains an evolutionarily conserved MSA anchor (aa {}..={}); auto-cropping abstained to preserve putative functional motif.",
                    span.start_1based(),
                    span.end_1based(),
                )),
            ),
            Self::Moderate3dConfidenceOverhang => (
                CropAbstentionKind::Moderate3dConfidenceOverhang,
                Cow::Borrowed(
                    "Candidate 1D terminal IDR retains moderate 3D structural confidence (< 70% mobile overhang residues); auto-cropping abstained.",
                ),
            ),
            Self::CoreAnchorWithinMinTrim => (
                CropAbstentionKind::CoreAnchorWithinMinTrim,
                Cow::Borrowed(
                    "3D structural core anchors extend within < 15 aa of the construct terminus (after loop cushion); auto-cropping abstained.",
                ),
            ),
        }
    }
}

/// Closed 2-variant 3D globular fold authority classification (`size_of::<Option<_>>() == 1`).
///
/// Gates whether per-residue local quality runs (`pLDDT >= 70` / low B-factor) may act as
/// globular folded-domain anchors and refute 1D disorder predictions (`Lobanov et al., 2008`
/// Flory scaling (`R_g / N^(1/3)`) + non-local tertiary contact density (`|i - j| >= 12`, `< 8.0 Å`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum GlobularFoldAuthority {
    GlobularCompact = 1,
    NonGlobularExtended = 2,
}

const _: () = assert!(core::mem::size_of::<Option<GlobularFoldAuthority>>() == 1);

/// Minimum non-local (`|i - j| >= 12`, `d_Ca < 8.0 Å`) tertiary contact fraction
/// required for an extended (`R_g / N^(1/3) > 3.5 Å`) 3D structure to retain globular authority.
const NON_GLOBULAR_MAX_LR_CONTACT_FRAC: f64 = 0.20;
/// Strict non-local tertiary contact floor below which any >= 30-aa structure lacks a globular
/// fold even when curved (e.g., micelle-bound helical hairpins such as `1XQ8` alpha-synuclein).
const NON_GLOBULAR_STRICT_LR_CONTACT_FLOOR: f64 = 0.05;
/// Lobanov et al. (2008) Flory compactness ceiling (`R_g / N^(1/3)`) separating globular proteins
/// (`~2.2--2.8 Å`) from extended single helices and unfolded IDPs.
const NON_GLOBULAR_FLORY_RG_RATIO_MIN: f64 = 3.5;
/// Minimal 3D gyration principal semi-axis (`sigma_3 = sqrt(lambda_3) < 1.45 Å`) and flatness
/// ratio (`sqrt(lambda_3 / lambda_1) < 0.14`) separating single-layer planar cross-β amyloid
/// fibril protomers (bounded by the 4.75 Å cross-β inter-rung repeat -> `sigma_3 ~ 0.5--1.2 Å`)
/// from genuine 3D folds including compact 2-helix antiparallel α-hairpins (ideal α-helix `C_α`
/// cylinder radius `R_α = 2.30 Å` -> `sigma_3 >= R_α / sqrt(2) = 1.626 Å`; `Lobanov et al., 2008`,
/// `INV-3D-FIBRIL-PLANARITY-1`).
const NON_GLOBULAR_MIN_SEMI_AXIS_A: f64 = 1.45;
const NON_GLOBULAR_MIN_FLATNESS_RATIO: f64 = 0.14;
const GYRATION_DEGENERATE_LAMBDA_MAX: f64 = 1e-9;

/// Borrowed primary experimental template + construct projection pair used to preserve
/// primary cofactor-contact protection and reconciled [`GlobularFoldAuthority`] when a
/// parallel AFDB disorder track drives `crop_3d` (`INV-3D-DUAL-TRACK-COFACTOR-PROJECTION-3`).
#[derive(Copy, Clone)]
pub(crate) struct PrimaryCofactorRef<'a> {
    pub(crate) p3d_ctx: &'a pvault_query::service::discovery::PrecomputedCluster3d,
    pub(crate) proj: &'a AtomConstructProjection,
}

/// Borrowed disorder-authority template + projection pair together with an optional distinct
/// primary experimental template reference and compile-time vetted construct-frame cofactor
/// contacts (`INV-3D-DUAL-TRACK-DISORDER-2`, `INV-3D-DUAL-TRACK-COFACTOR-PROJECTION-3`,
/// `INV-COF-SSOT-1`).
#[derive(Copy, Clone)]
pub(crate) struct DisorderTemplateTrack<'a> {
    pub(crate) disorder_p3d: &'a pvault_query::service::discovery::PrecomputedCluster3d,
    pub(crate) disorder_proj: &'a AtomConstructProjection,
    pub(crate) primary_for_reconcile: Option<PrimaryCofactorRef<'a>>,
    pub(crate) vetted_cofactor_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
}

impl<'a> DisorderTemplateTrack<'a> {
    #[inline]
    pub(crate) const fn single_track(
        p3d_ctx: &'a pvault_query::service::discovery::PrecomputedCluster3d,
        proj: &'a AtomConstructProjection,
    ) -> Self {
        Self {
            disorder_p3d: p3d_ctx,
            disorder_proj: proj,
            primary_for_reconcile: None,
            vetted_cofactor_contacts:
                crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
        }
    }

    #[inline]
    pub(crate) fn from_optional_afdb(
        primary_p3d: &'a pvault_query::service::discovery::PrecomputedCluster3d,
        primary_proj: &'a AtomConstructProjection,
        afdb_track: Option<&'a crate::surface_and_rescue::AfdbDisorderTrack>,
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    ) -> Self {
        if let Some(afdb) = afdb_track {
            Self {
                disorder_p3d: afdb.p3d.as_ref(),
                disorder_proj: &afdb.projection,
                primary_for_reconcile: Some(PrimaryCofactorRef {
                    p3d_ctx: primary_p3d,
                    proj: primary_proj,
                }),
                vetted_cofactor_contacts,
            }
        } else {
            Self::single_track(primary_p3d, primary_proj)
                .with_vetted_cofactors(vetted_cofactor_contacts)
        }
    }

    #[inline]
    pub(crate) const fn with_vetted_cofactors(
        mut self,
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'a>,
    ) -> Self {
        self.vetted_cofactor_contacts = vetted_cofactor_contacts;
        self
    }

    #[inline]
    fn is_construct_pos_modeled(self, q_idx: usize) -> bool {
        self.disorder_proj.construct_to_atom_usize(q_idx).is_some()
            || self
                .primary_for_reconcile
                .is_some_and(|primary| primary.proj.construct_to_atom_usize(q_idx).is_some())
    }
}

/// Zero-allocation borrowed view of per-template 3D disorder & tertiary-packing metrics backed by
/// [`pvault_query::service::discovery::PrecomputedCluster3d::disorder_contacts`] (`INV-LANE2-1`).
#[derive(Copy, Clone)]
struct Prepared3dDisorderContext<'a> {
    exp_z: Option<&'a [f32]>,
    lr_atom_mask: &'a [bool],
    fold_authority: GlobularFoldAuthority,
}

impl<'a> Prepared3dDisorderContext<'a> {
    fn build(p3d_ctx: &'a pvault_query::service::discovery::PrecomputedCluster3d) -> Self {
        let contacts = p3d_ctx.disorder_contacts();
        let exp_z = contacts.exp_z.as_deref();
        let lr_atom_mask = contacts.lr_atom_mask.as_slice();
        let fold_authority = classify_3d_globular_fold_authority(
            &p3d_ctx.atoms0,
            p3d_ctx.quality_track(),
            exp_z,
            lr_atom_mask,
        );
        Self {
            exp_z,
            lr_atom_mask,
            fold_authority,
        }
    }
}

/// Classifies the 3D tertiary packing authority (`GlobularCompact` vs. `NonGlobularExtended`)
/// for a precomputed 3D template (`INV-D2-SERP-APPLICABILITY-5`, `INV-AUDIT-PARITY-3`).
#[must_use]
pub(crate) fn classify_3d_fold_authority(
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
) -> GlobularFoldAuthority {
    Prepared3dDisorderContext::build(p3d_ctx).fold_authority
}

#[expect(
    clippy::cast_precision_loss,
    reason = "atom counts <= 16,384 fit exactly in IEEE-754 f64 mantissa (53 bits)"
)]
fn evaluate_subset_fold_authority(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    lr_atom_mask: &[bool],
    include_atom: impl Fn(usize) -> bool,
) -> Option<GlobularFoldAuthority> {
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_z = 0.0_f64;
    let mut count = 0usize;
    let mut lr_hits = 0usize;

    for (idx, atom) in atoms0.iter().enumerate() {
        if !atom.ca.iter().all(|c| c.is_finite()) || !include_atom(idx) {
            continue;
        }
        sum_x += f64::from(atom.ca[0]);
        sum_y += f64::from(atom.ca[1]);
        sum_z += f64::from(atom.ca[2]);
        count += 1;
        if lr_atom_mask.get(idx).copied().unwrap_or(false) {
            lr_hits += 1;
        }
    }
    if count < MIN_FOLDED_CORE_AA {
        return None;
    }

    let n_f = count as f64;
    let cx = sum_x / n_f;
    let cy = sum_y / n_f;
    let cz = sum_z / n_f;
    let mut g = [[0.0_f64; 3]; 3];
    for (idx, atom) in atoms0.iter().enumerate() {
        if !atom.ca.iter().all(|c| c.is_finite()) || !include_atom(idx) {
            continue;
        }
        let dx = f64::from(atom.ca[0]) - cx;
        let dy = f64::from(atom.ca[1]) - cy;
        let dz = f64::from(atom.ca[2]) - cz;
        g[0][0] += dx * dx;
        g[0][1] += dx * dy;
        g[0][2] += dx * dz;
        g[1][1] += dy * dy;
        g[1][2] += dy * dz;
        g[2][2] += dz * dz;
    }
    let inv_n = 1.0 / n_f;
    g[0][0] *= inv_n;
    g[0][1] *= inv_n;
    g[0][2] *= inv_n;
    g[1][0] = g[0][1];
    g[1][1] *= inv_n;
    g[1][2] *= inv_n;
    g[2][0] = g[0][2];
    g[2][1] = g[1][2];
    g[2][2] *= inv_n;

    // INV-3D-FIBRIL-PLANARITY-1: reject single-layer planar cross-β amyloid fibril rungs and 1D
    // extended rods BEFORE the `lr_frac >= 0.20` shortcut (planar β-arches pack in-plane at
    // |i-j| >= 12, d_Ca < 8 Å while remaining ~4.75 Å flat along the fibril axis).
    let Some([lambda_1, _, lambda_3]) = sym3x3_eigenvalues_desc(g) else {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    };
    let lambda_1 = lambda_1.max(0.0);
    let lambda_3 = lambda_3.max(0.0);
    if lambda_1 <= GYRATION_DEGENERATE_LAMBDA_MAX {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    }
    let sigma_3 = lambda_3.sqrt();
    let flatness_ratio = (lambda_3 / lambda_1).sqrt();
    if sigma_3 < NON_GLOBULAR_MIN_SEMI_AXIS_A && flatness_ratio < NON_GLOBULAR_MIN_FLATNESS_RATIO {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    }

    let lr_frac = (lr_hits as f64) / n_f;
    if lr_frac < NON_GLOBULAR_STRICT_LR_CONTACT_FLOOR {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    }
    if lr_frac >= NON_GLOBULAR_MAX_LR_CONTACT_FRAC {
        return Some(GlobularFoldAuthority::GlobularCompact);
    }

    let rg = (g[0][0] + g[1][1] + g[2][2]).max(0.0).sqrt();
    let rg_flory_ratio = rg / n_f.cbrt();
    Some(if rg_flory_ratio > NON_GLOBULAR_FLORY_RG_RATIO_MIN {
        GlobularFoldAuthority::NonGlobularExtended
    } else {
        GlobularFoldAuthority::GlobularCompact
    })
}

fn classify_3d_globular_fold_authority(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    lr_atom_mask: &[bool],
) -> GlobularFoldAuthority {
    let is_unannotated = matches!(quality, PerResidue3dQuality::Unannotated);
    if !is_unannotated
        && let Some(structured_verdict) =
            evaluate_subset_fold_authority(atoms0, lr_atom_mask, |idx| {
                quality.is_globular_structured_at(exp_z, idx)
            })
    {
        return structured_verdict;
    }
    // When < 30 structured residues exist (e.g., moderate-pLDDT 50..69 extended AFDB IDPs or
    // Unannotated NMR micelle helices), evaluate whole-chain non-local contact density and Flory
    // compactness over all finite modeled atoms; short (< 30 aa) peptides default GlobularCompact.
    evaluate_subset_fold_authority(atoms0, lr_atom_mask, |_| true)
        .unwrap_or(GlobularFoldAuthority::GlobularCompact)
}

fn resolve_spine_disorder_track<'a>(
    spine: &'a PrecomputedChainSpine,
    fallback_proj: &'a mut Option<AtomConstructProjection>,
    residues: &[Residue],
) -> Option<DisorderTemplateTrack<'a>> {
    if let Some(track) = spine.disorder_track() {
        return Some(track);
    }
    let primary = spine.pre_resolved_3d.as_deref()?;
    let proj =
        fallback_proj.get_or_insert_with(|| AtomConstructProjection::build(primary, residues));
    Some(
        DisorderTemplateTrack::single_track(primary, proj)
            .with_vetted_cofactors(spine.vetted_cofactor_contacts.as_ref()),
    )
}

/// Lockstep construct-frame 3D crop surface built once from either a single-template
/// [`DisorderTemplateTrack`] (`N = 1`) or `N >= 2` Stage-3.1 composite [`AdmittedDomainTemplate`]
/// domains (`RW-6`, `INV-W3-RW6-STAGE3-ORDER-4`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`,
/// `INV-AUDIT-STAGE-SSOT-6`), packed into a single contiguous `Vec<Residue3dFlags>` (`1 B/res`).
struct PreparedCrop3dSurface {
    has_any_annotated_track: bool,
    fold_authority: GlobularFoldAuthority,
    flags: Vec<Residue3dFlags>,
    /// `true` on composite (`N >= 2`) chains where `Residue3dFlags::COFACTOR_POCKET` comes from
    /// Stage-3.1 per-domain `WindowHoloVetting` and supersedes `spine.cofactor_pocket_mask`.
    is_composite: bool,
}

/// Borrowed zero-allocation view over a construct-frame 3D structured mask (`&[bool]` or
/// `&[Residue3dFlags]`), eliminating intermediate `Vec<bool>` round-trips (`INV-LANE2-2`).
#[derive(Copy, Clone)]
enum StructuredMaskRef<'a> {
    Bools(&'a [bool]),
    Flags(&'a [Residue3dFlags]),
}

impl StructuredMaskRef<'_> {
    #[inline]
    fn is_structured(self, idx: usize) -> bool {
        match self {
            Self::Bools(slice) => slice.get(idx).copied().unwrap_or(false),
            Self::Flags(flags) => flags
                .get(idx)
                .is_some_and(|f| f.has(Residue3dFlags::STRUCTURED_3D)),
        }
    }

    #[inline]
    fn any(self) -> bool {
        match self {
            Self::Bools(slice) => slice.iter().any(|&b| b),
            Self::Flags(flags) => flags.iter().any(|f| f.has(Residue3dFlags::STRUCTURED_3D)),
        }
    }
}

/// Visits every construct position mapped from a `>= 4`-residue contiguous globular-structured
/// atom run directly without allocating an intermediate `Vec<bool>` atom buffer (`INV-LANE2-2`).
fn visit_globular_structured_run_construct_positions(
    atoms_len: usize,
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    proj: &AtomConstructProjection,
    seq_len: usize,
    mut on_q0: impl FnMut(usize),
) {
    let mut run_start = 0usize;
    while run_start < atoms_len {
        if !quality.is_globular_structured_at(exp_z, run_start) {
            run_start += 1;
            continue;
        }
        let mut run_end = run_start + 1;
        while run_end < atoms_len && quality.is_globular_structured_at(exp_z, run_end) {
            run_end += 1;
        }
        if run_end - run_start >= 4 {
            for a_idx in run_start..run_end {
                if let Some(q0) = proj.atom_to_construct_usize(a_idx)
                    && q0 < seq_len
                {
                    on_q0(q0);
                }
            }
        }
        run_start = run_end;
    }
}

/// Overlays 3D-corroborated compact core anchors, vetted cofactor contacts (`±2`), and
/// interchain contacts onto construct positions modeled on `track` (`INV-LANE2-2`).
fn visit_3d_structured_overlay_positions(
    seq_len: usize,
    track: DisorderTemplateTrack<'_>,
    corroborated_3d_anchors: &[ProtectedCoreAnchor],
    interchain_3d_mask: Option<&[bool]>,
    mut on_q0: impl FnMut(usize),
) {
    for anchor in corroborated_3d_anchors {
        if !anchor.kind.is_compact_core_anchor() {
            continue;
        }
        let s0 = usize::from(anchor.core_start_pos().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(anchor.core_end_pos()).min(seq_len);
        for q_idx in s0..e0 {
            if track.is_construct_pos_modeled(q_idx) {
                on_q0(q_idx);
            }
        }
    }
    for &vetted_q0 in track.vetted_cofactor_contacts.as_slice() {
        let q_idx = usize::from(vetted_q0);
        if q_idx < seq_len {
            let lo = q_idx.saturating_sub(2);
            let hi = (q_idx + 3).min(seq_len);
            for k in lo..hi {
                if track.is_construct_pos_modeled(k) {
                    on_q0(k);
                }
            }
        }
    }
    if let Some(ic_mask) = interchain_3d_mask {
        for (q_idx, &in_ic) in ic_mask.iter().enumerate().take(seq_len) {
            if in_ic && track.is_construct_pos_modeled(q_idx) {
                on_q0(q_idx);
            }
        }
    }
}

/// Single-pass per-residue `Residue3dFlags` builder populating `DISORDER_MODELED`, `MOBILE_3D`,
/// `FOLDED_3D`, and base `STRUCTURED_3D` (strictly honoring `!Unannotated` for globular atom
/// runs while always projecting `lr_atom_mask` under `GlobularCompact`, `INV-LANE2-2`).
fn populate_single_track_flags(
    track: DisorderTemplateTrack<'_>,
    disorder_ctx: Prepared3dDisorderContext<'_>,
    seq_len: usize,
) -> (bool, Vec<Residue3dFlags>) {
    let p3d_ctx = track.disorder_p3d;
    let proj = track.disorder_proj;
    let atoms_len = p3d_ctx.atoms0.len();
    let quality = p3d_ctx.quality_track();
    let annotated = !matches!(quality, PerResidue3dQuality::Unannotated);
    let mut flags = vec![Residue3dFlags::default(); seq_len];
    if annotated {
        for (q0, slot) in flags.iter_mut().enumerate() {
            if let Some(a_idx) = proj.construct_to_atom_usize(q0)
                && a_idx < atoms_len
            {
                slot.set(Residue3dFlags::DISORDER_MODELED);
                if quality.is_mobile_or_disordered_at(disorder_ctx.exp_z, a_idx) {
                    slot.set(Residue3dFlags::MOBILE_3D);
                }
            }
        }
    }
    if seq_len > 0
        && atoms_len > 0
        && disorder_ctx.fold_authority == GlobularFoldAuthority::GlobularCompact
    {
        let run_bits = if annotated {
            Residue3dFlags::FOLDED_3D | Residue3dFlags::STRUCTURED_3D
        } else {
            Residue3dFlags::FOLDED_3D
        };
        visit_globular_structured_run_construct_positions(
            atoms_len,
            quality,
            disorder_ctx.exp_z,
            proj,
            seq_len,
            |q0| flags[q0].set(run_bits),
        );
        for (a_idx, &is_lr) in disorder_ctx.lr_atom_mask.iter().enumerate() {
            if is_lr
                && let Some(q0) = proj.atom_to_construct_usize(a_idx)
                && q0 < seq_len
            {
                flags[q0].set(Residue3dFlags::FOLDED_3D | Residue3dFlags::STRUCTURED_3D);
            }
        }
    }
    (annotated, flags)
}

fn prepare_single_track_crop_surface(
    input: &FourLayerCropInput<'_>,
    track: DisorderTemplateTrack<'_>,
    crop: &mut SolubleCoreCropDto,
) -> PreparedCrop3dSurface {
    let seq_len = input.construct_slice.residues().len();
    let disorder_ctx = Prepared3dDisorderContext::build(track.disorder_p3d);
    let (has_any_annotated_track, mut flags) =
        populate_single_track_flags(track, disorder_ctx, seq_len);
    if !track.disorder_p3d.atoms0.is_empty() {
        visit_3d_structured_overlay_positions(
            seq_len,
            track,
            &input.spine.core.anchors,
            Some(input.spine.interchain_3d_mask.as_bool_slice()),
            |q0| flags[q0].set(Residue3dFlags::STRUCTURED_3D),
        );
    }
    let structured_view = StructuredMaskRef::Flags(&flags);
    if structured_view.any()
        && crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::LowComplexityIdr)
    {
        retain_unrefuted_idr_subspans(&mut crop.topology_spans, structured_view, seq_len);
    }
    let confirmed_mask = build_confirmed_3d_disorder_mask(&Confirmed3dDisorderInput {
        crop,
        seq_len,
        track,
        disorder_ctx,
        corroborated_3d_anchors: &input.spine.core.anchors,
        interchain_3d_mask: Some(input.spine.interchain_3d_mask.as_bool_slice()),
        is_3d_structured: structured_view,
        domain_context: None,
    });
    for (slot, &cf) in flags.iter_mut().zip(confirmed_mask.iter()) {
        if cf {
            slot.set(Residue3dFlags::CONFIRMED_DISORDER);
        }
    }
    PreparedCrop3dSurface {
        has_any_annotated_track,
        fold_authority: disorder_ctx.fold_authority,
        flags,
        is_composite: false,
    }
}

struct Composite3dMaskAccumulator<'a> {
    has_any_annotated_track: bool,
    any_globular_compact: bool,
    flags: Vec<Residue3dFlags>,
    per_dom_ctxs: Vec<Prepared3dDisorderContext<'a>>,
}

fn accumulate_composite_domain_3d_masks<'a>(
    admitted_domains: &'a [AdmittedDomainTemplate<'_>],
    seq_len: usize,
) -> Composite3dMaskAccumulator<'a> {
    let mut acc = Composite3dMaskAccumulator {
        has_any_annotated_track: false,
        any_globular_compact: false,
        flags: vec![Residue3dFlags::default(); seq_len],
        per_dom_ctxs: Vec::with_capacity(admitted_domains.len()),
    };
    for dom in admitted_domains {
        let dom_len = dom.residue_map.domain_len();
        let dom_track = DisorderTemplateTrack::from_optional_afdb(
            dom.p3d.as_ref(),
            &dom.proj,
            dom.afdb_disorder_track.as_ref(),
            crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
        );
        let dom_ctx = Prepared3dDisorderContext::build(dom_track.disorder_p3d);
        acc.any_globular_compact |=
            dom_ctx.fold_authority == GlobularFoldAuthority::GlobularCompact;
        let (dom_annotated, dom_flags) = populate_single_track_flags(dom_track, dom_ctx, dom_len);
        acc.has_any_annotated_track |= dom_annotated;
        for (local_q0, flag) in dom_flags.iter().enumerate().take(dom_len) {
            let Some(q0) = dom.residue_map.local_to_construct0(local_q0) else {
                continue;
            };
            let Some(dst) = acc.flags.get_mut(q0) else {
                continue;
            };
            dst.set(flag.0);
            if dom_track.is_construct_pos_modeled(local_q0) {
                dst.set(Residue3dFlags::ANY_TRACK_MODELED);
            }
        }
        acc.per_dom_ctxs.push(dom_ctx);
    }
    acc
}

fn build_composite_confirmed_disorder_mask(
    admitted_domains: &[AdmittedDomainTemplate<'_>],
    per_dom_ctxs: &[Prepared3dDisorderContext<'_>],
    crop: &SolubleCoreCropDto,
    construct_excluded: &[bool],
    construct_flags: &[Residue3dFlags],
    seq_len: usize,
) -> Vec<bool> {
    let mut confirmed_mask = vec![false; seq_len];
    for (dom, &dom_ctx) in admitted_domains.iter().zip(per_dom_ctxs.iter()) {
        let dom_track = DisorderTemplateTrack::from_optional_afdb(
            dom.p3d.as_ref(),
            &dom.proj,
            dom.afdb_disorder_track.as_ref(),
            crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
        );
        let local_excluded = dom
            .residue_map
            .gather_construct_mask_to_local(construct_excluded);
        let dom_len = dom.residue_map.domain_len();
        let mut local_structured = vec![false; dom_len];
        for (local_q0, slot) in local_structured.iter_mut().enumerate() {
            if let Some(q0) = dom.residue_map.local_to_construct0(local_q0)
                && construct_flags
                    .get(q0)
                    .is_some_and(|f| f.has(Residue3dFlags::STRUCTURED_3D))
            {
                *slot = true;
            }
        }
        let dom_confirmed = build_confirmed_3d_disorder_mask(&Confirmed3dDisorderInput {
            crop,
            seq_len: dom_len,
            track: dom_track,
            disorder_ctx: dom_ctx,
            corroborated_3d_anchors: &[],
            interchain_3d_mask: None,
            is_3d_structured: StructuredMaskRef::Bools(&local_structured),
            domain_context: Some(CompositeDisorderDomainContext {
                residue_map: &dom.residue_map,
                full_construct_len: seq_len,
                local_excluded: &local_excluded,
            }),
        });
        dom.residue_map
            .scatter_local_mask_to_construct(&dom_confirmed, &mut confirmed_mask);
    }
    bridge_confirmed_3d_micro_gaps(
        &mut confirmed_mask,
        construct_excluded,
        StructuredMaskRef::Flags(construct_flags),
    );
    confirmed_mask
}

fn prepare_composite_3d_crop_surface(
    input: &FourLayerCropInput<'_>,
    crop: &mut SolubleCoreCropDto,
) -> PreparedCrop3dSurface {
    let seq_len = input.construct_slice.residues().len();
    let mut acc = accumulate_composite_domain_3d_masks(input.admitted_domains, seq_len);
    let mut composite_vetted_contacts = VettedCofactorContactsBuf::empty();
    for dom in input.admitted_domains {
        if let Some(holo) = dom.holo.as_ref() {
            for (local_q0, &in_pocket) in holo.local_cofactor_pocket_mask.iter().enumerate() {
                if in_pocket
                    && let Some(q0) = dom.residue_map.local_to_construct0(local_q0)
                    && let Some(slot) = acc.flags.get_mut(q0)
                {
                    slot.set(Residue3dFlags::COFACTOR_POCKET);
                }
            }
            composite_vetted_contacts.merge_from(&holo.construct_vetted_contacts);
        }
    }

    // Union Stage-3.1 per-domain vetted cofactor contacts + multimer interchain contacts in
    // construct frame (strictly excluding superseded `spine.core.anchors` and
    // `spine.vetted_cofactor_contacts`, `INV-W2A-COMPOSITE-3D-DUALTRACK-3`).
    for &vetted_q0 in composite_vetted_contacts.as_ref().as_slice() {
        let q_idx = usize::from(vetted_q0);
        if q_idx < seq_len {
            let lo = q_idx.saturating_sub(2);
            let hi = (q_idx + 3).min(seq_len);
            for slot in &mut acc.flags[lo..hi] {
                if slot.has(Residue3dFlags::ANY_TRACK_MODELED) {
                    slot.set(Residue3dFlags::STRUCTURED_3D);
                }
            }
        }
    }
    for (q_idx, &in_ic) in input
        .spine
        .interchain_3d_mask
        .as_bool_slice()
        .iter()
        .enumerate()
        .take(seq_len)
    {
        if in_ic && acc.flags[q_idx].has(Residue3dFlags::ANY_TRACK_MODELED) {
            acc.flags[q_idx].set(Residue3dFlags::STRUCTURED_3D);
        }
    }

    let structured_view = StructuredMaskRef::Flags(&acc.flags);
    if structured_view.any()
        && crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::LowComplexityIdr)
    {
        retain_unrefuted_idr_subspans(&mut crop.topology_spans, structured_view, seq_len);
    }

    let construct_excluded = build_3d_disorder_anchor_exclude_mask(
        crop,
        composite_vetted_contacts.as_ref(),
        &[],
        Some(input.spine.interchain_3d_mask.as_bool_slice()),
        seq_len,
    );
    let confirmed_mask = build_composite_confirmed_disorder_mask(
        input.admitted_domains,
        &acc.per_dom_ctxs,
        crop,
        &construct_excluded,
        &acc.flags,
        seq_len,
    );
    for (slot, &cf) in acc.flags.iter_mut().zip(confirmed_mask.iter()) {
        if cf {
            slot.set(Residue3dFlags::CONFIRMED_DISORDER);
        }
    }

    PreparedCrop3dSurface {
        has_any_annotated_track: acc.has_any_annotated_track,
        fold_authority: if acc.any_globular_compact {
            GlobularFoldAuthority::GlobularCompact
        } else {
            GlobularFoldAuthority::NonGlobularExtended
        },
        flags: acc.flags,
        is_composite: true,
    }
}

fn is_multipass_residual_fragment_soluble_core(
    construct_slice: PolypeptideSlice<'_>,
    crop: &SolubleCoreCropDto,
    prepared: Option<&PreparedCrop3dSurface>,
) -> bool {
    let Some(rec_span) = crop.recommended_span else {
        return false;
    };
    let seq_len = construct_slice.len();
    let s0 = usize::from(rec_span.start_1based().saturating_sub(1)).min(seq_len);
    let e0 = usize::from(rec_span.end_1based()).min(seq_len).max(s0);
    let frag_len = e0.saturating_sub(s0);
    if frag_len < MIN_MULTIPASS_SOLUBLE_FRAGMENT_FOLDED_AA {
        return false;
    }
    let Some(frag_slice) = construct_slice.subslice(s0..e0) else {
        return false;
    };
    let frag_bio = BiophysicsSummaryDto::from_polypeptide(frag_slice);
    if !frag_bio.gravy.is_finite()
        || !frag_bio.max_hydro_19.is_finite()
        || frag_bio.gravy >= 0.0
        || frag_bio.max_hydro_19 >= MAX_MULTIPASS_SOLUBLE_FRAGMENT_HYDRO_19
    {
        return false;
    }
    let non_idr_count = (rec_span.start_1based()..=rec_span.end_1based())
        .filter(|&pos| {
            !crop.topology_spans.iter().any(|s| {
                s.kind == TopologySpanKind::LowComplexityIdr
                    && pos >= s.span.start_1based()
                    && pos <= s.span.end_1based()
            })
        })
        .count();
    if non_idr_count < MIN_MULTIPASS_SOLUBLE_FRAGMENT_FOLDED_AA {
        return false;
    }
    if let Some(prep) = prepared.filter(|p| p.has_any_annotated_track)
        && let Some(slice) = prep.flags.get(s0..e0)
    {
        let mapped_annotated = slice
            .iter()
            .filter(|f| f.has(Residue3dFlags::DISORDER_MODELED))
            .count();
        if mapped_annotated.saturating_mul(2) >= frag_len {
            let structured_3d = slice
                .iter()
                .filter(|f| f.has(Residue3dFlags::STRUCTURED_3D))
                .count();
            if structured_3d < MIN_MULTIPASS_SOLUBLE_FRAGMENT_FOLDED_AA {
                return false;
            }
        }
    }
    true
}

fn evaluate_4layer_crop_core_decision(
    input: &FourLayerCropInput<'_>,
    prepared: Option<&PreparedCrop3dSurface>,
    crop: &mut SolubleCoreCropDto,
) -> Option<(CropAbstentionKind, Cow<'static, str>)> {
    if let Some(pre_reason) = input.pre_abstention_reason {
        return Some((
            CropAbstentionKind::Type1LacksIntracellularCore,
            Cow::Borrowed(pre_reason.as_message()),
        ));
    }
    let full_poly = input.construct_slice;
    if (input.intent != ConstructCompartmentIntent::Membrane && crop.contains_transmembrane_helix())
        || full_poly.residues().len() < 45
    {
        return None;
    }
    let surface_flags = prepared.map(|p| p.flags.as_slice());
    let win =
        resolve_bio_target_window(full_poly, input.cargo_cleavage_profile, crop, surface_flags)?;
    if let Some(prep) = prepared {
        evaluate_4layer_3d_crop_with_surface(input, crop, prep, &win)
    } else {
        (!has_effective_crop(crop, input.intent) && win.has_1d_terminal_idr()).then_some((
            CropAbstentionKind::NoLinked3d,
            Cow::Borrowed(
                "No linked .p3d 3D structure resolved; terminal IDR auto-cropping abstained to avoid excising unmodeled folded accessory domains.",
            ),
        ))
    }
}

pub(super) fn resolve_4layer_3d_soluble_core_crop(
    input: &FourLayerCropInput<'_>,
) -> FourLayerCropOutcome {
    let mut crop = input.base_crop.clone();
    let full_poly = input.construct_slice;
    let residues = full_poly.residues();
    let seq_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
    let is_composite = AdmittedDomainTemplate::is_composite_admitted(input.admitted_domains);
    let mut fallback_proj = None;
    let single_track_opt = (!is_composite)
        .then(|| resolve_spine_disorder_track(input.spine, &mut fallback_proj, residues))
        .flatten();
    let prepared = if is_composite {
        Some(prepare_composite_3d_crop_surface(input, &mut crop))
    } else {
        single_track_opt.map(|track| prepare_single_track_crop_surface(input, track, &mut crop))
    };
    let fold_authority = prepared.as_ref().map(|p| p.fold_authority);
    crop.populate_removed_functional_motifs(full_poly);

    // INV-W1B-OMP-BARREL-2: never recommend a "Soluble Core Crop" retaining an outer-membrane
    // β-barrel under Cytosolic or Secreted intent.
    if input.topology_class.is_outer_membrane_beta_barrel()
        && input.intent != ConstructCompartmentIntent::Membrane
    {
        if let Some(prep) = prepared.as_ref() {
            let _ = apply_confirmed_3d_idr_spans_from_flags(&mut crop, &prep.flags);
        }
        reset_rejected_soluble_core_crop(
            &mut crop,
            seq_len_u16,
            "Outer-membrane β-barrel topology (Wimley 2003); soluble-core cropping abstained — use Membrane/detergent refolding intent",
        );
        return FourLayerCropOutcome {
            crop,
            abstention: Some((
                CropAbstentionKind::MultiPassMembraneUnpartitionable,
                Cow::Borrowed(
                    "Outer-membrane β-barrel topology detected (Wimley 2003); soluble-core cropping abstained because the transmembrane β-barrel requires detergent/liposome refolding or Membrane intent.",
                ),
            )),
            fold_authority,
        };
    }

    let mut abstention = evaluate_4layer_crop_core_decision(input, prepared.as_ref(), &mut crop);
    if let Some(prep) = prepared.as_ref() {
        let _ = apply_confirmed_3d_idr_spans_from_flags(&mut crop, &prep.flags);
    }

    // INV-AUDIT-STAGE-SSOT-2: Multi-pass transmembrane proteins under ANY non-Membrane intent
    // (Cytosolic OR Secreted) must abstain from soluble-core cropping unless a verified >= 60 aa
    // soluble globular domain (e.g., ABC transporter NBD) survives without TM helices.
    evaluate_multipass_non_membrane_crop_guard(
        input.intent,
        input.topology_class,
        full_poly,
        prepared.as_ref(),
        &mut crop,
        &mut abstention,
    );
    if crop.crop_applied && !has_effective_crop(&crop, input.intent) {
        reset_sp_only_non_crop_for_secretory_intent(&mut crop, seq_len_u16);
    }

    let guard_anchors: &[ProtectedCoreAnchor] = if is_composite {
        &[]
    } else {
        &input.spine.core.anchors
    };
    let composite_domains: &[AdmittedDomainTemplate<'_>] = if is_composite {
        input.admitted_domains
    } else {
        &[]
    };
    enforce_post_crop_domain_and_3d_completeness_guard(
        &mut crop,
        &mut abstention,
        guard_anchors,
        single_track_opt,
        composite_domains,
        residues.len(),
        seq_len_u16,
    );
    enforce_post_crop_all_idr_abstention_guard(&mut crop, &mut abstention, seq_len_u16);
    filter_compartment_implausible_removed_motifs(
        &mut crop,
        RemovedMotifPlausibilityCtx {
            intent: input.intent,
            raw_membrane_n_term_topology: input.raw_membrane_n_term_topology,
            has_signal_peptide: input.has_signal_peptide,
            requested_host: input.requested_host,
            taxonomic_kingdom: input.taxonomic_kingdom,
        },
    );

    FourLayerCropOutcome {
        crop,
        abstention,
        fold_authority,
    }
}

/// Enforces `INV-AUDIT-STAGE-SSOT-2` topology-first multi-pass TM cropping abstention across ALL
/// non-`Membrane` intents (`Cytosolic` and `Secreted`), retiring `enforce_multipass_cytosolic_fragment_guard`
/// and `is_unpartitionable_multipass_tm_in_cytosolic`.
fn evaluate_multipass_non_membrane_crop_guard(
    intent: ConstructCompartmentIntent,
    topology_class: ChainTopologyClass,
    full_poly: PolypeptideSlice<'_>,
    prepared: Option<&PreparedCrop3dSurface>,
    crop: &mut SolubleCoreCropDto,
    abstention: &mut Option<(CropAbstentionKind, Cow<'static, str>)>,
) {
    if intent == ConstructCompartmentIntent::Membrane || !topology_class.is_multi_pass_tm() {
        return;
    }
    let seq_len_u16 = u16::try_from(full_poly.len()).unwrap_or(u16::MAX);
    let retains_tm = crop.contains_transmembrane_helix();
    let valid_soluble_fragment = crop.crop_applied
        && !retains_tm
        && is_multipass_residual_fragment_soluble_core(full_poly, crop, prepared);
    if !valid_soluble_fragment {
        if crop.crop_applied {
            reset_rejected_soluble_core_crop(
                crop,
                seq_len_u16,
                "Multi-pass transmembrane architecture lacks an independent >= 60 aa soluble globular domain; use Membrane/Detergent intent",
            );
        }
        *abstention = Some((
            CropAbstentionKind::MultiPassMembraneUnpartitionable,
            Cow::Borrowed(
                "Multi-pass transmembrane protein residual fragment lacks a verified >= 60 aa soluble globular domain; soluble-core cropping abstained — switch to Membrane intent.",
            ),
        ));
    }
}

fn is_exempt_leader_or_tm_pos0(
    c0: usize,
    sp_end0: usize,
    topology_spans: &[TopologySpanDto],
) -> bool {
    if c0 < sp_end0 {
        return true;
    }
    topology_spans.iter().any(|sp| {
        matches!(
            sp.kind,
            TopologySpanKind::SignalPeptide | TopologySpanKind::TransmembraneHelix
        ) && c0 >= usize::from(sp.span.start_1based().saturating_sub(1))
            && c0 < usize::from(sp.span.end_1based())
    })
}

/// Evaluates whether cropping to `rec_span` induces a new Siddiqui & Barton (1995) DOMAK 3D
/// domain bisection (or increases broken native intra-domain $C_\alpha \le 8.0\text{ \AA}$
/// contacts) on `p3d_ctx` relative to the uncropped construct (`INV-CROP-DOMAIN-GUARD-1`).
///
/// When `residue_map` is `Some(rm)` (composite `N >= 2` domain), translates each domain-local
/// `atom_to_construct` coordinate through `rm.local_to_construct0` into construct coordinates
/// before comparing against construct-frame `rec_span`, `sp_end0`, and `crop.topology_spans`,
/// while evaluating DOMAK in the domain's local frame (`0..rm.domain_len()`).
fn template_crop_induces_domak_truncation(
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    residue_map: Option<&DomainResidueMap>,
    rec_span: ConstructSpan1,
    crop: &SolubleCoreCropDto,
    seq_len: usize,
) -> bool {
    let rec_s0 = usize::from(rec_span.start_1based().saturating_sub(1)).min(seq_len);
    let rec_e0 = usize::from(rec_span.end_1based()).min(seq_len);
    let n_atoms = p3d_ctx.atoms0.len();
    if rec_s0 >= rec_e0 || n_atoms == 0 {
        return false;
    }
    let domak_construct_len = residue_map.map_or(seq_len, DomainResidueMap::domain_len);
    let sp_end0 = usize::from(
        crop.signal_peptide_cleavage_pos
            .map_or(0, ConstructPos1::get),
    );
    let quality = p3d_ctx.quality_track();
    let exp_z = quality.exp_bfactor_z_scores(n_atoms);
    let mut cropped_atom_to_construct = Vec::with_capacity(proj.atom_to_construct.len());
    let mut masked_plddt = Vec::with_capacity(n_atoms);
    for a_idx in 0..n_atoms {
        let opt = proj.atom_to_construct.get(a_idx).copied().flatten();
        let construct_pos0 = opt.and_then(|c0| {
            residue_map.map_or_else(
                || Some(c0.as_usize()),
                |rm| rm.local_to_construct0(c0.as_usize()),
            )
        });
        let in_rec = construct_pos0.is_some_and(|pos0| pos0 >= rec_s0 && pos0 < rec_e0);
        let is_excised_sp_or_tm = !in_rec
            && construct_pos0.is_some_and(|pos0| {
                is_exempt_leader_or_tm_pos0(pos0, sp_end0, &crop.topology_spans)
            });
        cropped_atom_to_construct.push(opt.filter(|_| in_rec));
        let keep_globular =
            !is_excised_sp_or_tm && quality.is_globular_structured_at(exp_z.as_deref(), a_idx);
        masked_plddt.push(if keep_globular { 90u8 } else { 0u8 });
    }
    let masked_quality = PerResidue3dQuality::PredictedPlddt(&masked_plddt);
    let domak_input = Domak3dInput::from_precomputed(p3d_ctx, proj, domak_construct_len, None)
        .with_quality(masked_quality);
    template_crop_induces_domain_truncation(
        &domak_input,
        &cropped_atom_to_construct,
        DsspSource::Cached(p3d_ctx),
    )
}

fn crop_induces_domak_3d_domain_truncation(
    track: DisorderTemplateTrack<'_>,
    residue_map: Option<&DomainResidueMap>,
    rec_span: ConstructSpan1,
    crop: &SolubleCoreCropDto,
    seq_len: usize,
) -> bool {
    if template_crop_induces_domak_truncation(
        track.disorder_p3d,
        track.disorder_proj,
        residue_map,
        rec_span,
        crop,
        seq_len,
    ) {
        return true;
    }
    if let Some(primary) = track.primary_for_reconcile
        && template_crop_induces_domak_truncation(
            primary.p3d_ctx,
            primary.proj,
            residue_map,
            rec_span,
            crop,
            seq_len,
        )
    {
        return true;
    }
    false
}

/// Authoritative post-crop intact-domain bisection (`>= 20 aa`) and 3D DOMAK intra-domain
/// $C_\alpha$ contact completeness guard (`INV-CROP-DOMAIN-GUARD-1`).
fn enforce_post_crop_domain_and_3d_completeness_guard(
    crop: &mut SolubleCoreCropDto,
    abstention: &mut Option<(CropAbstentionKind, Cow<'static, str>)>,
    anchors: &[ProtectedCoreAnchor],
    track_opt: Option<DisorderTemplateTrack<'_>>,
    composite_domains: &[AdmittedDomainTemplate<'_>],
    seq_len: usize,
    seq_len_u16: u16,
) {
    if !crop.crop_applied {
        return;
    }
    let Some(rec_span) = crop.recommended_span else {
        return;
    };
    let sp_end = crop
        .signal_peptide_cleavage_pos
        .map_or(0, ConstructPos1::get);
    let bisects_anchor = anchors_bisected_by_crop_with_topology(
        rec_span,
        anchors,
        seq_len_u16,
        sp_end,
        &crop.topology_spans,
    );
    let induces_3d_truncation = if bisects_anchor {
        false
    } else if !composite_domains.is_empty() {
        composite_domains.iter().any(|dom| {
            let dom_track = DisorderTemplateTrack::from_optional_afdb(
                dom.p3d.as_ref(),
                &dom.proj,
                dom.afdb_disorder_track.as_ref(),
                crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(),
            );
            crop_induces_domak_3d_domain_truncation(
                dom_track,
                Some(&dom.residue_map),
                rec_span,
                crop,
                seq_len,
            )
        })
    } else {
        track_opt.is_some_and(|track| {
            crop_induces_domak_3d_domain_truncation(track, None, rec_span, crop, seq_len)
        })
    };
    if bisects_anchor || induces_3d_truncation {
        reset_rejected_soluble_core_crop(
            crop,
            seq_len_u16,
            "Candidate soluble-core crop would bisect an intact globular domain (>= 20 aa or 3D DOMAK core contacts); auto-cropping abstained",
        );
        *abstention = Some((
            CropAbstentionKind::BisectsIntactDomain,
            Cow::Borrowed(
                "Candidate soluble-core crop would bisect an intact globular domain (>= 20 aa or 3D intra-domain Cα contacts); soluble-core cropping abstained to preserve domain fold integrity.",
            ),
        ));
    }
}

/// Authoritative post-3D all-IDR abstention guard (`INV-CROP-ALL-IDR-ABSTAIN-1`, aligned with
/// `coherence.rs` Rule 11 `CropLeavesAllIdr`).
fn enforce_post_crop_all_idr_abstention_guard(
    crop: &mut SolubleCoreCropDto,
    abstention: &mut Option<(CropAbstentionKind, Cow<'static, str>)>,
    seq_len_u16: u16,
) {
    if !crop.crop_applied {
        return;
    }
    let Some(rec_span) = crop.recommended_span else {
        return;
    };
    if crop.idr_covered_residues_in_span(rec_span) < rec_span.len_u16() {
        return;
    }
    let whole_chain_all_idr = crop.max_idr_span_len() >= seq_len_u16;
    let is_sp_only = matches!(
        CropDecision::from_crop_dto(crop, None),
        CropDecision::Recommended {
            reason: CropReason::SignalPeptideOnly,
            ..
        }
    );
    if whole_chain_all_idr || !is_sp_only {
        reset_rejected_soluble_core_crop(
            crop,
            seq_len_u16,
            "Candidate cropped span remains 100% intrinsically disordered with zero surviving globular core; soluble-core cropping abstained",
        );
        *abstention = Some((
            CropAbstentionKind::AllIdr,
            Cow::Borrowed(
                "Candidate cropped span remains 100% intrinsically disordered with zero surviving globular folded core; soluble-core cropping abstained.",
            ),
        ));
    }
}

/// Closed 3-state outcome classifying a Type-I single-pass receptor's post-TM1 intracellular
/// region (`[intra_start_1based..=seq_len]`) from quality-annotated 3D coverage
/// (`INV-D2-TYPE1-CROP-ORIENTATION-9`, `INV-S3B-COMPARTMENT-TOPOLOGY-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Type1Intracellular3dFold {
    /// Quality-annotated 3D coverage (`>= 50%`) confirms a `>= 40 aa` folded intracellular core
    /// spanning `ConstructSpan1` (1-based inclusive `[first_structured..=last_structured]`).
    FoldedCore(ConstructSpan1),
    /// Quality-annotated 3D coverage (`>= 50%`) or short tail length (`< 40 aa`) confirms no
    /// folded intracellular core exists (e.g., `DAG1_HUMAN` disordered tail).
    DisorderedOrShortTail,
    /// Annotated 3D quality track is absent or covers `< 50%` of the intracellular segment.
    Insufficient3dCoverage,
}

/// Evaluates a Type-I single-pass receptor's post-TM1 intracellular segment
/// `[intra_start_1based..=seq_len]` and returns its [`Type1Intracellular3dFold`] classification
/// plus the 3D-structured folded core span when present.
pub(super) fn resolve_folded_3d_intracellular_core_span(
    track: DisorderTemplateTrack<'_>,
    seq_len: usize,
    intra_start_1based: u16,
    anchors: &[ProtectedCoreAnchor],
) -> Type1Intracellular3dFold {
    const MIN_FOLDED_INTRACELLULAR_AA: usize = 40;
    let p3d_ctx = track.disorder_p3d;
    let proj = track.disorder_proj;
    let quality = p3d_ctx.quality_track();
    if matches!(quality, PerResidue3dQuality::Unannotated) {
        return Type1Intracellular3dFold::Insufficient3dCoverage;
    }
    let intra_s0 = usize::from(intra_start_1based.saturating_sub(1)).min(seq_len);
    let intra_len = seq_len.saturating_sub(intra_s0);
    if intra_len < MIN_FOLDED_INTRACELLULAR_AA {
        return Type1Intracellular3dFold::DisorderedOrShortTail;
    }
    let mapped_annotated = (intra_s0..seq_len)
        .filter(|&q0| {
            proj.construct_to_atom_usize(q0)
                .is_some_and(|a_idx| a_idx < p3d_ctx.atoms0.len())
        })
        .count();
    if mapped_annotated.saturating_mul(2) < intra_len {
        return Type1Intracellular3dFold::Insufficient3dCoverage;
    }
    let disorder_ctx = Prepared3dDisorderContext::build(track.disorder_p3d);
    let is_3d_structured =
        build_3d_structured_mask_with_ctx(seq_len, track, disorder_ctx, anchors, None);
    let mut structured_count = 0usize;
    let mut first_s0: Option<usize> = None;
    let mut last_s0: usize = intra_s0;
    for (rel, &is_struct) in is_3d_structured[intra_s0..seq_len].iter().enumerate() {
        if is_struct {
            let pos0 = intra_s0 + rel;
            if first_s0.is_none() {
                first_s0 = Some(pos0);
            }
            last_s0 = pos0;
            structured_count += 1;
        }
    }
    if structured_count >= MIN_FOLDED_INTRACELLULAR_AA
        && let Some(lo0) = first_s0
        && let (Ok(s1), Ok(e1)) = (u16::try_from(lo0 + 1), u16::try_from(last_s0 + 1))
        && let Some(span) = ConstructSpan1::from_raw_1based(s1, e1)
    {
        Type1Intracellular3dFold::FoldedCore(span)
    } else {
        Type1Intracellular3dFold::DisorderedOrShortTail
    }
}

fn evaluate_4layer_3d_crop_with_surface(
    input: &FourLayerCropInput<'_>,
    crop: &mut SolubleCoreCropDto,
    surface: &PreparedCrop3dSurface,
    win: &BioTargetWindow,
) -> Option<(CropAbstentionKind, Cow<'static, str>)> {
    let full_poly = input.construct_slice;
    let residues = full_poly.residues();
    let effective_crop = has_effective_crop(crop, input.intent);
    if !surface.has_any_annotated_track {
        return (!effective_crop && win.has_1d_terminal_idr()).then_some((
            CropAbstentionKind::NoLinked3d,
            Cow::Borrowed(
                "Linked .p3d structure lacks per-residue pLDDT/B-factor mobility annotations; terminal IDR auto-cropping abstained.",
            ),
        ));
    }

    let masks = build_4layer_anchor_masks(input, crop, surface, win);
    // Require a genuine non-MSA structural folded core (>= MIN_FOLDED_CORE_AA) before trimming:
    // `ANCHOR_MSA_ISLAND` serves strictly as a halt/veto anchor on folded proteins and can never
    // seed a crop on a 100%-IDR chain (e.g., Tau conserved microtubule-binding repeats).
    if find_anchored_core_bounds_with_mask(
        &masks.layer_bits,
        ANCHOR_NON_MSA_MASK,
        win.bio_s0,
        win.bio_e0,
    )
    .is_none()
    {
        return (!effective_crop && win.has_1d_terminal_idr()).then_some((
            CropAbstentionKind::LacksFoldedCore30,
            Cow::Borrowed(
                "3D model lacks a >= 30 aa structured folded core; terminal IDR auto-cropping abstained.",
            ),
        ));
    }
    let Some((first_anchor0, last_anchor0)) = find_anchored_core_bounds_with_mask(
        &masks.layer_bits,
        ANCHOR_ANY_MASK,
        win.bio_s0,
        win.bio_e0,
    ) else {
        return (!effective_crop && win.has_1d_terminal_idr()).then_some((
            CropAbstentionKind::LacksFoldedCore30,
            Cow::Borrowed(
                "3D model lacks a >= 30 aa structured folded core; terminal IDR auto-cropping abstained.",
            ),
        ));
    };

    let (unmodeled_n, unmodeled_c) =
        detect_unmodeled_candidate_overhangs(&surface.flags, win, first_anchor0, last_anchor0);
    if unmodeled_n || unmodeled_c {
        let has_matching_terminal_idr =
            (unmodeled_n && win.has_1d_nterm_idr) || (unmodeled_c && win.has_1d_cterm_idr);
        return (!effective_crop && has_matching_terminal_idr).then_some((
            CropAbstentionKind::PartialCrystalUnmodeledOverhang,
            Cow::Borrowed(
                "Candidate terminal overhang contains >= 10 unmodeled residues in the 3D template; auto-cropping abstained to avoid excising unmodeled folded accessory domains.",
            ),
        ));
    }

    let n_trim = select_nterm_3d_crop_pos(residues, &surface.flags, win, first_anchor0);
    let c_trim = select_cterm_3d_crop_pos(residues, &surface.flags, win, last_anchor0);

    if n_trim.is_none() && c_trim.is_none() {
        return (!effective_crop && win.has_1d_terminal_idr())
            .then(|| resolve_no_trim_abstention_reason(win, &masks, first_anchor0, last_anchor0));
    }

    let bounds_folded_3d =
        find_bitmask_extrema(&masks.layer_bits, ANCHOR_FOLDED_3D, win.bio_s0, win.bio_e0);
    let stop_reasons = TrimStopReasons {
        nterm: n_trim.and_then(|_| {
            bounds_folded_3d.and_then(|(first_3d, _)| {
                resolve_partial_trim_stop_anchor(&masks.layer_bits, first_anchor0, first_3d, false)
            })
        }),
        cterm: c_trim.and_then(|_| {
            bounds_folded_3d.and_then(|(_, last_3d)| {
                resolve_partial_trim_stop_anchor(&masks.layer_bits, last_anchor0, last_3d, true)
            })
        }),
    };
    apply_validated_3d_trims(full_poly, crop, win, (n_trim, c_trim), &stop_reasons);
    None
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Construct sequence length is validated <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn resolve_bio_target_window(
    construct_slice: PolypeptideSlice<'_>,
    cleavage: &CleavageMatureProfileDto,
    crop: &SolubleCoreCropDto,
    surface_flags: Option<&[Residue3dFlags]>,
) -> Option<BioTargetWindow> {
    let residues = construct_slice.residues();
    let seq_len_u16 = residues.len() as u16;
    if seq_len_u16 == 0 {
        return None;
    }
    let rec_start = crop.recommended_span.map_or(1, |s| s.start_1based());
    let rec_end = crop
        .recommended_span
        .map_or(seq_len_u16, |s| s.end_1based());
    let tc_start = cleavage.target_core_span.map_or(0, |s| s.start_1based());
    let tc_end = cleavage.target_core_span.map_or(0, |s| s.end_1based());
    let bio_s = if rec_start <= 1 && tc_start > 1 {
        tc_start
    } else {
        rec_start.max(1)
    };
    let bio_e = if rec_end >= seq_len_u16 && tc_end > 0 && tc_end < seq_len_u16 {
        tc_end
    } else {
        rec_end.min(seq_len_u16)
    };
    let bio_span = ConstructSpan1::from_raw_1based(bio_s, bio_e)?;
    let bio_s0 = usize::from(bio_span.start_1based() - 1).min(residues.len());
    let bio_e0 = usize::from(bio_span.end_1based()).min(residues.len());
    if bio_e0.saturating_sub(bio_s0) < MIN_FOLDED_CORE_AA + usize::from(MIN_TRIM_PER_TERMINUS_AA) {
        return None;
    }
    let (has_1d_nterm_idr, has_1d_cterm_idr) =
        detect_terminal_idr_candidates(&crop.topology_spans, surface_flags, bio_span);
    Some(BioTargetWindow {
        bio_span,
        bio_s0,
        bio_e0,
        has_1d_nterm_idr,
        has_1d_cterm_idr,
    })
}

fn detect_terminal_idr_candidates(
    spans: &[TopologySpanDto],
    surface_flags: Option<&[Residue3dFlags]>,
    bio_span: ConstructSpan1,
) -> (bool, bool) {
    let bio_s = bio_span.start_1based();
    let bio_e = bio_span.end_1based();
    let mut has_n = false;
    let mut has_c = false;
    for sp in spans {
        if sp.kind != TopologySpanKind::LowComplexityIdr {
            continue;
        }
        let s = sp.span.start_1based().max(bio_s);
        let e = sp.span.end_1based().min(bio_e);
        if e < s || e - s + 1 < MIN_TRIM_PER_TERMINUS_AA {
            continue;
        }
        if s <= bio_s.saturating_add(8) {
            has_n = true;
        }
        if e.saturating_add(8) >= bio_e {
            has_c = true;
        }
    }
    if let Some(flags) = surface_flags {
        let s0 = usize::from(bio_s - 1).min(flags.len());
        let e0 = usize::from(bio_e).min(flags.len());
        let min_term = usize::from(MIN_TRIM_PER_TERMINUS_AA);
        let mut q = s0;
        while q < e0 {
            if !flags[q].has(Residue3dFlags::CONFIRMED_DISORDER) {
                q += 1;
                continue;
            }
            let run_s0 = q;
            while q < e0 && flags[q].has(Residue3dFlags::CONFIRMED_DISORDER) {
                q += 1;
            }
            if q - run_s0 >= min_term {
                let run_s_1b = u16::try_from(run_s0 + 1).unwrap_or(u16::MAX);
                let run_e_1b = u16::try_from(q).unwrap_or(u16::MAX);
                if run_s_1b <= bio_s.saturating_add(8) {
                    has_n = true;
                }
                if run_e_1b.saturating_add(8) >= bio_e {
                    has_c = true;
                }
            }
        }
    }
    (has_n, has_c)
}

fn build_4layer_anchor_masks(
    input: &FourLayerCropInput<'_>,
    crop: &SolubleCoreCropDto,
    surface: &PreparedCrop3dSurface,
    win: &BioTargetWindow,
) -> AnchorMasks {
    let seq_len = input.construct_slice.len();
    let mut layer_bits = vec![0u8; seq_len];
    for (dst, &f) in layer_bits.iter_mut().zip(surface.flags.iter()) {
        if f.has(Residue3dFlags::FOLDED_3D) {
            *dst |= ANCHOR_FOLDED_3D;
        }
    }

    mark_cofactor_topology_and_interface_anchors(input, crop, surface, &mut layer_bits);
    let mut has_msa_layer = false;
    if surface.is_composite {
        for dom in input.admitted_domains {
            if let Some(evo) = dom.evo
                && evo.clade_profile.neff >= MIN_MSA_ANCHOR_NEFF
                && let Some(cols) = evo.aligned_cols
            {
                has_msa_layer = true;
                mark_msa_conserved_islands_with_map(
                    evo.clade_profile,
                    cols,
                    &dom.residue_map,
                    win,
                    &mut layer_bits,
                );
            }
        }
    } else if let (Some(clade), Some(cols)) = (input.clade_profile, input.aligned_query_cols)
        && clade.neff >= MIN_MSA_ANCHOR_NEFF
    {
        has_msa_layer = true;
        let id_map = DomainResidueMap::identity(seq_len);
        mark_msa_conserved_islands_with_map(clade, cols, &id_map, win, &mut layer_bits);
    }
    AnchorMasks {
        layer_bits,
        has_msa_layer,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Construct residue indices are validated <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn find_outermost_msa_island_span(
    layer_bits: &[u8],
    range_s0: usize,
    range_e0: usize,
    from_c_terminus: bool,
) -> Option<ConstructSpan1> {
    let hi = range_e0.min(layer_bits.len());
    if range_s0 >= hi {
        return None;
    }
    let slice = &layer_bits[range_s0..hi];
    let is_msa = |b: &u8| (*b & ANCHOR_MSA_ISLAND) != 0;
    let (island_s0, island_e0) = if from_c_terminus {
        let last_rel = slice.iter().rposition(is_msa)?;
        let mut first_rel = last_rel;
        while first_rel > 0 && is_msa(&slice[first_rel - 1]) {
            first_rel -= 1;
        }
        (range_s0 + first_rel, range_s0 + last_rel + 1)
    } else {
        let first_rel = slice.iter().position(is_msa)?;
        let mut last_rel = first_rel;
        while last_rel + 1 < slice.len() && is_msa(&slice[last_rel + 1]) {
            last_rel += 1;
        }
        (range_s0 + first_rel, range_s0 + last_rel + 1)
    };
    ConstructSpan1::from_raw_1based((island_s0 + 1) as u16, island_e0 as u16)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "anchor_idx0 and run bounds are validated < layer_bits.len() <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn resolve_partial_trim_stop_anchor(
    layer_bits: &[u8],
    anchor_idx0: usize,
    folded_3d_bound0: usize,
    is_cterm: bool,
) -> Option<PartialTrimStopAnchor> {
    if is_cterm {
        if anchor_idx0 <= folded_3d_bound0 {
            return None;
        }
    } else if anchor_idx0 >= folded_3d_bound0 {
        return None;
    }
    let bits = *layer_bits.get(anchor_idx0)?;
    if (bits & ANCHOR_FOLDED_3D) != 0 {
        return None;
    }
    let priority_bit = [
        ANCHOR_TM_HELIX,
        ANCHOR_QUATERNARY_INTERFACE,
        ANCHOR_COFACTOR_POCKET,
        ANCHOR_CORROBORATED_CORE,
        ANCHOR_COILED_COIL,
        ANCHOR_MSA_ISLAND,
    ]
    .into_iter()
    .find(|&bit| (bits & bit) != 0)?;

    let (run_s0, run_e0) = if is_cterm {
        let mut s0 = anchor_idx0;
        let min_s0 = folded_3d_bound0.saturating_add(1);
        while s0 > min_s0 && (layer_bits[s0 - 1] & priority_bit) != 0 {
            s0 -= 1;
        }
        (s0, anchor_idx0)
    } else {
        let mut e0 = anchor_idx0;
        let max_e0_excl = folded_3d_bound0.min(layer_bits.len());
        while e0 + 1 < max_e0_excl && (layer_bits[e0 + 1] & priority_bit) != 0 {
            e0 += 1;
        }
        (anchor_idx0, e0)
    };
    let span = ConstructSpan1::from_raw_1based((run_s0 + 1) as u16, (run_e0 + 1) as u16)?;
    match priority_bit {
        ANCHOR_TM_HELIX => Some(PartialTrimStopAnchor::TransmembraneHelix(span)),
        ANCHOR_QUATERNARY_INTERFACE => Some(PartialTrimStopAnchor::QuaternaryInterface(span)),
        ANCHOR_COFACTOR_POCKET => Some(PartialTrimStopAnchor::CofactorPocket(span)),
        ANCHOR_CORROBORATED_CORE => Some(PartialTrimStopAnchor::CorroboratedCore(span)),
        ANCHOR_COILED_COIL => Some(PartialTrimStopAnchor::CoiledCoil(span)),
        ANCHOR_MSA_ISLAND => Some(PartialTrimStopAnchor::MsaConservedIsland(span)),
        _ => None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "anchor0 < construct length <= u16::MAX"
)]
fn classify_terminus_rejection(
    win: &BioTargetWindow,
    masks: &AnchorMasks,
    bounds_3d: Option<(usize, usize)>,
    anchor0: usize,
    is_cterm: bool,
) -> TerminusCropRejection {
    if masks.has_msa_layer {
        let min_needed = usize::from(MIN_LOOP_CUSHION_AA) + usize::from(MIN_TRIM_PER_TERMINUS_AA);
        let msa_span = match bounds_3d {
            Some((first_3d, _))
                if !is_cterm
                    && anchor0 < first_3d
                    && first_3d.saturating_sub(win.bio_s0) >= min_needed =>
            {
                find_outermost_msa_island_span(&masks.layer_bits, win.bio_s0, first_3d, false)
            }
            Some((_, last_3d))
                if is_cterm
                    && anchor0 > last_3d
                    && win.bio_e0.saturating_sub(last_3d + 1) >= min_needed =>
            {
                find_outermost_msa_island_span(&masks.layer_bits, last_3d + 1, win.bio_e0, true)
            }
            None => {
                find_outermost_msa_island_span(&masks.layer_bits, win.bio_s0, win.bio_e0, is_cterm)
            }
            _ => None,
        };
        if let Some(span) = msa_span {
            return TerminusCropRejection::MsaConservedMotifAnchor { span };
        }
    }
    let anchor_1b = (anchor0 + 1) as u16;
    let has_overhang_budget = if is_cterm {
        let max_cand = win
            .bio_span
            .end_1based()
            .checked_sub(MIN_TRIM_PER_TERMINUS_AA);
        let min_cand_by_cushion = anchor_1b.saturating_add(MIN_LOOP_CUSHION_AA);
        max_cand.is_some_and(|mc| min_cand_by_cushion <= mc)
    } else {
        let min_cand = win
            .bio_span
            .start_1based()
            .saturating_add(MIN_TRIM_PER_TERMINUS_AA);
        let max_cand_by_cushion = anchor_1b.saturating_sub(MIN_LOOP_CUSHION_AA);
        min_cand <= max_cand_by_cushion
    };
    if has_overhang_budget {
        TerminusCropRejection::Moderate3dConfidenceOverhang
    } else {
        TerminusCropRejection::CoreAnchorWithinMinTrim
    }
}

fn resolve_no_trim_abstention_reason(
    win: &BioTargetWindow,
    masks: &AnchorMasks,
    first_anchor0: usize,
    last_anchor0: usize,
) -> (CropAbstentionKind, Cow<'static, str>) {
    let bounds_3d = find_anchored_core_bounds_with_mask(
        &masks.layer_bits,
        ANCHOR_NON_MSA_MASK,
        win.bio_s0,
        win.bio_e0,
    );
    let n_rej = win
        .has_1d_nterm_idr
        .then(|| classify_terminus_rejection(win, masks, bounds_3d, first_anchor0, false));
    let c_rej = win
        .has_1d_cterm_idr
        .then(|| classify_terminus_rejection(win, masks, bounds_3d, last_anchor0, true));
    let chosen = match (n_rej, c_rej) {
        (Some(n), Some(c)) => {
            if c.precedence() > n.precedence() {
                c
            } else {
                n
            }
        }
        (Some(n), None) => n,
        (None, Some(c)) => c,
        (None, None) => {
            let n = classify_terminus_rejection(win, masks, bounds_3d, first_anchor0, false);
            let c = classify_terminus_rejection(win, masks, bounds_3d, last_anchor0, true);
            if c.precedence() > n.precedence() {
                c
            } else {
                n
            }
        }
    };
    chosen.into_abstention()
}

fn mark_cofactor_topology_and_interface_anchors(
    input: &FourLayerCropInput<'_>,
    crop: &SolubleCoreCropDto,
    surface: &PreparedCrop3dSurface,
    layer_bits: &mut [u8],
) {
    let seq_len = layer_bits.len();
    if !surface.is_composite {
        for anchor in &input.spine.core.anchors {
            if !anchor.kind.is_compact_core_anchor() {
                continue;
            }
            let s0 = usize::from(anchor.core_start_pos().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(anchor.core_end_pos()).min(seq_len);
            for slot in &mut layer_bits[s0..e0] {
                *slot |= ANCHOR_CORROBORATED_CORE;
            }
        }
    }
    if surface.is_composite {
        for (q_idx, f) in surface.flags.iter().enumerate() {
            if f.has(Residue3dFlags::COFACTOR_POCKET) && q_idx < seq_len {
                let lo = q_idx.saturating_sub(2);
                let hi = (q_idx + 3).min(seq_len);
                for slot in &mut layer_bits[lo..hi] {
                    *slot |= ANCHOR_COFACTOR_POCKET;
                }
            }
        }
    } else {
        for (q_idx, &in_pocket) in input
            .spine
            .cofactor_pocket_mask
            .as_bool_slice()
            .iter()
            .enumerate()
        {
            if in_pocket && q_idx < seq_len {
                let lo = q_idx.saturating_sub(2);
                let hi = (q_idx + 3).min(seq_len);
                for slot in &mut layer_bits[lo..hi] {
                    *slot |= ANCHOR_COFACTOR_POCKET;
                }
            }
        }
    }
    for span in &crop.topology_spans {
        if span.kind == TopologySpanKind::CoiledCoil {
            let s0 = usize::from(span.span.start_1based() - 1).min(seq_len);
            let e0 = usize::from(span.span.end_1based()).min(seq_len);
            for slot in &mut layer_bits[s0..e0] {
                *slot |= ANCHOR_COILED_COIL;
            }
        } else if input.intent == ConstructCompartmentIntent::Membrane
            && span.kind == TopologySpanKind::TransmembraneHelix
        {
            let s0 = usize::from(span.span.start_1based() - 1).min(seq_len);
            let e0 = usize::from(span.span.end_1based()).min(seq_len);
            for slot in &mut layer_bits[s0..e0] {
                *slot |= ANCHOR_TM_HELIX;
            }
        }
    }
    for (q_idx, &in_iface) in input
        .spine
        .quaternary_interface_mask
        .as_bool_slice()
        .iter()
        .enumerate()
    {
        if !in_iface || q_idx >= seq_len {
            continue;
        }
        let pos_1b = u16::try_from(q_idx + 1).unwrap_or(u16::MAX);
        if !crop.is_soluble_tm_or_leader_exempt(pos_1b, input.intent) {
            layer_bits[q_idx] |= ANCHOR_QUATERNARY_INTERFACE;
        }
    }
}

/// Marks 5-column conserved MSA islands across `1..=N` domains strictly within each contiguous
/// [`DomainResidueSegment`] (`DomainResidueMap::identity(seq_len)` for `N = 1`, never bridging an
/// internal excision seam on `N >= 2`, upholding `INV-STAGE23-DOMAIN-MAP-TOTALITY` and `A-B` vs
/// `B-A` permutation symmetry).
#[expect(
    clippy::cast_precision_loss,
    reason = "MSA_ISLAND_WINDOW == 5 is exact in IEEE-754 f32"
)]
fn mark_msa_conserved_islands_with_map(
    clade: &CladeConservationProfile,
    aligned_local_cols: &[Option<CentroidCol0>],
    residue_map: &DomainResidueMap,
    win: &BioTargetWindow,
    layer_bits: &mut [u8],
) {
    let inv_w = 1.0_f32 / (MSA_ISLAND_WINDOW as f32);
    for seg in residue_map.segments() {
        let c_lo = seg.construct_start0.max(win.bio_s0);
        let c_hi = seg.construct_end0().min(win.bio_e0).min(layer_bits.len());
        if c_hi.saturating_sub(c_lo) < MSA_ISLAND_WINDOW {
            continue;
        }
        for q in c_lo..=(c_hi - MSA_ISLAND_WINDOW) {
            let local_base = seg.local_start0 + (q - seg.construct_start0);
            if local_base + MSA_ISLAND_WINDOW > aligned_local_cols.len() {
                break;
            }
            let mut sum_occ = 0.0_f32;
            let mut sum_ent = 0.0_f32;
            let mut all_mapped = true;
            for off in 0..MSA_ISLAND_WINDOW {
                let Some(col) = aligned_local_cols[local_base + off] else {
                    all_mapped = false;
                    break;
                };
                let Some(st) = clade.columns.get(col.as_usize()) else {
                    all_mapped = false;
                    break;
                };
                sum_occ += st.occupancy;
                sum_ent += st.shannon_entropy_bits;
            }
            if all_mapped
                && sum_occ * inv_w >= MIN_MSA_ISLAND_OCCUPANCY
                && sum_ent * inv_w <= MAX_MSA_ISLAND_ENTROPY_BITS
            {
                for slot in &mut layer_bits[q..(q + MSA_ISLAND_WINDOW)] {
                    *slot |= ANCHOR_MSA_ISLAND;
                }
            }
        }
    }
}

fn find_bitmask_extrema(
    layer_bits: &[u8],
    mask: u8,
    bio_s0: usize,
    bio_e0: usize,
) -> Option<(usize, usize)> {
    let slice = layer_bits.get(bio_s0..bio_e0)?;
    let first_rel = slice.iter().position(|&b| (b & mask) != 0)?;
    let last_rel = slice.iter().rposition(|&b| (b & mask) != 0)?;
    Some((bio_s0 + first_rel, bio_s0 + last_rel))
}

fn find_anchored_core_bounds_with_mask(
    layer_bits: &[u8],
    mask: u8,
    bio_s0: usize,
    bio_e0: usize,
) -> Option<(usize, usize)> {
    let (first0, last0) = find_bitmask_extrema(layer_bits, mask, bio_s0, bio_e0)?;
    (last0 + 1 - first0 >= MIN_FOLDED_CORE_AA).then_some((first0, last0))
}

fn detect_unmodeled_candidate_overhangs(
    flags: &[Residue3dFlags],
    win: &BioTargetWindow,
    first_anchor0: usize,
    last_anchor0: usize,
) -> (bool, bool) {
    let min_trim = usize::from(MIN_TRIM_PER_TERMINUS_AA);
    let unmodeled_n = first_anchor0.saturating_sub(win.bio_s0) >= min_trim
        && flags.get(win.bio_s0..first_anchor0).is_some_and(|sl| {
            sl.iter()
                .filter(|f| !f.has(Residue3dFlags::DISORDER_MODELED))
                .count()
                >= MAX_UNMODELED_OVERHANG_AA
        });
    let unmodeled_c = win.bio_e0.saturating_sub(last_anchor0 + 1) >= min_trim
        && flags.get((last_anchor0 + 1)..win.bio_e0).is_some_and(|sl| {
            sl.iter()
                .filter(|f| !f.has(Residue3dFlags::DISORDER_MODELED))
                .count()
                >= MAX_UNMODELED_OVERHANG_AA
        });
    (unmodeled_n, unmodeled_c)
}

fn is_overhang_predominantly_mobile(flags: &[Residue3dFlags], s0: usize, e0: usize) -> bool {
    if e0 <= s0 {
        return false;
    }
    let mut modeled = 0usize;
    let mut mobile = 0usize;
    for f in &flags[s0..e0.min(flags.len())] {
        if f.has(Residue3dFlags::DISORDER_MODELED) {
            modeled += 1;
            if f.has(Residue3dFlags::MOBILE_3D) {
                mobile += 1;
            }
        }
    }
    modeled > 0 && mobile * 10 >= modeled * 7
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "first_anchor0 < residues.len() <= u16::MAX"
)]
fn select_nterm_3d_crop_pos(
    residues: &[Residue],
    flags: &[Residue3dFlags],
    win: &BioTargetWindow,
    first_anchor0: usize,
) -> Option<u16> {
    let first_anchor_1b = (first_anchor0 + 1) as u16;
    let min_cand = win
        .bio_span
        .start_1based()
        .saturating_add(MIN_TRIM_PER_TERMINUS_AA);
    let max_cand_by_cushion = first_anchor_1b.saturating_sub(MIN_LOOP_CUSHION_AA);
    if min_cand > max_cand_by_cushion {
        return None;
    }
    let nominal = first_anchor_1b.saturating_sub(NOMINAL_LOOP_CUSHION_AA);
    let overhang_check_e0 = usize::from(nominal.max(min_cand) - 1);
    if !is_overhang_predominantly_mobile(flags, win.bio_s0, overhang_check_e0) {
        return None;
    }

    let lo = first_anchor_1b
        .saturating_sub(MAX_LOOP_CUSHION_AA)
        .max(nominal.saturating_sub(MICRO_SNAP_RADIUS_AA))
        .max(min_cand);
    let hi = max_cand_by_cushion.min(nominal.saturating_add(MICRO_SNAP_RADIUS_AA));
    (lo..=hi).min_by_key(|&cand_1b| {
        (
            score_nterm_cut_candidate(residues, cand_1b, nominal),
            cand_1b,
        )
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "last_anchor0 < residues.len() <= u16::MAX"
)]
fn select_cterm_3d_crop_pos(
    residues: &[Residue],
    flags: &[Residue3dFlags],
    win: &BioTargetWindow,
    last_anchor0: usize,
) -> Option<u16> {
    let last_anchor_1b = (last_anchor0 + 1) as u16;
    let max_cand = win
        .bio_span
        .end_1based()
        .checked_sub(MIN_TRIM_PER_TERMINUS_AA)?;
    let min_cand_by_cushion = last_anchor_1b.saturating_add(MIN_LOOP_CUSHION_AA);
    if min_cand_by_cushion > max_cand {
        return None;
    }
    let nominal = last_anchor_1b.saturating_add(NOMINAL_LOOP_CUSHION_AA);
    let overhang_check_s0 = usize::from(nominal.min(max_cand)).min(win.bio_e0);
    if !is_overhang_predominantly_mobile(flags, overhang_check_s0, win.bio_e0) {
        return None;
    }

    let lo = min_cand_by_cushion.max(nominal.saturating_sub(MICRO_SNAP_RADIUS_AA));
    let hi = last_anchor_1b
        .saturating_add(MAX_LOOP_CUSHION_AA)
        .min(nominal.saturating_add(MICRO_SNAP_RADIUS_AA))
        .min(max_cand);
    (lo..=hi).min_by_key(|&cand_1b| {
        (
            score_cterm_cut_candidate(residues, cand_1b, nominal),
            core::cmp::Reverse(cand_1b),
        )
    })
}

/// Derives the N-terminal micro-snap `P1'` destabilization penalty directly from
/// `pvault_core::biophysics::n_degron` (`INV-CROP-NDEGRON-SSOT-1`), penalizing
/// prokaryotic/eukaryotic primary N-degrons (including eukaryotic `UBR1/2` Type-1 `His`)
/// and reactive free N-terminal `Cys` identically at `100`.
#[inline]
const fn nterm_p1_prime_penalty(r1: Residue) -> u32 {
    if matches!(r1, Residue::C) {
        return 100;
    }
    if !r1.is_canonical() {
        return 40;
    }
    let ecoli = classify_ecoli_exposed_n_terminus(r1).tier;
    let euk = classify_eukaryotic_exposed_n_terminus(r1).tier;
    if matches!(ecoli, NDegronStabilityTier::DestabilizingPrimary)
        || matches!(euk, NDegronStabilityTier::DestabilizingPrimary)
    {
        100
    } else if matches!(euk, NDegronStabilityTier::Gid4ProlineDegron) {
        90
    } else if matches!(
        ecoli,
        NDegronStabilityTier::DestabilizingSecondary | NDegronStabilityTier::DestabilizingTertiary
    ) || matches!(
        euk,
        NDegronStabilityTier::DestabilizingSecondary | NDegronStabilityTier::DestabilizingTertiary
    ) {
        60
    } else if matches!(r1, Residue::V | Residue::M) {
        15
    } else {
        0
    }
}

pub(crate) fn score_nterm_cut_candidate(
    residues: &[Residue],
    cand_1b: u16,
    nominal_1b: u16,
) -> u32 {
    let s0 = usize::from(cand_1b.saturating_sub(1));
    let Some(&r1) = residues.get(s0) else {
        return u32::MAX / 2;
    };
    let r2 = residues.get(s0 + 1).copied();
    let mut penalty = nterm_p1_prime_penalty(r1);
    if r2 == Some(Residue::P) {
        penalty += 80;
    }
    penalty + 2 * u32::from(cand_1b.abs_diff(nominal_1b))
}

fn score_cterm_cut_candidate(residues: &[Residue], cand_1b: u16, nominal_1b: u16) -> u32 {
    let e0 = usize::from(cand_1b.saturating_sub(1));
    let Some(&rc) = residues.get(e0) else {
        return u32::MAX / 2;
    };
    let rc_prev = e0.checked_sub(1).and_then(|p| residues.get(p).copied());
    let mut penalty = match rc {
        Residue::F
        | Residue::I
        | Residue::L
        | Residue::V
        | Residue::W
        | Residue::Y
        | Residue::C => 80u32,
        Residue::P
        | Residue::B
        | Residue::Z
        | Residue::J
        | Residue::U
        | Residue::O
        | Residue::X => 30,
        Residue::M => 25,
        Residue::A
        | Residue::D
        | Residue::E
        | Residue::G
        | Residue::H
        | Residue::K
        | Residue::N
        | Residue::Q
        | Residue::R
        | Residue::S
        | Residue::T => 0,
    };
    if matches!(
        rc_prev,
        Some(Residue::F | Residue::I | Residue::L | Residue::V | Residue::W | Residue::Y)
    ) {
        penalty += 20;
    }
    penalty + 2 * u32::from(cand_1b.abs_diff(nominal_1b))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Construct sequence length <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn apply_validated_3d_trims(
    construct_slice: PolypeptideSlice<'_>,
    crop: &mut SolubleCoreCropDto,
    win: &BioTargetWindow,
    (n_trim, c_trim): (Option<u16>, Option<u16>),
    stop_reasons: &TrimStopReasons,
) {
    let residues = construct_slice.residues();
    let seq_len_u16 = residues.len() as u16;
    if seq_len_u16 == 0 {
        return;
    }
    let rec_start = crop.recommended_span.map_or(1, |s| s.start_1based());
    let rec_end = crop
        .recommended_span
        .map_or(seq_len_u16, |s| s.end_1based());
    let new_start = n_trim.unwrap_or(rec_start);
    let new_end = c_trim.unwrap_or(rec_end);
    if new_end < new_start || usize::from(new_end - new_start) + 1 < MIN_FOLDED_CORE_AA {
        return;
    }
    let Some(new_span) = pvault_core::types::ConstructSpan1::from_raw_1based(new_start, new_end)
    else {
        return;
    };
    if let Some(ns) = n_trim {
        let stop_suffix = stop_reasons
            .nterm
            .map_or_else(String::new, PartialTrimStopAnchor::format_suffix);
        crop.rationale.push(format!(
            "Trimmed 3D-disordered N-terminal overhang (aa {}..{}) with loop-cushioned micro-snap at {}{}{stop_suffix}",
            win.bio_span.start_1based(),
            ns.saturating_sub(1),
            residues[usize::from(ns - 1)].to_char(),
            ns,
        ));
    }
    if let Some(ce) = c_trim {
        let stop_suffix = stop_reasons
            .cterm
            .map_or_else(String::new, PartialTrimStopAnchor::format_suffix);
        crop.rationale.push(format!(
            "Trimmed 3D-disordered C-terminal overhang (aa {}..{}) with loop-cushioned micro-snap at {}{}{stop_suffix}",
            ce.saturating_add(1),
            win.bio_span.end_1based(),
            residues[usize::from(ce - 1)].to_char(),
            ce,
        ));
    }
    crop.recommended_span = Some(new_span);
    crop.trimmed_n_term_residues = new_start.saturating_sub(1);
    crop.trimmed_c_term_residues = seq_len_u16.saturating_sub(new_end);
    crop.crop_applied = new_start > 1 || new_end < seq_len_u16;
    crop.populate_removed_functional_motifs(construct_slice);
}

fn build_3d_structured_mask_with_ctx(
    seq_len: usize,
    track: DisorderTemplateTrack<'_>,
    disorder_ctx: Prepared3dDisorderContext<'_>,
    corroborated_3d_anchors: &[ProtectedCoreAnchor],
    interchain_3d_mask: Option<&[bool]>,
) -> Vec<bool> {
    let mut is_3d_structured = vec![false; seq_len];
    let p3d_ctx = track.disorder_p3d;
    let proj = track.disorder_proj;
    let atoms_len = p3d_ctx.atoms0.len();
    if seq_len == 0 || atoms_len == 0 {
        return is_3d_structured;
    }
    let quality = p3d_ctx.quality_track();

    if disorder_ctx.fold_authority == GlobularFoldAuthority::GlobularCompact {
        if !matches!(quality, PerResidue3dQuality::Unannotated) {
            visit_globular_structured_run_construct_positions(
                atoms_len,
                quality,
                disorder_ctx.exp_z,
                proj,
                seq_len,
                |q0| is_3d_structured[q0] = true,
            );
        }
        for (a_idx, &is_lr) in disorder_ctx.lr_atom_mask.iter().enumerate() {
            if is_lr
                && let Some(q0) = proj.atom_to_construct_usize(a_idx)
                && q0 < seq_len
            {
                is_3d_structured[q0] = true;
            }
        }
    }

    visit_3d_structured_overlay_positions(
        seq_len,
        track,
        corroborated_3d_anchors,
        interchain_3d_mask,
        |q0| is_3d_structured[q0] = true,
    );
    is_3d_structured
}

/// Subtracts purely 3D-modeled structured positions from 1D `SEG-20` `LowComplexityIdr` spans
/// (`INV-SCI-IDR-3D-REFUTE-1`, `INV-AUDIT-PARITY-3`, `INV-3D-DUAL-TRACK-COFACTOR-PROJECTION-3`).
///
/// Marks `is_3d_structured[q] = true` strictly where `q` is modeled AND belongs to a
/// `>= 4`-residue globular structured run (when per-residue pLDDT / $B'$-factor quality is
/// annotated AND reconciled [`GlobularFoldAuthority::GlobularCompact`] holds), a long-range
/// $C_\alpha$ tertiary contact ($d_{C_\alpha} < 8.0\text{ \AA}$, $|i - j| \ge 12$), or a
/// 3D-corroborated metal/disulfide/cofactor/interchain atom contact — **excluding** 1D MSA
/// conserved islands and unmodeled 1D coiled-coils so `pLDDT < 50` disordered `SLiMs` remain
/// reported as `LowComplexityIdr`. Retains only contiguous unrefuted sub-spans `>= 20 aa`.
pub(super) fn subtract_3d_modeled_structured_from_idr_spans(
    crop: &mut SolubleCoreCropDto,
    seq_len: usize,
    track: DisorderTemplateTrack<'_>,
    corroborated_3d_anchors: &[ProtectedCoreAnchor],
    interchain_3d_mask: Option<&[bool]>,
) {
    if seq_len == 0
        || !crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::LowComplexityIdr)
    {
        return;
    }
    let disorder_ctx = Prepared3dDisorderContext::build(track.disorder_p3d);
    let is_3d_structured = build_3d_structured_mask_with_ctx(
        seq_len,
        track,
        disorder_ctx,
        corroborated_3d_anchors,
        interchain_3d_mask,
    );
    let structured_view = StructuredMaskRef::Bools(&is_3d_structured);
    if !structured_view.any() {
        return;
    }
    retain_unrefuted_idr_subspans(&mut crop.topology_spans, structured_view, seq_len);
}

fn retain_unrefuted_idr_subspans(
    spans: &mut Vec<TopologySpanDto>,
    refuted_mask: StructuredMaskRef<'_>,
    seq_len: usize,
) {
    let mut updated = Vec::with_capacity(spans.len());
    for span in spans.iter() {
        if span.kind != TopologySpanKind::LowComplexityIdr
            || span.provenance == Some(DisorderSpanProvenance::Confirmed3d)
        {
            updated.push(*span);
            continue;
        }
        let s0 = usize::from(span.span.start_1based() - 1).min(seq_len);
        let e0 = usize::from(span.span.end_1based()).min(seq_len);
        let mut run_s0 = s0;
        while run_s0 < e0 {
            if refuted_mask.is_structured(run_s0) {
                run_s0 += 1;
                continue;
            }
            let mut run_e0 = run_s0 + 1;
            while run_e0 < e0 && !refuted_mask.is_structured(run_e0) {
                run_e0 += 1;
            }
            if run_e0 - run_s0 >= 20
                && let Some(sub_span) = pvault_core::types::ConstructSpan1::from_raw_1based(
                    u16::try_from(run_s0 + 1).unwrap_or(u16::MAX),
                    u16::try_from(run_e0).unwrap_or(u16::MAX),
                )
            {
                updated.push(TopologySpanDto {
                    span: sub_span,
                    ..*span
                });
            }
            run_s0 = run_e0;
        }
    }
    *spans = updated;
}

/// Builds a construct-frame exclusion mask over TM helices, `CoiledCoil` spans, corroborated 3D
/// metal/disulfide anchors, vetted cofactor contact pockets (`±2 aa`), and inter-chain 3D
/// interfaces so synthesized `Confirmed3d` disorder spans never overlap structured or exempt
/// anchors (`INV-COF-SSOT-1`).
fn build_3d_disorder_anchor_exclude_mask(
    crop: &SolubleCoreCropDto,
    vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'_>,
    corroborated_3d_anchors: &[ProtectedCoreAnchor],
    interchain_3d_mask: Option<&[bool]>,
    seq_len: usize,
) -> Vec<bool> {
    let mut excluded = vec![false; seq_len];
    for span in &crop.topology_spans {
        if matches!(
            span.kind,
            TopologySpanKind::TransmembraneHelix | TopologySpanKind::CoiledCoil
        ) {
            let s0 = usize::from(span.span.start_1based() - 1).min(seq_len);
            let e0 = usize::from(span.span.end_1based()).min(seq_len);
            if e0 > s0 {
                excluded[s0..e0].fill(true);
            }
        }
    }
    for anchor in corroborated_3d_anchors {
        if !anchor.kind.is_compact_core_anchor() {
            continue;
        }
        let s0 = usize::from(anchor.core_start_pos().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(anchor.core_end_pos()).min(seq_len);
        if e0 > s0 {
            excluded[s0..e0].fill(true);
        }
    }
    for &vetted_q0 in vetted_cofactor_contacts.as_slice() {
        let q_idx = usize::from(vetted_q0);
        if q_idx < seq_len {
            let lo = q_idx.saturating_sub(2);
            let hi = (q_idx + 3).min(seq_len);
            if hi > lo {
                excluded[lo..hi].fill(true);
            }
        }
    }
    if let Some(ic_mask) = interchain_3d_mask {
        for (dst, &in_ic) in excluded.iter_mut().zip(ic_mask.iter()) {
            if in_ic {
                *dst = true;
            }
        }
    }
    excluded
}

/// Marks internal unmapped construct runs bounded by mapped flanking PDB atoms `(a_left, a_right)`
/// as `Confirmed3d` strictly when `PV3DGAP1` missing density proves proportional missing density
/// (`M_gap >= 20`, `A_unaligned * 5 <= L_unmapped`, and `M_gap * 10 >= L_unmapped * 7`), keeping
/// terminal overhangs, engineered construct insertions, and discontinuous internal excision seams
/// (`INV-STAGE23-DOMAIN-MAP-TOTALITY`) `Fallback1dUnobserved` (`INV-4`).
fn mark_experimental_pdb_verified_gap_runs(
    proj: &AtomConstructProjection,
    gap_runs: &[pvault_3d::PolymerGapRun],
    excluded: &[bool],
    confirmed_mask: &mut [bool],
    residue_map: Option<&DomainResidueMap>,
) {
    let seq_len = confirmed_mask.len();
    if gap_runs.is_empty() || seq_len < 20 {
        return;
    }
    let mut q = 0usize;
    while q < seq_len {
        if proj.construct_to_atom_usize(q).is_some() {
            q += 1;
            continue;
        }
        let q_start = q;
        while q < seq_len && proj.construct_to_atom_usize(q).is_none() {
            q += 1;
        }
        let q_end = q;
        let l_unmapped = q_end - q_start;
        // Strictly internal: require mapped left flank AND mapped right flank within the same
        // contiguous `DomainResidueSegment` (never bridging across an internal excision seam).
        if l_unmapped < 20 || q_start == 0 || q_end >= seq_len {
            continue;
        }
        if let Some(rm) = residue_map
            && !rm.are_contiguous_in_construct(q_start - 1, q_end)
        {
            continue;
        }
        let (Some(a_left), Some(a_right)) = (
            proj.construct_to_atom_usize(q_start - 1),
            proj.construct_to_atom_usize(q_end),
        ) else {
            continue;
        };
        if a_right <= a_left {
            continue;
        }
        let a_unaligned = (a_right - a_left).saturating_sub(1);
        if a_unaligned.saturating_mul(5) > l_unmapped {
            continue;
        }
        let m_gap: usize = gap_runs
            .iter()
            .filter(|g| {
                let idx = usize::from(g.atom_idx);
                idx > a_left && idx <= a_right
            })
            .map(|g| usize::from(g.missing_residues))
            .sum();
        if m_gap >= 20 && m_gap.saturating_mul(10) >= l_unmapped.saturating_mul(7) {
            for pos in q_start..q_end {
                if !excluded[pos] {
                    confirmed_mask[pos] = true;
                }
            }
        }
    }
}

/// Marks terminal unmapped construct overhangs adjacent to the modeled PDB chain termini as
/// `Confirmed3d` strictly when crystallized construct `SEQRES` proves `>= 15 aa`
/// (`MIN_TRIM_PER_TERMINUS_AA`) of unmodeled missing density at that terminus, bounded to the
/// `SEQRES`-verified adjacent span so upstream/downstream engineered tags beyond `SEQRES`,
/// internal composite domain boundaries, and truncated PDB constructs remain `Fallback1d`
/// (`INV-2`, `INV-4`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
fn mark_experimental_pdb_verified_terminal_seqres_overhangs(
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    excluded: &[bool],
    confirmed_mask: &mut [bool],
    domain_bounds: Option<(&DomainResidueMap, usize)>,
) {
    let seq_len = confirmed_mask.len();
    let atoms_len = p3d_ctx.atoms0.len();
    let min_term = usize::from(MIN_TRIM_PER_TERMINUS_AA);
    if seq_len < min_term || atoms_len == 0 {
        return;
    }
    let touches_n_terminus = domain_bounds.is_none_or(|(rm, _)| {
        rm.segments()
            .first()
            .is_some_and(|seg| seg.construct_start0 == 0)
    });
    let touches_c_terminus = domain_bounds.is_none_or(|(rm, full_len)| {
        rm.segments()
            .last()
            .is_some_and(|seg| seg.construct_end0() == full_len)
    });
    let seqres_n_lead = usize::from(p3d_ctx.resolved_3d.seqres_n_lead);
    if touches_n_terminus
        && seqres_n_lead >= min_term
        && let Some(q_first) = proj
            .construct_to_atom
            .iter()
            .take(seq_len)
            .position(Option::is_some)
        && proj.construct_to_atom_usize(q_first) == Some(0)
    {
        let verified_n = q_first.min(seqres_n_lead);
        if verified_n >= min_term {
            for pos in (q_first - verified_n)..q_first {
                if !excluded[pos] {
                    confirmed_mask[pos] = true;
                }
            }
        }
    }
    let seqres_c_tail = usize::from(p3d_ctx.resolved_3d.seqres_c_tail);
    if touches_c_terminus
        && seqres_c_tail >= min_term
        && let Some(q_last) = proj
            .construct_to_atom
            .iter()
            .take(seq_len)
            .rposition(Option::is_some)
        && proj.construct_to_atom_usize(q_last) == Some(atoms_len - 1)
    {
        let rem_c = seq_len.saturating_sub(q_last + 1);
        let verified_c = rem_c.min(seqres_c_tail);
        if verified_c >= min_term {
            for pos in (q_last + 1)..(q_last + 1 + verified_c) {
                if !excluded[pos] {
                    confirmed_mask[pos] = true;
                }
            }
        }
    }
}

/// Bridges internal `<= 3 aa` (`IDR_UNION_GAP_BRIDGE_RESIDUES`, Kabsch & Sander 1983 DSSP
/// `>= 4 aa` secondary-structure floor) un-excluded, non-structured micro-gaps inside
/// `confirmed_mask` (`INV-1`).
fn bridge_confirmed_3d_micro_gaps(
    confirmed_mask: &mut [bool],
    excluded: &[bool],
    is_3d_structured: StructuredMaskRef<'_>,
) {
    let seq_len = confirmed_mask.len();
    let max_gap = usize::from(IDR_UNION_GAP_BRIDGE_RESIDUES);
    let mut q = 0usize;
    while q < seq_len {
        if confirmed_mask[q] {
            q += 1;
            continue;
        }
        let gap_s = q;
        while q < seq_len && !confirmed_mask[q] {
            q += 1;
        }
        let gap_e = q;
        let gap_len = gap_e - gap_s;
        if gap_s > 0
            && gap_e < seq_len
            && gap_len <= max_gap
            && confirmed_mask[gap_s - 1]
            && confirmed_mask[gap_e]
            && (gap_s..gap_e).all(|p| !excluded[p] && !is_3d_structured.is_structured(p))
        {
            confirmed_mask[gap_s..gap_e].fill(true);
        }
    }
}

#[derive(Copy, Clone)]
struct CompositeDisorderDomainContext<'a> {
    residue_map: &'a DomainResidueMap,
    full_construct_len: usize,
    local_excluded: &'a [bool],
}

struct Confirmed3dDisorderInput<'a> {
    crop: &'a SolubleCoreCropDto,
    seq_len: usize,
    track: DisorderTemplateTrack<'a>,
    disorder_ctx: Prepared3dDisorderContext<'a>,
    corroborated_3d_anchors: &'a [ProtectedCoreAnchor],
    interchain_3d_mask: Option<&'a [bool]>,
    is_3d_structured: StructuredMaskRef<'a>,
    domain_context: Option<CompositeDisorderDomainContext<'a>>,
}

fn mark_confirmed_3d_quality_disorder_mask(
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    disorder_ctx: Prepared3dDisorderContext<'_>,
    excluded: &[bool],
    domain_context: Option<CompositeDisorderDomainContext<'_>>,
    confirmed_mask: &mut [bool],
) {
    let seq_len = confirmed_mask.len();
    let is_non_globular = disorder_ctx.fold_authority == GlobularFoldAuthority::NonGlobularExtended;
    let has_globular_lr_contact = |a_idx: usize| -> bool {
        !is_non_globular
            && disorder_ctx
                .lr_atom_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false)
    };
    match p3d_ctx.quality_track() {
        PerResidue3dQuality::PredictedPlddt(plddts) => {
            for (q_idx, opt_a) in proj.construct_to_atom.iter().enumerate().take(seq_len) {
                if excluded[q_idx] {
                    continue;
                }
                if let Some(a0) = *opt_a
                    && let a_idx = a0.as_usize()
                    && plddts.get(a_idx).is_some_and(|&p| p < 50)
                    && !has_globular_lr_contact(a_idx)
                {
                    confirmed_mask[q_idx] = true;
                }
            }
        }
        PerResidue3dQuality::ExperimentalHalfBFactor(half_bs) => {
            let exp_z = disorder_ctx.exp_z.unwrap_or(&[]);
            for (q_idx, opt_a) in proj.construct_to_atom.iter().enumerate().take(seq_len) {
                if excluded[q_idx] {
                    continue;
                }
                if let Some(a0) = *opt_a
                    && let a_idx = a0.as_usize()
                    && !has_globular_lr_contact(a_idx)
                    && exp_z.get(a_idx).is_some_and(|&z| z > 3.5)
                    && half_bs
                        .get(a_idx)
                        .is_some_and(|&hb| f32::from(hb) * 0.5 >= 80.0)
                {
                    confirmed_mask[q_idx] = true;
                }
            }
            let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
            mark_experimental_pdb_verified_gap_runs(
                proj,
                gap_runs,
                excluded,
                confirmed_mask,
                domain_context.map(|c| c.residue_map),
            );
            mark_experimental_pdb_verified_terminal_seqres_overhangs(
                p3d_ctx,
                proj,
                excluded,
                confirmed_mask,
                domain_context.map(|c| (c.residue_map, c.full_construct_len)),
            );
        }
        PerResidue3dQuality::Unannotated => {}
    }
}

fn build_confirmed_3d_disorder_mask(input: &Confirmed3dDisorderInput<'_>) -> Vec<bool> {
    let Confirmed3dDisorderInput {
        crop,
        seq_len,
        track,
        disorder_ctx,
        corroborated_3d_anchors,
        interchain_3d_mask,
        is_3d_structured,
        domain_context,
    } = *input;
    let p3d_ctx = track.disorder_p3d;
    let proj = track.disorder_proj;
    let mut confirmed_mask = vec![false; seq_len];
    if seq_len < usize::from(MIN_TRIM_PER_TERMINUS_AA) || p3d_ctx.atoms0.is_empty() {
        return confirmed_mask;
    }
    let is_non_globular = disorder_ctx.fold_authority == GlobularFoldAuthority::NonGlobularExtended;
    if matches!(p3d_ctx.quality_track(), PerResidue3dQuality::Unannotated) && !is_non_globular {
        return confirmed_mask;
    }
    let owned_excluded;
    let excluded: &[bool] = if let Some(ctx) = domain_context {
        ctx.local_excluded
    } else {
        owned_excluded = build_3d_disorder_anchor_exclude_mask(
            crop,
            track.vetted_cofactor_contacts,
            corroborated_3d_anchors,
            interchain_3d_mask,
            seq_len,
        );
        &owned_excluded
    };

    mark_confirmed_3d_quality_disorder_mask(
        p3d_ctx,
        proj,
        disorder_ctx,
        excluded,
        domain_context,
        &mut confirmed_mask,
    );

    if is_non_globular {
        let modeled_in_construct = proj
            .construct_to_atom
            .iter()
            .take(seq_len)
            .filter(|a| a.is_some())
            .count();
        if modeled_in_construct.saturating_mul(10) >= seq_len.saturating_mul(7) {
            for (q_idx, opt_a) in proj.construct_to_atom.iter().enumerate().take(seq_len) {
                if !excluded[q_idx] && !is_3d_structured.is_structured(q_idx) && opt_a.is_some() {
                    confirmed_mask[q_idx] = true;
                }
            }
        }
    }

    if domain_context.is_none() {
        bridge_confirmed_3d_micro_gaps(&mut confirmed_mask, excluded, is_3d_structured);
    }
    confirmed_mask
}

fn apply_confirmed_3d_idr_spans_from_flags(
    crop: &mut SolubleCoreCropDto,
    flags: &[Residue3dFlags],
) -> Vec<ConstructSpan1> {
    let confirmed_mask: Vec<bool> = flags
        .iter()
        .map(|f| f.has(Residue3dFlags::CONFIRMED_DISORDER))
        .collect();
    let confirmed = apply_confirmed_3d_idr_spans(crop, &confirmed_mask);
    // Stamp `Moderate3dWith1dSignal` on any remaining 1D-fallback IDR span that is `>= 90%`
    // covered by a modeled 3D template (`INV-TRUST-IDR-PROVENANCE-1`) so structured
    // `topology_spans[].provenance` agrees with the moderate-confidence diagnostic prose.
    let seq_len = flags.len();
    for sp in &mut crop.topology_spans {
        if sp.kind == TopologySpanKind::LowComplexityIdr
            && sp.provenance == Some(DisorderSpanProvenance::Fallback1d)
        {
            let s0 = usize::from(sp.span.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(sp.span.end_1based()).min(seq_len);
            if e0 > s0 {
                let len = e0 - s0;
                let modeled = flags[s0..e0]
                    .iter()
                    .filter(|f| f.has(Residue3dFlags::ANY_TRACK_MODELED))
                    .count();
                if modeled.saturating_mul(10) >= len.saturating_mul(9) {
                    sp.provenance = Some(DisorderSpanProvenance::Moderate3dWith1dSignal);
                }
            }
        }
    }
    confirmed
}

fn apply_confirmed_3d_idr_spans(
    crop: &mut SolubleCoreCropDto,
    confirmed_mask: &[bool],
) -> Vec<ConstructSpan1> {
    let seq_len = confirmed_mask.len();
    let min_term = usize::from(MIN_TRIM_PER_TERMINUS_AA);
    let rec_bounds = crop
        .crop_applied
        .then_some(crop.recommended_span)
        .flatten()
        .map(|s| {
            (
                usize::from(s.start_1based() - 1),
                usize::from(s.end_1based()),
            )
        });
    let mut confirmed_spans = Vec::new();
    let mut q = 0usize;
    while q < seq_len {
        if !confirmed_mask[q] {
            q += 1;
            continue;
        }
        let s0 = q;
        while q < seq_len && confirmed_mask[q] {
            q += 1;
        }
        let touches_excised_overhang = rec_bounds.is_some_and(|(rs0, re0)| s0 < rs0 || q > re0);
        let min_len = if s0 == 0 || q == seq_len || touches_excised_overhang {
            min_term
        } else {
            20
        };
        if q - s0 >= min_len
            && let Some(span) = ConstructSpan1::from_raw_1based(
                u16::try_from(s0 + 1).unwrap_or(u16::MAX),
                u16::try_from(q).unwrap_or(u16::MAX),
            )
        {
            confirmed_spans.push(span);
        }
    }
    if confirmed_spans.is_empty() {
        return confirmed_spans;
    }

    // Strict `Confirmed3d` per-residue precedence over `Fallback1d` regardless of `peak_score`
    // (`INV-1`): subtract all residues covered by emitted `Confirmed3d` spans before inserting them.
    let mut emitted_mask = vec![false; seq_len];
    for &span in &confirmed_spans {
        let s0 = usize::from(span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(span.end_1based()).min(seq_len);
        if s0 < e0 {
            emitted_mask[s0..e0].fill(true);
        }
    }
    retain_unrefuted_idr_subspans(
        &mut crop.topology_spans,
        StructuredMaskRef::Bools(&emitted_mask),
        seq_len,
    );
    for &span in &confirmed_spans {
        crop.topology_spans.push(TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span,
            peak_score: 1.0,
            heptad_stutters: None,
            oligomer_state: None,
            provenance: Some(DisorderSpanProvenance::Confirmed3d),
        });
    }
    crop.topology_spans
        .sort_by_key(|s| (s.span.start_1based(), s.span.end_1based(), s.kind as u8));
    confirmed_spans
}

/// Minimum number of excised protected quaternary interface residues required to warn that a
/// soluble-core crop disrupts oligomer assembly.
const CROP_DISRUPTS_OLIGOMER_MIN_RESIDUES: usize = 3;

/// Stage-3 quaternary interface crop disruption finding evaluated out of `quaternary_interface_mask`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CropInterfaceDisruption {
    pub(crate) rec_span: ConstructSpan1,
    pub(crate) removed_count: usize,
    pub(crate) span: Option<ConstructSpan1>,
    pub(crate) has_excised_coiled_coil: bool,
}

/// Evaluates whether a recommended soluble-core crop excises `>= 3` protected quaternary interface
/// residues outside soluble/TM/leader exemptions.
#[must_use]
pub(crate) fn evaluate_crop_interface_disruption(
    chain: &crate::dto::ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    crop_decision: &crate::chain_eval::CropDecision,
    quaternary_interface_mask: pvault_core::types::FrameMaskRef<'_, pvault_core::types::Construct>,
) -> Option<CropInterfaceDisruption> {
    let crop = chain.soluble_core_crop.as_ref()?;
    let crate::chain_eval::CropDecision::Recommended { span: rec_span, .. } = *crop_decision else {
        return None;
    };
    if quaternary_interface_mask.is_empty() {
        return None;
    }
    let s0 = usize::from(rec_span.start_1based() - 1);
    let e0 = usize::from(rec_span.end_1based()).min(quaternary_interface_mask.len());
    let mut removed_count = 0usize;
    let mut first_removed_1based = 0u16;
    let mut last_removed_1based = 0u16;
    for (idx, &m) in quaternary_interface_mask.as_bool_slice().iter().enumerate() {
        if !m || (idx >= s0 && idx < e0) {
            continue;
        }
        let pos_1based = u16::try_from(idx + 1).unwrap_or(u16::MAX);
        if crop.is_soluble_tm_or_leader_exempt(pos_1based, intent) {
            continue;
        }
        if removed_count == 0 {
            first_removed_1based = pos_1based;
        }
        last_removed_1based = pos_1based;
        removed_count += 1;
    }
    if removed_count < CROP_DISRUPTS_OLIGOMER_MIN_RESIDUES {
        return None;
    }
    let has_excised_coiled_coil =
        chain.coiled_coils > 0 && crop.has_excised_coiled_coil_span(chain.seq_len);
    Some(CropInterfaceDisruption {
        rec_span,
        removed_count,
        span: ConstructSpan1::from_raw_1based(first_removed_1based, last_removed_1based),
        has_excised_coiled_coil,
    })
}

/// Closed 1-byte IDR locus classification relative to the active biological window and crop decision.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum IdrLocusKind {
    ExcisedTerminal = 1,
    RetainedInternalWithinCrop = 2,
    RetainedFullLength = 3,
    RetainedTerminalAbstained = 4,
}

const _: () = assert!(core::mem::size_of::<IdrLocusKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<IdrLocusKind>>() == 1);

/// Resolves the active biological window in full-length 1-based construct coordinates
/// (`ConstructSpan1`), aligned with [`resolve_bio_target_window`] and invariant across raw
/// (`crop.crop_applied == true`) and cropped ([`crate::chain_eval::SliceKind::CroppedCore`]) views
/// (`INV-IDR-TERMINAL-TRUTHFULNESS-1`).
#[must_use]
pub(crate) fn resolve_active_bio_window(
    chain: &crate::dto::ChainViabilityDto,
    slice_kind: crate::chain_eval::SliceKind,
) -> Option<ConstructSpan1> {
    let crop = chain.soluble_core_crop.as_ref()?;
    let seq_len_u16 = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
    let base = if let Some(crop_span) = slice_kind.crop_span() {
        crop_span
    } else if crop.crop_applied {
        crop.recommended_span?
    } else {
        ConstructSpan1::from_raw_1based(1, seq_len_u16)?
    };
    let mut win_s = base.start_1based();
    let mut win_e = base.end_1based();
    if let Some(tc) = chain
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.target_core_span)
    {
        let inter_s = win_s.max(tc.start_1based());
        let inter_e = win_e.min(tc.end_1based());
        if inter_s <= inter_e {
            win_s = inter_s;
            win_e = inter_e;
        }
    }
    if let Some(sp) = chain.signal_peptide_cleavage_pos {
        let post_sp = sp.get().saturating_add(1);
        if post_sp > win_s && post_sp <= win_e {
            win_s = post_sp;
        }
    }
    ConstructSpan1::from_raw_1based(win_s, win_e)
}

#[inline]
fn is_idr_adjacent_to_window_terminus(idr: ConstructSpan1, active_win: ConstructSpan1) -> bool {
    if idr.end_1based() < active_win.start_1based() || idr.start_1based() > active_win.end_1based()
    {
        return false;
    }
    let s = idr.start_1based().max(active_win.start_1based());
    let e = idr.end_1based().min(active_win.end_1based());
    s <= active_win
        .start_1based()
        .saturating_add(TERMINAL_IDR_BOUNDARY_MARGIN_AA)
        || e.saturating_add(TERMINAL_IDR_BOUNDARY_MARGIN_AA) >= active_win.end_1based()
}

/// Classifies a long disordered segment relative to the chain's active biological window and crop
/// decision (`INV-IDR-TERMINAL-TRUTHFULNESS-1`).
#[must_use]
pub(crate) fn classify_idr_locus(
    chain: &crate::dto::ChainViabilityDto,
    idr_span: Option<ConstructSpan1>,
    crop_decision: &crate::chain_eval::CropDecision,
    slice_kind: crate::chain_eval::SliceKind,
) -> IdrLocusKind {
    let crop = chain.soluble_core_crop.as_ref();
    let active_win = resolve_active_bio_window(chain, slice_kind);
    let recommended_span = match *crop_decision {
        crate::chain_eval::CropDecision::Recommended { span, .. } => Some(span),
        crate::chain_eval::CropDecision::NotNeeded
        | crate::chain_eval::CropDecision::Abstained { .. } => None,
    };
    if recommended_span.is_some() || slice_kind.is_cropped() {
        let effective_rec = recommended_span
            .or_else(|| slice_kind.crop_span())
            .or_else(|| crop.and_then(|c| c.recommended_span));
        if let (Some(idr), Some(rec)) = (idr_span, effective_rec)
            && idr.start_1based() >= rec.start_1based()
            && idr.end_1based() <= rec.end_1based()
        {
            if active_win.is_some_and(|win| is_idr_adjacent_to_window_terminus(idr, win)) {
                return IdrLocusKind::RetainedTerminalAbstained;
            }
            return IdrLocusKind::RetainedInternalWithinCrop;
        }
        return if slice_kind.is_cropped() {
            IdrLocusKind::RetainedTerminalAbstained
        } else {
            IdrLocusKind::ExcisedTerminal
        };
    }
    if let (Some(idr), Some(win)) = (idr_span, active_win)
        && is_idr_adjacent_to_window_terminus(idr, win)
    {
        return IdrLocusKind::RetainedTerminalAbstained;
    }
    IdrLocusKind::RetainedFullLength
}

/// Resolves the canonical `>= 50 aa` IDR span and its 3D/1D provenance (`INV-1`).
#[must_use]
pub(crate) fn resolve_long_idr_span_and_provenance(
    crop: &SolubleCoreCropDto,
) -> Option<(ConstructSpan1, DisorderSpanProvenance)> {
    let best_confirmed = crop
        .topology_spans
        .iter()
        .filter(|sp| {
            sp.kind == TopologySpanKind::LowComplexityIdr
                && sp.provenance == Some(DisorderSpanProvenance::Confirmed3d)
                && sp.span.len_u16() >= 50
        })
        .map(|sp| sp.span)
        .max_by_key(|s| (s.len_u16(), core::cmp::Reverse(s.start_1based())));
    if let Some(span) = best_confirmed {
        return Some((span, DisorderSpanProvenance::Confirmed3d));
    }
    crop.longest_idr_span()
        .filter(|s| s.len_u16() >= 50)
        .map(|span| {
            let has_moderate_3d = crop.topology_spans.iter().any(|sp| {
                sp.kind == TopologySpanKind::LowComplexityIdr
                    && sp.provenance == Some(DisorderSpanProvenance::Moderate3dWith1dSignal)
                    && sp.span.overlaps(span)
            });
            let has_unobserved_1d = crop.topology_spans.iter().any(|sp| {
                sp.kind == TopologySpanKind::LowComplexityIdr
                    && sp.provenance == Some(DisorderSpanProvenance::Fallback1d)
                    && sp.span.overlaps(span)
            });
            let prov = if has_moderate_3d && !has_unobserved_1d {
                DisorderSpanProvenance::Moderate3dWith1dSignal
            } else {
                DisorderSpanProvenance::Fallback1d
            };
            (span, prov)
        })
}

/// Synthesizes `Confirmed3d` `LowComplexityIdr` spans (`>= 15 aa` terminal overhang, `>= 20 aa`
/// internal loop, bridging `<= 3 aa` un-excluded non-structured micro-gaps) under the Two-Branch
/// 3D Disorder Authority and merges them into `crop.topology_spans` with strict per-residue
/// precedence over `Fallback1d` (`INV-1`, `INV-2`, `INV-4`).
#[cfg(test)]
pub(crate) fn synthesize_confirmed_3d_idr_spans(
    crop: &mut SolubleCoreCropDto,
    seq_len: usize,
    p3d_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    corroborated_3d_anchors: &[ProtectedCoreAnchor],
) -> Vec<ConstructSpan1> {
    let track = DisorderTemplateTrack::single_track(p3d_ctx, proj);
    let disorder_ctx = Prepared3dDisorderContext::build(track.disorder_p3d);
    let is_3d_structured = build_3d_structured_mask_with_ctx(
        seq_len,
        track,
        disorder_ctx,
        corroborated_3d_anchors,
        None,
    );
    let confirmed_mask = build_confirmed_3d_disorder_mask(&Confirmed3dDisorderInput {
        crop,
        seq_len,
        track,
        disorder_ctx,
        corroborated_3d_anchors,
        interchain_3d_mask: None,
        is_3d_structured: StructuredMaskRef::Bools(&is_3d_structured),
        domain_context: None,
    });
    apply_confirmed_3d_idr_spans(crop, &confirmed_mask)
}

/// Borrowed 3D coordinate & projection track for 3D-template transmembrane corroboration
/// (`INV-W2A-TM-COOP-DSSP-3`, `INV-W2A-TM-BUNDLE-RESCUE-4`).
#[derive(Copy, Clone)]
pub(crate) struct Tm3dTemplateTrack<'a> {
    pub(crate) p3d_ctx: &'a pvault_query::service::discovery::PrecomputedCluster3d,
    pub(crate) proj: &'a AtomConstructProjection,
}

/// Output of 3D-template transmembrane helix corroboration (`INV-W2A-TM-COOP-DSSP-3`,
/// `INV-W2A-TM-BUNDLE-RESCUE-4`).
#[derive(Clone, Debug)]
pub(crate) struct Tm3dCorroborationOutcome {
    pub(crate) tm_spans: Vec<TopologySpanDto>,
    pub(crate) refuted_cooperative_count: u8,
    pub(crate) rescued_multipass_count: u8,
}

impl Tm3dCorroborationOutcome {
    #[inline]
    #[must_use]
    pub(crate) const fn modified(&self) -> bool {
        self.refuted_cooperative_count > 0 || self.rescued_multipass_count > 0
    }
}

const TM_3D_RESCUE_MIN_HELIX_AA: usize = 15;
const TM_3D_RESCUE_MAX_HESSA_DG_KCAL: f32 = 5.0;
const TM_3D_SLAB_OVERLAP_MIN_AA: u16 = 5;
const TM_3D_BUNDLE_PACK_CUTOFF_SQ_A2: f32 = 12.0 * 12.0;
const TM_3D_BUNDLE_PACK_MIN_CONTACTS: usize = 3;
/// Spherical triangle-inequality coherence ceiling (`42.0 deg < 45.0 deg`) for multi-pass rescue:
/// two mutually orthogonal helices satisfy `theta_1 + theta_2 >= 90 deg => max(theta_1, theta_2) >= 45 deg`
/// under every $SO(3)$ rotation, guaranteeing orthogonal pairs can never anchor a rescue slab.
const TM_3D_RESCUE_MAX_ANCHOR_TILT_DEG: f32 = 42.0;

/// Construct-projected 3D bilayer slab span produced once from [`pvault_3d::detect_membrane_slab`]
/// (`INV-AUDIT-3D-SLAB-SSOT-3`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ProjectedSlabSpan {
    pub(crate) span: ConstructSpan1,
    pub(crate) tilt_deg: f32,
    pub(crate) has_internal_polymer_gap: bool,
}

/// Construct-projected 3D bilayer slab result cached on [`crate::surface_and_rescue::PrecomputedChainSpineCore`]
/// (`INV-AUDIT-3D-SLAB-SSOT-3`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ProjectedMembraneSlab3d {
    pub(crate) class: MembraneSlabClass,
    pub(crate) spans: Vec<ProjectedSlabSpan>,
}

/// Dual-track (`primary` experimental/resolved + `afdb` full-length fallback) cached 3D bilayer
/// slab authority (`INV-AUDIT-3D-SLAB-SSOT-3`). Computed once per chain spine and reused across
/// all `pvault-audit` stages with zero parallel 3D bilayer-bundle estimators.
#[derive(Clone, Debug, Default)]
pub(crate) struct DualTrackMembraneSlabs3d {
    pub(crate) primary: Option<ProjectedMembraneSlab3d>,
    pub(crate) afdb: Option<ProjectedMembraneSlab3d>,
    pub(crate) has_omp_beta_barrel_3d: bool,
}

#[inline]
fn mapped_finite_atom(track: Tm3dTemplateTrack<'_>, q0: usize) -> Option<usize> {
    let a_idx = track.proj.construct_to_atom_usize(q0)?;
    let atom = track.p3d_ctx.atoms0.get(a_idx)?;
    atom.ca.iter().all(|c| c.is_finite()).then_some(a_idx)
}

#[inline]
fn atom_step_crosses_polymer_gap(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    prev_a: usize,
    next_a: usize,
) -> bool {
    let (lo, hi) = if prev_a <= next_a {
        (prev_a, next_a)
    } else {
        (next_a, prev_a)
    };
    if canon_gaps.iter().any(|g| {
        let gs = usize::from(g.atom_idx);
        lo < gs && gs <= hi
    }) {
        return true;
    }
    if next_a == prev_a + 1 {
        let prev = &atoms0[prev_a];
        let next = &atoms0[next_a];
        if !prev.c.iter().all(|v| v.is_finite()) || !next.n.iter().all(|v| v.is_finite()) {
            return true;
        }
        return dist_sq(next.n, prev.c) > pvault_3d::nerf::PEPTIDE_BREAK_C_N_DIST_SQ_MAX;
    }
    false
}

/// Returns `true` iff `track` models `>= 70%` of `span` with finite $C_\alpha$ coordinates and
/// zero internal `PolymerGapRun` transitions.
pub(crate) fn track_models_span_70pct_ungapped(
    track: Tm3dTemplateTrack<'_>,
    span: ConstructSpan1,
) -> bool {
    let s0 = usize::from(span.start_1based().saturating_sub(1));
    let e0 = usize::from(span.end_1based());
    let span_len = e0.saturating_sub(s0);
    if span_len == 0 {
        return false;
    }
    let atoms0 = &track.p3d_ctx.atoms0;
    let canon_gaps = canonicalize_polymer_gap_runs(
        &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
        atoms0.len(),
    );
    let mut modeled = 0usize;
    let mut prev_a: Option<usize> = None;
    for q0 in s0..e0 {
        if let Some(a_idx) = mapped_finite_atom(track, q0) {
            if let Some(prev) = prev_a
                && atom_step_crosses_polymer_gap(atoms0, canon_gaps.as_ref(), prev, a_idx)
            {
                return false;
            }
            prev_a = Some(a_idx);
            modeled += 1;
        }
    }
    modeled.saturating_mul(10) >= span_len.saturating_mul(7)
}

/// Returns `true` iff `primary` models `< 70%` of the finite $C_\alpha$ residues across `afdb`'s
/// `BetaOmp` strand `spans` (strand-aware & loop-gap tolerant per `INV-AUDIT-3D-SLAB-SSOT-3`).
fn primary_leaves_afdb_beta_strands_unmodeled(
    primary: Tm3dTemplateTrack<'_>,
    afdb_beta_spans: &[ProjectedSlabSpan],
) -> bool {
    let mut total_strand_res = 0usize;
    let mut modeled_in_primary = 0usize;
    for sp in afdb_beta_spans {
        let s0 = usize::from(sp.span.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.span.end_1based());
        for q0 in s0..e0 {
            total_strand_res += 1;
            if mapped_finite_atom(primary, q0).is_some() {
                modeled_in_primary += 1;
            }
        }
    }
    total_strand_res > 0
        && modeled_in_primary.saturating_mul(10) < total_strand_res.saturating_mul(7)
}

fn project_slab_result(
    raw: &MembraneSlabResult,
    track: Tm3dTemplateTrack<'_>,
) -> ProjectedMembraneSlab3d {
    if raw.class == MembraneSlabClass::Soluble {
        return ProjectedMembraneSlab3d::default();
    }
    let atoms0 = &track.p3d_ctx.atoms0;
    let canon_gaps = canonicalize_polymer_gap_runs(
        &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
        atoms0.len(),
    );
    let mut spans = Vec::with_capacity(raw.spans.len());
    for sp in &raw.spans {
        let a_start0 = usize::from(sp.start_1based.saturating_sub(1));
        let a_end0 = usize::from(sp.end_1based).min(atoms0.len());
        let mut min_q0 = usize::MAX;
        let mut max_q0 = 0usize;
        let mut mapped_cnt = 0usize;
        let mut prev_a: Option<usize> = None;
        let mut has_gap = false;
        for a0 in a_start0..a_end0 {
            if let Some(q0) = track.proj.atom_to_construct_usize(a0) {
                min_q0 = min_q0.min(q0);
                max_q0 = max_q0.max(q0);
                mapped_cnt += 1;
                if let Some(pa) = prev_a
                    && atom_step_crosses_polymer_gap(atoms0, canon_gaps.as_ref(), pa, a0)
                {
                    has_gap = true;
                }
                prev_a = Some(a0);
            }
        }
        if mapped_cnt < usize::from(TM_3D_SLAB_OVERLAP_MIN_AA) || min_q0 > max_q0 {
            continue;
        }
        let (Ok(s1), Ok(e1)) = (u16::try_from(min_q0 + 1), u16::try_from(max_q0 + 1)) else {
            continue;
        };
        if let Some(cspan) = ConstructSpan1::from_raw_1based(s1, e1) {
            spans.push(ProjectedSlabSpan {
                span: cspan,
                tilt_deg: sp.tilt_deg,
                has_internal_polymer_gap: has_gap,
            });
        }
    }
    spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    if spans.is_empty() {
        return ProjectedMembraneSlab3d::default();
    }
    ProjectedMembraneSlab3d {
        class: raw.class,
        spans,
    }
}

fn detect_and_project_track_slab(
    track: Tm3dTemplateTrack<'_>,
    overlaid_residues: Option<&[Residue]>,
) -> ProjectedMembraneSlab3d {
    let atoms0 = &track.p3d_ctx.atoms0;
    let active_res = track.p3d_ctx.active_3d_residues();
    let residues = overlaid_residues.unwrap_or(active_res);
    let gap_runs = &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
    let dssp_states = (atoms0.len() >= 18
        && residues.len() == atoms0.len()
        && (overlaid_residues.is_none() || residues == active_res))
        .then(|| track.p3d_ctx.dssp().states.as_slice());
    let raw = detect_membrane_slab(&MembraneSlabInput {
        atoms: atoms0,
        residues,
        gap_runs,
        quality: track.p3d_ctx.quality_track(),
        dssp_states,
        hse_up: None,
    });
    project_slab_result(&raw, track)
}

fn track_span_has_beta_sheet_majority(track: Tm3dTemplateTrack<'_>, span: ConstructSpan1) -> bool {
    let dssp = track.p3d_ctx.dssp();
    let s0 = usize::from(span.start_1based().saturating_sub(1));
    let e0 = usize::from(span.end_1based());
    let mut modeled = 0usize;
    let mut sheet = 0usize;
    for q0 in s0..e0 {
        if let Some(a_idx) = mapped_finite_atom(track, q0)
            && let Some(&ss) = dssp.states.get(a_idx)
        {
            modeled += 1;
            if ss == SecondaryStructure::Sheet {
                sheet += 1;
            }
        }
    }
    modeled > 0 && sheet.saturating_mul(2) >= modeled
}

fn span_packs_against_track_spans(
    track: Tm3dTemplateTrack<'_>,
    cand: ConstructSpan1,
    bundle_spans: &[ProjectedSlabSpan],
) -> bool {
    let collect_ca = |sp: ConstructSpan1| -> Vec<[f32; 3]> {
        let s0 = usize::from(sp.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.end_1based());
        (s0..e0)
            .filter_map(|q0| mapped_finite_atom(track, q0))
            .map(|a_idx| track.p3d_ctx.atoms0[a_idx].ca)
            .collect()
    };
    let cand_ca = collect_ca(cand);
    if cand_ca.is_empty() {
        return false;
    }
    for b in bundle_spans {
        let b_ca = collect_ca(b.span);
        let mut contacts = 0usize;
        for &p in &cand_ca {
            for &q in &b_ca {
                if dist_sq(p, q) <= TM_3D_BUNDLE_PACK_CUTOFF_SQ_A2 {
                    contacts += 1;
                    if contacts >= TM_3D_BUNDLE_PACK_MIN_CONTACTS {
                        return true;
                    }
                }
            }
        }
    }
    false
}

impl DualTrackMembraneSlabs3d {
    /// Evaluates and caches 3D bilayer slabs once across `primary` and optional `afdb` tracks
    /// with strand-aware experimental-first `BetaOmp` precedence (`INV-AUDIT-3D-SLAB-SSOT-3`).
    #[must_use]
    pub(crate) fn build(
        primary: Option<(Tm3dTemplateTrack<'_>, Option<&[Residue]>)>,
        afdb: Option<(Tm3dTemplateTrack<'_>, Option<&[Residue]>)>,
    ) -> Self {
        let primary_slab = primary.map(|(t, seq)| detect_and_project_track_slab(t, seq));
        let afdb_slab = afdb.map(|(t, seq)| detect_and_project_track_slab(t, seq));
        let primary_is_beta = primary_slab
            .as_ref()
            .is_some_and(|s| s.class == MembraneSlabClass::BetaOmp);
        let afdb_beta_admitted = afdb_slab
            .as_ref()
            .filter(|s| s.class == MembraneSlabClass::BetaOmp)
            .is_some_and(|af_s| match primary {
                None => true,
                Some((prim_track, _)) => {
                    primary_leaves_afdb_beta_strands_unmodeled(prim_track, &af_s.spans)
                }
            });
        Self {
            primary: primary_slab,
            afdb: afdb_slab,
            has_omp_beta_barrel_3d: primary_is_beta || afdb_beta_admitted,
        }
    }

    /// Returns the active projected `BetaOmp` slab (primary-first) when `has_omp_beta_barrel_3d`.
    #[must_use]
    pub(crate) fn active_beta_omp_slab(&self) -> Option<&ProjectedMembraneSlab3d> {
        if !self.has_omp_beta_barrel_3d {
            return None;
        }
        self.primary
            .as_ref()
            .filter(|s| s.class == MembraneSlabClass::BetaOmp)
            .or_else(|| {
                self.afdb
                    .as_ref()
                    .filter(|s| s.class == MembraneSlabClass::BetaOmp)
            })
    }

    /// Returns `true` iff `span` is corroborated by an `AlphaTm` slab span under experimental-first
    /// coverage-gated dual-track precedence (`INV-AUDIT-3D-SLAB-SSOT-3`).
    #[must_use]
    pub(crate) fn span_corroborated_by_alpha_slab(
        &self,
        span: ConstructSpan1,
        primary_track: Option<Tm3dTemplateTrack<'_>>,
    ) -> bool {
        if let Some(ref p) = self.primary
            && p.class == MembraneSlabClass::AlphaTm
            && p.spans.iter().any(|s| {
                s.span
                    .overlaps_min_residues(span, TM_3D_SLAB_OVERLAP_MIN_AA)
            })
        {
            return true;
        }
        let Some(ref a) = self.afdb else {
            return false;
        };
        if a.class != MembraneSlabClass::AlphaTm
            || !a.spans.iter().any(|s| {
                s.span
                    .overlaps_min_residues(span, TM_3D_SLAB_OVERLAP_MIN_AA)
            })
        {
            return false;
        }
        let Some(prim_t) = primary_track else {
            return true;
        };
        if !track_models_span_70pct_ungapped(prim_t, span) {
            return true;
        }
        // Cryo-EM kinked NPxxY TM7 rescue exception (`7DHI_R`): allow AFDB corroboration when
        // primary is already `AlphaTm`, has no β-sheet contradiction on `span`, and `span` packs
        // against the primary TM bundle.
        self.primary.as_ref().is_some_and(|p| {
            p.class == MembraneSlabClass::AlphaTm
                && !track_span_has_beta_sheet_majority(prim_t, span)
                && span_packs_against_track_spans(prim_t, span, &p.spans)
        })
    }

    /// Returns `true` iff `span` collides with a confirmed 3D `BetaOmp` β-barrel (either
    /// directly overlapping a β-barrel strand or enclosed inside the β-barrel domain envelope).
    #[must_use]
    pub(crate) fn span_contradicted_by_beta_barrel(&self, span: ConstructSpan1) -> bool {
        let Some(beta) = self.active_beta_omp_slab() else {
            return false;
        };
        if beta.spans.iter().any(|s| {
            s.span
                .overlaps_min_residues(span, TM_3D_SLAB_OVERLAP_MIN_AA)
        }) {
            return true;
        }
        if let (Some(first), Some(last)) = (beta.spans.first(), beta.spans.last())
            && let Some(env) =
                ConstructSpan1::from_raw_1based(first.span.start_1based(), last.span.end_1based())
        {
            let lo = span.start_1based().max(env.start_1based());
            let hi = span.end_1based().min(env.end_1based());
            if hi >= lo {
                let ov = usize::from(hi - lo) + 1;
                return ov.saturating_mul(2) >= usize::from(span.len_u16());
            }
        }
        false
    }
}

fn refute_uncorroborated_1d_tm_spans(
    initial_tms: &[TopologySpanDto],
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
    afdb: Option<Tm3dTemplateTrack<'_>>,
) -> (Vec<TopologySpanDto>, u8) {
    let mut kept = Vec::with_capacity(initial_tms.len());
    let mut refuted = 0u8;
    for &tm in initial_tms {
        if slabs.span_contradicted_by_beta_barrel(tm.span) {
            refuted = refuted.saturating_add(1);
            continue;
        }
        if tm.peak_score < 0.0 {
            let corroborated = slabs.span_corroborated_by_alpha_slab(tm.span, primary);
            let modeled_authoritative = primary
                .is_some_and(|t| track_models_span_70pct_ungapped(t, tm.span))
                || afdb.is_some_and(|t| track_models_span_70pct_ungapped(t, tm.span));
            if modeled_authoritative && !corroborated {
                refuted = refuted.saturating_add(1);
                continue;
            }
        }
        kept.push(tm);
    }
    (kept, refuted)
}

fn collect_authoritative_rescue_slab_spans(
    kept: &[TopologySpanDto],
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
) -> Vec<ProjectedSlabSpan> {
    let mut out = Vec::new();
    let count_confirmed_overlap = |slab: &ProjectedMembraneSlab3d| -> usize {
        kept.iter()
            .filter(|tm| {
                slab.spans.iter().any(|s| {
                    s.tilt_deg <= TM_3D_RESCUE_MAX_ANCHOR_TILT_DEG
                        && s.span
                            .overlaps_min_residues(tm.span, TM_3D_SLAB_OVERLAP_MIN_AA)
                })
            })
            .count()
    };
    if let Some(ref p) = slabs.primary
        && p.class == MembraneSlabClass::AlphaTm
        && count_confirmed_overlap(p) >= 2
    {
        out.extend(
            p.spans
                .iter()
                .copied()
                .filter(|s| !s.has_internal_polymer_gap),
        );
        if let Some(ref a) = slabs.afdb
            && a.class == MembraneSlabClass::AlphaTm
            && let Some(prim_t) = primary
        {
            for &af_sp in &a.spans {
                if af_sp.has_internal_polymer_gap
                    || out.iter().any(|s| {
                        s.span
                            .overlaps_min_residues(af_sp.span, TM_3D_SLAB_OVERLAP_MIN_AA)
                    })
                {
                    continue;
                }
                let unmodeled_in_prim = !track_models_span_70pct_ungapped(prim_t, af_sp.span);
                let packs_in_prim = !unmodeled_in_prim
                    && !track_span_has_beta_sheet_majority(prim_t, af_sp.span)
                    && span_packs_against_track_spans(prim_t, af_sp.span, &p.spans);
                if unmodeled_in_prim || packs_in_prim {
                    out.push(af_sp);
                }
            }
        }
        return out;
    }
    if let Some(ref a) = slabs.afdb
        && a.class == MembraneSlabClass::AlphaTm
        && count_confirmed_overlap(a) >= 2
    {
        for &af_sp in &a.spans {
            if af_sp.has_internal_polymer_gap {
                continue;
            }
            if primary.is_some_and(|pt| track_models_span_70pct_ungapped(pt, af_sp.span)) {
                continue;
            }
            out.push(af_sp);
        }
    }
    out
}

fn rescue_slab_multipass_tm_spans(
    residues: &[Residue],
    sp_span: Option<ConstructSpan1>,
    has_signal_peptide: bool,
    kept: &mut Vec<TopologySpanDto>,
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
) -> u8 {
    let slab_spans = collect_authoritative_rescue_slab_spans(kept, slabs, primary);
    if slab_spans.is_empty() {
        return 0;
    }
    let seq_len = residues.len();
    let mut occupied = vec![false; seq_len];
    if let Some(sp) = sp_span {
        let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(sp.end_1based()).min(seq_len);
        occupied[s0..e0].fill(true);
    }
    for tm in kept.iter() {
        let s0 = usize::from(tm.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(tm.span.end_1based()).min(seq_len);
        occupied[s0..e0].fill(true);
    }

    let mut candidates = Vec::new();
    for s in slab_spans {
        if kept.iter().any(|tm| tm.span.overlaps(s.span))
            || sp_span.is_some_and(|sp| sp.overlaps(s.span))
            || candidates
                .iter()
                .any(|c: &TopologySpanDto| c.span.overlaps(s.span))
        {
            continue;
        }
        let r_s0 = usize::from(s.span.start_1based().saturating_sub(1)).min(seq_len);
        let r_e0 = usize::from(s.span.end_1based()).min(seq_len);
        if r_e0 <= r_s0 {
            continue;
        }
        let mut allow_s0 = r_s0;
        while allow_s0 > 0 && !occupied[allow_s0 - 1] {
            allow_s0 -= 1;
        }
        let mut allow_e0 = r_e0;
        while allow_e0 < seq_len && !occupied[allow_e0] {
            allow_e0 += 1;
        }
        let (Ok(as1), Ok(ae1)) = (u16::try_from(allow_s0 + 1), u16::try_from(allow_e0)) else {
            continue;
        };
        let Some(allow_span) = ConstructSpan1::from_raw_1based(as1, ae1) else {
            continue;
        };
        let Some((best_span, dg_kcal)) = best_hessa_window_dg_kcal_overlapping(
            residues,
            s.span,
            allow_span,
            TM_3D_RESCUE_MIN_HELIX_AA,
        ) else {
            continue;
        };
        if dg_kcal > TM_3D_RESCUE_MAX_HESSA_DG_KCAL {
            continue;
        }
        if candidates
            .iter()
            .any(|c: &TopologySpanDto| c.span.overlaps(best_span))
        {
            continue;
        }
        let bs0 = usize::from(best_span.start_1based().saturating_sub(1)).min(seq_len);
        let be0 = usize::from(best_span.end_1based()).min(seq_len);
        occupied[bs0..be0].fill(true);
        let stability_kcal = ((-dg_kcal) * 100.0).round() / 100.0;
        candidates.push(TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: best_span,
            peak_score: stability_kcal,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
    if candidates.is_empty() {
        return 0;
    }

    // von Heijne (1992) positive-inside SSOT guard (`INV-W2A-TM-BUNDLE-RESCUE-4`)
    let mut merged = kept.clone();
    merged.extend_from_slice(&candidates);
    merged.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    if !has_signal_peptide && sp_span.is_none() {
        let before = evaluate_membrane_n_term_topology_evidence(residues, kept, false);
        let after = evaluate_membrane_n_term_topology_evidence(residues, &merged, false);
        let degraded_to_indeterminate = before.topology != MembraneNTermTopology::Indeterminate
            && after.topology == MembraneNTermTopology::Indeterminate;
        let weakened_flip = before.topology != MembraneNTermTopology::Indeterminate
            && after.topology != before.topology
            && after.kr_contrast() < before.kr_contrast();
        if degraded_to_indeterminate || weakened_flip {
            return 0;
        }
    }

    let rescued_n = u8::try_from(candidates.len()).unwrap_or(u8::MAX);
    *kept = merged;
    rescued_n
}

/// Corroborates 1D Hessa transmembrane spans against cached [`DualTrackMembraneSlabs3d`]
/// (`INV-AUDIT-3D-SLAB-SSOT-3`), consuming the single `pvault-3d::membrane_slab` SSOT with zero
/// redundant slab recomputation.
#[must_use]
pub(crate) fn corroborate_tm_spans_with_cached_slabs(
    residues: &[Residue],
    crop: &SolubleCoreCropDto,
    has_signal_peptide: bool,
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
    afdb_fallback: Option<Tm3dTemplateTrack<'_>>,
) -> Tm3dCorroborationOutcome {
    let initial_tms: Vec<TopologySpanDto> = crop
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    if initial_tms.is_empty() || (slabs.primary.is_none() && slabs.afdb.is_none()) {
        return Tm3dCorroborationOutcome {
            tm_spans: initial_tms,
            refuted_cooperative_count: 0,
            rescued_multipass_count: 0,
        };
    }

    let (mut kept, refuted_cooperative_count) =
        refute_uncorroborated_1d_tm_spans(&initial_tms, slabs, primary, afdb_fallback);
    let sp_span = crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide)
        .map(|s| s.span);
    let rescued_multipass_count = rescue_slab_multipass_tm_spans(
        residues,
        sp_span,
        has_signal_peptide,
        &mut kept,
        slabs,
        primary,
    );
    Tm3dCorroborationOutcome {
        tm_spans: kept,
        refuted_cooperative_count,
        rescued_multipass_count,
    }
}

/// Standalone entry point for corroborating 1D Hessa transmembrane spans against pre-decoded 3D
/// coordinates via [`DualTrackMembraneSlabs3d`] (`INV-AUDIT-3D-SLAB-SSOT-3`).
#[cfg(test)]
#[must_use]
pub(crate) fn corroborate_tm_spans_with_3d(
    residues: &[Residue],
    crop: &SolubleCoreCropDto,
    has_signal_peptide: bool,
    primary: Option<Tm3dTemplateTrack<'_>>,
    afdb_fallback: Option<Tm3dTemplateTrack<'_>>,
) -> Tm3dCorroborationOutcome {
    let slabs = DualTrackMembraneSlabs3d::build(
        primary.map(|t| (t, None)),
        afdb_fallback.map(|t| (t, None)),
    );
    corroborate_tm_spans_with_cached_slabs(
        residues,
        crop,
        has_signal_peptide,
        &slabs,
        primary,
        afdb_fallback,
    )
}

#[cfg(test)]
mod fold_authority_tests {
    use super::*;
    use core::f32::consts::PI;
    use pvault_3d::compute_long_range_ca_contact_mask;

    #[test]
    fn test_globular_fold_authority_separates_extended_helix_from_compact_fold() {
        // 80-aa isolated extended alpha-helix (zero non-local contacts |i-j| >= 12, high Rg/N^(1/3))
        let seq = vec![Residue::A; 80];
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 80];
        let ext_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        let plddts = vec![90u8; 80];
        let q_plddt = PerResidue3dQuality::PredictedPlddt(&plddts);
        let lr_ext = compute_long_range_ca_contact_mask(&ext_atoms, &[], q_plddt, 12, 8.0);
        assert_eq!(
            classify_3d_globular_fold_authority(&ext_atoms, q_plddt, None, &lr_ext),
            GlobularFoldAuthority::NonGlobularExtended,
            "Isolated 80-aa AFDB high-pLDDT helix without non-local contacts must classify NonGlobularExtended"
        );
        let lr_unann = compute_long_range_ca_contact_mask(
            &ext_atoms,
            &[],
            PerResidue3dQuality::Unannotated,
            12,
            8.0,
        );
        assert_eq!(
            classify_3d_globular_fold_authority(
                &ext_atoms,
                PerResidue3dQuality::Unannotated,
                None,
                &lr_unann
            ),
            GlobularFoldAuthority::NonGlobularExtended,
            "Isolated 80-aa Unannotated NMR helix (1XQ8-like) must classify NonGlobularExtended"
        );

        // Compact 80-aa folded ball on a 4x4x5 lattice (4.5 A spacing -> dense |i-j|>=12 contacts, low Rg/N^(1/3))
        let mut compact_atoms = ext_atoms.clone();
        for (idx, atom) in compact_atoms.iter_mut().enumerate() {
            let x = ((idx % 4) as f32) * 4.5;
            let y = (((idx / 4) % 4) as f32) * 4.5;
            let z = ((idx / 16) as f32) * 4.5;
            atom.ca = [x, y, z];
        }
        let lr_comp = compute_long_range_ca_contact_mask(
            &compact_atoms,
            &[],
            PerResidue3dQuality::Unannotated,
            12,
            8.0,
        );
        assert_eq!(
            classify_3d_globular_fold_authority(
                &compact_atoms,
                PerResidue3dQuality::Unannotated,
                None,
                &lr_comp
            ),
            GlobularFoldAuthority::GlobularCompact,
            "Compact 80-aa tertiary fold must retain GlobularCompact authority"
        );
    }

    #[test]
    fn test_planar_cross_beta_amyloid_fibril_classifies_non_globular_despite_in_plane_contacts() {
        // Synthetic 72-aa planar C-shaped cross-β amyloid protofilament rung (Tau PHF 5O3L-like):
        // Two anti-parallel arms separated by 6.0 Å in-plane (high |i-j| >= 12, d_Ca < 8.0 Å
        // contact density >= 0.20) tilted onto an off-axis 2D plane (`z' ~ +-0.6 Å`) to stress
        // both the planarity gate and PSD Jacobi roundoff clamping.
        let n = 72usize;
        let seq = vec![Residue::V; n];
        let angles = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); n];
        let mut fibril_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        // Orthogonal basis for a tilted plane in R^3.
        let u = [0.6_f32, 0.8_f32, 0.0_f32];
        let v = [-0.48_f32, 0.36_f32, 0.8_f32];
        let w = [0.64_f32, -0.48_f32, 0.6_f32];
        for (i, atom) in fibril_atoms.iter_mut().enumerate() {
            let (px, py) = if i < 36 {
                ((i as f32) * 3.2, 0.0_f32)
            } else {
                (((71 - i) as f32) * 3.2, 6.0_f32)
            };
            let pz = if i % 2 == 0 { 0.4_f32 } else { -0.4_f32 };
            atom.ca = [
                px * u[0] + py * v[0] + pz * w[0],
                px * u[1] + py * v[1] + pz * w[1],
                px * u[2] + py * v[2] + pz * w[2],
            ];
        }
        let plddts = vec![92u8; n];
        let q_plddt = PerResidue3dQuality::PredictedPlddt(&plddts);
        let lr = compute_long_range_ca_contact_mask(&fibril_atoms, &[], q_plddt, 12, 8.0);
        let lr_hits = lr.iter().filter(|&&b| b).count();
        assert!(
            lr_hits * 5 >= n,
            "fixture must have >= 20% in-plane |i-j|>=12 contacts to test bypass: hits={lr_hits}/{n}"
        );
        assert_eq!(
            classify_3d_globular_fold_authority(&fibril_atoms, q_plddt, None, &lr),
            GlobularFoldAuthority::NonGlobularExtended,
            "Planar 2D cross-β amyloid fibril rung must classify NonGlobularExtended even with high in-plane lr_frac"
        );

        // Exact 0-thickness off-axis plane must clamp Jacobi roundoff cleanly (never NaN fail-open).
        for (i, atom) in fibril_atoms.iter_mut().enumerate() {
            let (px, py) = if i < 36 {
                ((i as f32) * 3.2, 0.0_f32)
            } else {
                (((71 - i) as f32) * 3.2, 6.0_f32)
            };
            atom.ca = [
                px * u[0] + py * v[0],
                px * u[1] + py * v[1],
                px * u[2] + py * v[2],
            ];
        }
        assert_eq!(
            classify_3d_globular_fold_authority(&fibril_atoms, q_plddt, None, &lr),
            GlobularFoldAuthority::NonGlobularExtended,
            "Exact zero-thickness off-axis 2D plane must fail closed to NonGlobularExtended"
        );
    }

    #[test]
    fn test_post_crop_all_idr_guard_and_domain_bisection_guard() {
        // 1. All-IDR post-crop guard abstains cleanly on Tau-like 100%-IDR chain.
        let mut crop = SolubleCoreCropDto {
            recommended_span: ConstructSpan1::from_raw_1based(244, 372),
            crop_applied: true,
            trimmed_n_term_residues: 243,
            trimmed_c_term_residues: 386,
            signal_peptide_cleavage_pos: None,
            topology_spans: vec![TopologySpanDto {
                kind: TopologySpanKind::LowComplexityIdr,
                span: ConstructSpan1::from_raw_1based(1, 758).expect("full span"),
                peak_score: 1.0,
                provenance: Some(DisorderSpanProvenance::Confirmed3d),
                oligomer_state: None,
                heptad_stutters: None,
            }],
            rationale: vec!["Trimmed 3D-disordered N-terminal overhang".to_owned()],
            removed_functional_motifs: Vec::new(),
        };
        let mut abs = None;
        enforce_post_crop_all_idr_abstention_guard(&mut crop, &mut abs, 758);
        assert!(!crop.crop_applied);
        assert_eq!(
            crop.recommended_span,
            ConstructSpan1::from_raw_1based(1, 758)
        );
        assert!(abs.is_some());

        // 2. Post-crop intact PfamPdom bisection guard abstains cleanly on CYP3A4-like 242..=503 crop.
        let mut cyp_crop = SolubleCoreCropDto {
            recommended_span: ConstructSpan1::from_raw_1based(242, 503),
            crop_applied: true,
            trimmed_n_term_residues: 241,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: vec!["Partitioned around internal TM".to_owned()],
            removed_functional_motifs: Vec::new(),
        };
        let mut cyp_abs = None;
        let anchors = [ProtectedCoreAnchor::pfam_pdom(38, 493, 503)];
        enforce_post_crop_domain_and_3d_completeness_guard(
            &mut cyp_crop,
            &mut cyp_abs,
            &anchors,
            None,
            &[],
            503,
            503,
        );
        assert!(!cyp_crop.crop_applied);
        assert_eq!(
            cyp_crop.recommended_span,
            ConstructSpan1::from_raw_1based(1, 503)
        );
        assert!(cyp_abs.is_some());
    }

    fn build_compact_lattice_cluster_3d(
        n: usize,
    ) -> pvault_query::service::discovery::PrecomputedCluster3d {
        let seq = vec![Residue::A; n];
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); n];
        let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        for (idx, atom) in atoms.iter_mut().enumerate() {
            atom.ca = [
                ((idx % 4) as f32) * 4.5,
                (((idx / 4) % 5) as f32) * 4.5,
                ((idx / 20) as f32) * 4.5,
            ];
        }
        let mut frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)
            .expect("valid frame");
        frame0.quality_q = vec![92u8; n];
        let n_u16 = u16::try_from(n).expect("len fits u16");
        pvault_query::service::discovery::PrecomputedCluster3d::new(
            seq.clone(),
            pvault_storage::p3d::ResolvedSequenceEnsemble3D {
                source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                    chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
                },
                structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
                license: None,
                chain_residues: seq,
                ensemble: pvault_storage::p3d::StoredEnsemble3D {
                    state0: frame0,
                    variant_deltas: Vec::new(),
                },
                states_3di: None,
                span: pvault_core::types::CanonicalSpan0::from_raw(0, n_u16),
                full_chain_len: Some(n_u16),
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
                ref_segments: Vec::new(),
                seqres_n_lead: 0,
                seqres_c_tail: 0,
                mean_plddt: Some(92),
                mean_b_factor: None,
                resolution_angstroms: None,
                primary_accession: None,
                secondary_accession: None,
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            atoms,
        )
    }

    #[test]
    fn test_domak_3d_truncation_guard_rejects_half_domain_and_allows_sp_tm_excision() {
        let n = 160usize;
        let p3d_ctx = build_compact_lattice_cluster_3d(n);
        let proj = AtomConstructProjection::identity(n);
        let empty_crop = SolubleCoreCropDto {
            recommended_span: ConstructSpan1::from_raw_1based(81, 160),
            crop_applied: true,
            trimmed_n_term_residues: 80,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        };
        assert!(
            template_crop_induces_domak_truncation(
                &p3d_ctx,
                &proj,
                None,
                ConstructSpan1::from_raw_1based(81, 160).expect("span"),
                &empty_crop,
                n,
            ),
            "Half-domain crop (81..=160) severing dense intra-domain 3D Cα contacts must be rejected by DOMAK guard"
        );

        let sp_tm_crop = SolubleCoreCropDto {
            recommended_span: ConstructSpan1::from_raw_1based(26, 137),
            crop_applied: true,
            trimmed_n_term_residues: 25,
            trimmed_c_term_residues: 23,
            signal_peptide_cleavage_pos: ConstructPos1::new(25),
            topology_spans: vec![
                TopologySpanDto {
                    kind: TopologySpanKind::SignalPeptide,
                    span: ConstructSpan1::from_raw_1based(1, 25).expect("sp"),
                    peak_score: 0.9,
                    provenance: None,
                    oligomer_state: None,
                    heptad_stutters: None,
                },
                TopologySpanDto {
                    kind: TopologySpanKind::TransmembraneHelix,
                    span: ConstructSpan1::from_raw_1based(138, 160).expect("tm"),
                    peak_score: 2.5,
                    provenance: None,
                    oligomer_state: None,
                    heptad_stutters: None,
                },
            ],
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        };
        assert!(
            !template_crop_induces_domak_truncation(
                &p3d_ctx,
                &proj,
                None,
                ConstructSpan1::from_raw_1based(26, 137).expect("span"),
                &sp_tm_crop,
                n,
            ),
            "Intentional SignalPeptide + TransmembraneHelix excision (26..=137) must NOT trigger DOMAK globular-domain truncation"
        );
    }

    #[test]
    fn test_domak_3d_truncation_guard_allows_excised_multi_tm_domain_for_disjoint_soluble_nbd() {
        // Two-domain ABC-transporter-like 3D architecture (280 aa):
        // - Domain 1 (1..=140, ABC_membrane): 2 TM helices (1..=25, 76..=100) packed with 90 aa
        //   of structured inter-TM coupling loops (26..=75, 101..=140) in a 4x5x7 lattice at x=0.
        // - Domain 2 (141..=280, ABC_tran NBD): disjoint compact soluble domain in a 4x5x7 lattice
        //   translated +80 Å along X (zero inter-domain Cα <= 8.0 Å contacts).
        let n = 280usize;
        let mut p3d_ctx = build_compact_lattice_cluster_3d(n);
        for (idx, atom) in p3d_ctx.atoms0.iter_mut().enumerate() {
            let (local_idx, x_offset) = if idx < 140 {
                (idx, 0.0_f32)
            } else {
                (idx - 140, 80.0_f32)
            };
            atom.ca = [
                x_offset + ((local_idx % 4) as f32) * 4.5,
                (((local_idx / 4) % 5) as f32) * 4.5,
                ((local_idx / 20) as f32) * 4.5,
            ];
        }
        let proj = AtomConstructProjection::identity(n);
        let nbd_crop = SolubleCoreCropDto {
            recommended_span: ConstructSpan1::from_raw_1based(141, 280),
            crop_applied: true,
            trimmed_n_term_residues: 140,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: vec![
                TopologySpanDto {
                    kind: TopologySpanKind::TransmembraneHelix,
                    span: ConstructSpan1::from_raw_1based(1, 25).expect("tm1"),
                    peak_score: 2.6,
                    provenance: None,
                    oligomer_state: None,
                    heptad_stutters: None,
                },
                TopologySpanDto {
                    kind: TopologySpanKind::TransmembraneHelix,
                    span: ConstructSpan1::from_raw_1based(76, 100).expect("tm2"),
                    peak_score: 2.4,
                    provenance: None,
                    oligomer_state: None,
                    heptad_stutters: None,
                },
            ],
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        };
        assert!(
            !template_crop_induces_domak_truncation(
                &p3d_ctx,
                &proj,
                None,
                ConstructSpan1::from_raw_1based(141, 280).expect("nbd span"),
                &nbd_crop,
                n,
            ),
            "Isolating disjoint intact soluble domain (141..=280) while excising multi-TM domain + inter-TM loops must NOT fabricate DOMAK truncation"
        );
        assert!(
            template_crop_induces_domak_truncation(
                &p3d_ctx,
                &proj,
                None,
                ConstructSpan1::from_raw_1based(211, 280).expect("half nbd"),
                &nbd_crop,
                n,
            ),
            "Bisecting the retained soluble domain in half (211..=280) must still trigger DOMAK truncation"
        );
    }

    #[test]
    fn test_lane2_precomputed_3d_dssp_and_disorder_cache_memoize_and_invalidate() {
        let mut p3d = build_compact_lattice_cluster_3d(80);
        let dssp_ptr_1 = std::ptr::from_ref(p3d.dssp());
        let dssp_ptr_2 = std::ptr::from_ref(p3d.dssp());
        assert_eq!(
            dssp_ptr_1, dssp_ptr_2,
            "PrecomputedCluster3d::dssp() must return the memoized OnceLock reference"
        );
        let contacts_ptr_1 = std::ptr::from_ref(p3d.disorder_contacts());
        let contacts_ptr_2 = std::ptr::from_ref(p3d.disorder_contacts());
        assert_eq!(
            contacts_ptr_1, contacts_ptr_2,
            "PrecomputedCluster3d::disorder_contacts() must return the memoized OnceLock reference"
        );
        assert_eq!(p3d.disorder_contacts().lr_atom_mask.len(), 80);

        p3d.invalidate_derived_caches();
        p3d.atoms0.truncate(40);
        p3d.resolved_3d.chain_residues.truncate(40);
        p3d.rep_residues.truncate(40);
        p3d.resolved_3d.ensemble.state0.quality_q.truncate(40);
        assert_eq!(p3d.dssp().states.len(), 40);
        assert_eq!(p3d.disorder_contacts().lr_atom_mask.len(), 40);
    }

    #[test]
    fn test_lane2_single_pass_populate_flags_preserves_unannotated_folded_vs_structured_asymmetry()
    {
        // Compact 60-aa core (atoms 0..60) plus 20-aa isolated extended tail (atoms 60..80)
        // with zero long-range contacts on the tail.
        let mut p3d = build_compact_lattice_cluster_3d(80);
        for (idx, atom) in p3d.atoms0.iter_mut().enumerate().take(80).skip(60) {
            atom.ca = [120.0 + ((idx - 60) as f32) * 3.8, 0.0, 0.0];
        }
        let proj = AtomConstructProjection::identity(80);
        let track = DisorderTemplateTrack::single_track(&p3d, &proj);

        // 1. Annotated PredictedPlddt (quality_q = 92): both FOLDED_3D and STRUCTURED_3D set on tail.
        let ctx_ann = Prepared3dDisorderContext::build(&p3d);
        assert_eq!(
            ctx_ann.fold_authority,
            GlobularFoldAuthority::GlobularCompact
        );
        let (is_ann, flags_ann) = populate_single_track_flags(track, ctx_ann, 80);
        assert!(is_ann);
        assert!(flags_ann[70].has(Residue3dFlags::FOLDED_3D));
        assert!(flags_ann[70].has(Residue3dFlags::STRUCTURED_3D));

        // 2. Unannotated quality track: FOLDED_3D remains set on >=4-aa modeled runs,
        //    whereas STRUCTURED_3D is set strictly by lr_atom_mask (false on isolated tail).
        p3d.resolved_3d.ensemble.state0.quality_q.clear();
        p3d.invalidate_derived_caches();
        let track_unann = DisorderTemplateTrack::single_track(&p3d, &proj);
        let ctx_unann = Prepared3dDisorderContext::build(&p3d);
        assert_eq!(
            ctx_unann.fold_authority,
            GlobularFoldAuthority::GlobularCompact
        );
        assert!(
            !ctx_unann.lr_atom_mask[70],
            "isolated tail residue 70 must have no long-range Cα contacts"
        );
        let (is_ann2, flags_unann) = populate_single_track_flags(track_unann, ctx_unann, 80);
        assert!(!is_ann2);
        assert!(flags_unann[10].has(Residue3dFlags::FOLDED_3D));
        assert!(flags_unann[10].has(Residue3dFlags::STRUCTURED_3D));
        assert!(flags_unann[70].has(Residue3dFlags::FOLDED_3D));
        assert!(
            !flags_unann[70].has(Residue3dFlags::STRUCTURED_3D),
            "Unannotated modeled run without long-range Cα contact must NOT set STRUCTURED_3D"
        );
    }
}
