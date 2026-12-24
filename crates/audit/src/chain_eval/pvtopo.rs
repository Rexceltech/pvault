//! Single-Pass `PVTOPO01 v3` Spine Topology Cache, `eval_chain` Frame Rebasing, and
//! Interval-Scoped `PVTOPO01 v3 + RM-177` 3D Slab Hybrid (`pvault_audit::chain_eval::pvtopo`,
//! `INV-TOPO-SINGLE-PASS-SPINE-1`, `INV-TOPO-MSA-PARITY-1`, `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`,
//! `INV-W3-CLEAVAGE-CROP-SSOT-6`, `INV-SEAM-4`, `INV-W12-PVTOPO-TRANSIT-GATE-4`).

use super::PrecomputedChainSpine;
use super::spine::{
    StandaloneProjected3dTrack, Tm3dChainEvalCache, Tm3dTemplateTrack, TmSpan3dEnvironment,
    evaluate_standalone_span_envs, span_contradicted_by_beta_barrel_spans,
};
use core::cell::RefCell;
use core::num::NonZeroU16;
use pvault_3d::MembraneSlabClass;
use pvault_core::biophysics::pvtopo::{
    CrfState, LineageTax6, Loc10Prediction, LocMotifSpan, MemAssoc4Prediction, ModalityRegime,
    PVTOPO_NUM_CRF_STATES, PvTopo3dInput, PvTopoInput, PvTopoMsaInput, PvTopoPrediction,
    PvTopoScratch, PvTopoSortingSignal, PvTopoSpan, TopoProteinClass, TopoSortingKind,
    infer_pvtopo,
};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, DecisionCostProfile, LipoboxGuardMode, MembraneNTermTopology,
    NTermSpVsTm1Posterior, NtermTopologyEvidence, SignalPeptideOverride,
    SignalPeptidePosteriorBundle, SolubleCoreCropDto, TopologySpanDto, TopologySpanKind,
    best_hessa_window_dg_kcal_overlapping,
    resolve_signal_peptide_posterior_residues_with_lipobox_guard,
};
use pvault_core::types::{
    ClusterId, ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue, SeqHash64, SeqId, TaxId,
};
use pvault_query::service::colabfold::template_resolver::{
    P1dFallbackSpec, for_each_p1d_hit_with_seq_hash_siblings, search_p1d_homolog_cids,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{
    MappedPvTopoModel, PvTopoAfdb3dFeatures, PvTopoPrecomputedHits,
    extract_pvtopo_afdb_3d_features, extract_pvtopo_afdb_3d_features_from_chain,
    extract_pvtopo_msa_features, is_pvtopo_eligible_afdb_source, resolve_pvtopo_lineage_tax6,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;

/// Minimum chain length (`19 aa`) required to execute `PVTOPO01 v3` safely without short-peptide artifacts.
pub(crate) const MIN_PVTOPO_SEQ_LEN: usize = 19;

/// Maximum prefix length (`70 aa`) stored for exact CRF per-position Sec/SPI cleavage marginals.
const MAX_PVTOPO_SP_MARGINAL_PREFIX: usize = 70;

/// Minimum fraction (`70%`) of a `PVTOPO01 v3` TM/OMP span that MUST be modeled in a `Soluble`
/// `RM-177` 3D template before `RM-177` may refute that span (protecting unmodeled C-terminal TM
/// anchors on partial ectodomain crystal structures).
const RM177_SOLUBLE_REFUTATION_MIN_MODELED_PCT: usize = 70;

/// Minimum calibrated N-terminal `Sec/SPI` (or bacterial `Sec/SPII`/`Tat`) posterior probability
/// (`0.50`) required to activate a predicted sorting peptide or hard `SIGNAL_PEPTIDE_IN_CYTOSOLIC`
/// conflict (`INV-W11-SP-POSTERIOR-SSOT-2`, `INV-W13-BACTERIAL-LEADER-CYTO-2`).
pub(crate) const SP_HARD_CONFLICT_MIN_POSTERIOR: f32 = 0.50;

/// Minimum calibrated α-TM posterior probability (`0.50`) required to admit a non-RM-177 candidate
/// TM helix or emit `TM_IN_CYTOSOLIC` / `TM_ANCHOR_IN_SECRETED` (`INV-W13-TM-POSTERIOR-SSOT-1`).
pub(crate) const TM_HARD_CONFLICT_MIN_POSTERIOR: f32 = 0.50;

/// Minimum calibrated `PVTOPO01 v3` orientation posterior probability (`0.85`, Chow 1970 optimal
/// reject option) required to commit `CytosolicInside` or `LumenalOrPeriplasmicOutside` when
/// neither an active `Sec/SPI` signal peptide nor verified 3D structural disulfide sidedness
/// anchors membrane orientation (`INV-W11B-TOPO-SIDEDNESS-1`).
pub(crate) const PVTOPO_ORIENTATION_MIN_CONFIDENCE: f32 = 0.85;

/// Minimum overlap (`10 aa`) with a resolved experimental 3D globular core or mapped Pfam domain
/// sufficient to refute an erroneous `PVTOPO01 v3` organelle transit peptide (`cTP`/`mTP`)
/// (`INV-W12-PVTOPO-TRANSIT-GATE-4`).
const ORGANELLE_TRANSIT_CORE_OVERLAP_MIN_AA: usize = 10;

/// Closed Stage-1 structural sanity verdict for `PVTOPO01 v3` organelle transit peptides
/// (`mTP`/`cTP`), computed once in `cargo_chain` coordinates and shared identically across Stage 1
/// and Stage 4 (`INV-W12-PVTOPO-TRANSIT-GATE-4`, `INV-W3-FORWARD-DAG-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum OrganelleTransitVerdict {
    /// Accepted organelle transit peptide span (`mTP` or `cTP`) in `cargo_chain` coordinates.
    Accepted {
        kind: TopoSortingKind,
        span: ConstructSpan1,
    },
    /// Suppressed because the predicted transit span substantially overlaps a resolved experimental
    /// 3D globular core (`>= 10 aa` or `>= 25%`), overlaps a mapped Pfam domain (`>= 10 aa` or
    /// `>= 25%`), or contains a catalytic Selenocysteine (`Sec`) residue (e.g., GPX1 `cTP 1..=75`).
    SuppressedByCoreOverlap,
    /// Suppressed because `PVTOPO01 v3` predicted a plant chloroplast transit peptide (`cTP`) on a
    /// natively non-plant organism (`Metazoa`, `Fungi`, `Bacteria`, `Archaea`) lacking plastid /
    /// chloroplast compartment hints (strictly decoupled from heterologous `ExpressionHost`).
    SuppressedByNonPlantTaxonomy,
    /// No `mTP`/`cTP` sorting signal predicted by `PVTOPO01 v3`.
    #[default]
    None,
}

impl OrganelleTransitVerdict {
    #[inline]
    #[must_use]
    pub(crate) const fn accepted_span(self) -> Option<ConstructSpan1> {
        match self {
            Self::Accepted { span, .. } => Some(span),
            Self::SuppressedByCoreOverlap | Self::SuppressedByNonPlantTaxonomy | Self::None => None,
        }
    }
}

/// Read-only Stage-1 evidence bundle (`cargo_chain` coordinates) governing
/// [`PvTopoSpineCache::evaluate_organelle_transit_verdict`] (`INV-W12-PVTOPO-TRANSIT-GATE-4`).
pub(crate) struct OrganelleTransitGateCtx<'a> {
    pub(crate) taxonomic_kingdom: super::biology::TaxonomicKingdom,
    pub(crate) compartment_hints: &'a [String],
    pub(crate) experimental_modeled_proj: Option<&'a crate::projection::AtomConstructProjection>,
    pub(crate) pfam_domain_spans: &'a [ConstructSpan1],
}

fn has_plastid_or_chloroplast_hint(hints: &[String]) -> bool {
    hints.iter().any(|h| {
        let lower = h.to_ascii_lowercase();
        lower.contains("chloroplast")
            || lower.contains("plastid")
            || lower.contains("thylakoid")
            || lower.contains("stroma")
    })
}

/// Closed 1-byte physical sidedness anchor derived from verified Stage-3 3D structural disulfide
/// pairs strictly outside `TransmembraneHelix` spans (`INV-W11B-TOPO-SIDEDNESS-1`,
/// Bulleid & Ellgaard 2011).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum DisulfideSidednessAnchor {
    /// Zero qualifying extra-TM structural 3D disulfides.
    #[default]
    None = 1,
    /// `>= 1` qualifying extra-TM disulfide pair and ALL pairs reside on even TM-alternating
    /// segments (`seg_idx % 2 == 0`) => ER-lumenal/extracellular side is even => N-term Outside.
    ConsistentOutsideEven = 2,
    /// `>= 1` qualifying extra-TM disulfide pair and ALL pairs reside on odd TM-alternating
    /// segments (`seg_idx % 2 == 1`) => ER-lumenal/extracellular side is odd => N-term Inside.
    ConsistentOutsideOdd = 3,
    /// Qualifying disulfides appear on BOTH alternating sides OR a pair bridges opposite parities
    /// across an odd number of TM spans => fail safe to `MembraneNTermTopology::Indeterminate`.
    Conflicting = 4,
}

const _: () = assert!(core::mem::size_of::<DisulfideSidednessAnchor>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideSidednessAnchor>>() == 1);

impl DisulfideSidednessAnchor {
    /// Resolves this physical disulfide anchor into an explicit [`MembraneNTermTopology`] when
    /// informative (`ConsistentOutsideEven` -> `Outside`, `ConsistentOutsideOdd` -> `Inside`,
    /// `Conflicting` -> `Indeterminate`), or `None` when zero qualifying extra-TM disulfides exist.
    #[inline]
    #[must_use]
    pub(crate) const fn resolve_topology(self) -> Option<MembraneNTermTopology> {
        match self {
            Self::None => None,
            Self::ConsistentOutsideEven => Some(MembraneNTermTopology::LumenalOrPeriplasmicOutside),
            Self::ConsistentOutsideOdd => Some(MembraneNTermTopology::CytosolicInside),
            Self::Conflicting => Some(MembraneNTermTopology::Indeterminate),
        }
    }
}

/// Evaluates [`DisulfideSidednessAnchor`] from verified 3D `disulfide_pairs` against sorted
/// 1-based `tm_spans` in the same coordinate frame (`INV-W11B-TOPO-SIDEDNESS-1`), excluding:
/// - pairs touching any `metal_coordinated_residues` (e.g., cytosolic Zn-fingers),
/// - catalytic redox `CXXC`/`CxxxxC` pairs inside domain-scoped `redox_scope`, and
/// - pairs where either cysteine lies inside any `TransmembraneHelix` span.
#[must_use]
pub(crate) fn evaluate_disulfide_sidedness_anchor(
    disulfide_pairs: &[pvault_3d::DisulfideCysPairDto],
    sorted_tm_spans: &[ConstructSpan1],
    metal_coordinated_residues: &[pvault_core::types::ConstructPos1],
    redox_scope: &crate::cys_partition::RedoxCxxcScope,
) -> DisulfideSidednessAnchor {
    if disulfide_pairs.is_empty() || sorted_tm_spans.is_empty() {
        return DisulfideSidednessAnchor::None;
    }
    let in_any_tm = |pos1: u16| -> bool {
        sorted_tm_spans
            .iter()
            .any(|sp| pos1 >= sp.start_1based() && pos1 <= sp.end_1based())
    };
    let seg_parity = |pos1: u16| -> usize {
        sorted_tm_spans
            .iter()
            .filter(|sp| sp.end_1based() < pos1)
            .count()
            % 2
    };
    let mut saw_even = false;
    let mut saw_odd = false;
    for pair in disulfide_pairs {
        let ri = pair.res_i_1based;
        let rj = pair.res_j_1based;
        if redox_scope.is_catalytic_pair(ri, rj)
            || metal_coordinated_residues.contains(&ri)
            || metal_coordinated_residues.contains(&rj)
            || in_any_tm(ri.get())
            || in_any_tm(rj.get())
        {
            continue;
        }
        let pi = seg_parity(ri.get());
        let pj = seg_parity(rj.get());
        if pi != pj {
            return DisulfideSidednessAnchor::Conflicting;
        }
        if pi == 0 {
            saw_even = true;
        } else {
            saw_odd = true;
        }
        if saw_even && saw_odd {
            return DisulfideSidednessAnchor::Conflicting;
        }
    }
    match (saw_even, saw_odd) {
        (true, false) => DisulfideSidednessAnchor::ConsistentOutsideEven,
        (false, true) => DisulfideSidednessAnchor::ConsistentOutsideOdd,
        (true, true) => DisulfideSidednessAnchor::Conflicting,
        (false, false) => DisulfideSidednessAnchor::None,
    }
}

/// Compact 4-byte per-residue polarity-separated CRF orientation posterior (`4 B/res` vs.
/// `52 B/res` full `[f32; 13]` matrix; `INV-W11B-TOPO-ORIENTATION-ANCHOR-1`).
///
/// Strictly decouples loop-side posteriors (`loop_in`, `loop_out`) from directed TM-crossing
/// posteriors (`tm_in_to_out`, `tm_out_to_in`) — each stored as an 8-bit quantized probability
/// `round(p * 255)` — so post-TM1 opposite-side loops on `RM-177` slab overhangs or CRF edge
/// transitions never invert or dilute TM1 crossing confidence.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct OrientationPosteriorQ8 {
    pub(crate) loop_in: u8,
    pub(crate) loop_out: u8,
    pub(crate) tm_in_to_out: u8,
    pub(crate) tm_out_to_in: u8,
}

const _: () = assert!(core::mem::size_of::<OrientationPosteriorQ8>() == 4);

impl OrientationPosteriorQ8 {
    #[inline]
    #[must_use]
    fn quantize_prob(p: f32) -> u8 {
        if !p.is_finite() {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped finite probability in [0.0, 1.0] * 255.0 rounded fits exactly in u8 (0..=255)"
        )]
        {
            (p.clamp(0.0, 1.0) * 255.0).round() as u8
        }
    }

    #[inline]
    #[must_use]
    fn from_crf_row(row: &[f32; PVTOPO_NUM_CRF_STATES]) -> Self {
        let loop_in = row[CrfState::Inside.index()] + row[CrfState::OmpPeriplasm.index()];
        let loop_out = row[CrfState::Outside.index()]
            + row[CrfState::OmpOutside.index()]
            + row[CrfState::SecSpi.index()];
        let tm_in_to_out =
            row[CrfState::AlphaTmInToOut.index()] + row[CrfState::BetaOmpInToOut.index()];
        let tm_out_to_in =
            row[CrfState::AlphaTmOutToIn.index()] + row[CrfState::BetaOmpOutToIn.index()];
        Self {
            loop_in: Self::quantize_prob(loop_in),
            loop_out: Self::quantize_prob(loop_out),
            tm_in_to_out: Self::quantize_prob(tm_in_to_out),
            tm_out_to_in: Self::quantize_prob(tm_out_to_in),
        }
    }

    fn rebase_from_cargo_posteriors(
        posteriors: &[[f32; PVTOPO_NUM_CRF_STATES]],
        offset: usize,
        eval_len: usize,
    ) -> Vec<Self> {
        if posteriors.is_empty() || eval_len == 0 {
            return Vec::new();
        }
        let prefix_q8 = Self::from_crf_row(&posteriors[0]);
        let suffix_q8 = posteriors.last().map_or(prefix_q8, Self::from_crf_row);
        let mut out_q8 = vec![suffix_q8; eval_len];
        for slot in out_q8.iter_mut().take(offset.min(eval_len)) {
            *slot = prefix_q8;
        }
        let p_copy = posteriors.len().min(eval_len.saturating_sub(offset));
        for (dst, row) in out_q8[offset..offset + p_copy]
            .iter_mut()
            .zip(posteriors[..p_copy].iter())
        {
            *dst = Self::from_crf_row(row);
        }
        out_q8
    }
}

/// Minimum calibrated N-terminal `PVTOPO01` `Sec/SPI` posterior (`0.50`, unified SSOT with
/// [`SP_HARD_CONFLICT_MIN_POSTERIOR`]) required before snapping a von Heijne `(-3, -1)`
/// cleavage-blocked raw Viterbi argmax to a biochemically competent neighboring cleavage site
/// within `±3 aa` (`INV-B1`, `INV-SP-SNAP-FLOOR-SSOT-1`).
const PVTOPO_SP_SNAP_MIN_POSTERIOR: f32 = SP_HARD_CONFLICT_MIN_POSTERIOR;

/// Half-width (`±3 aa`) searched around a cleavage-blocked `PVTOPO01` raw argmax cleavage site
/// (`INV-B1`).
const PVTOPO_SP_SNAP_WINDOW_AA: u16 = 3;

/// Minimum joint von Heijne `(-3, -1)` likelihood-ratio product (`L_{-3} * L_{-1} >= 1.0`)
/// required for a snapped cleavage site so genuinely blocked leaders never snap into hydrophobic
/// `h`-region `L/I` runs (`INV-B1`).
const PVTOPO_SP_SNAP_MIN_VH_PAIR_LR: f64 = 1.0;

/// Canonical Nielsen & Krogh (1998) / von Heijne (1986) Sec/SPI cleavage-site emission likelihood
/// ratios for positions `(-3, -1, +1)` indexed by `Residue::as_u8()` (`0..20` canonical AAs).
const VH_EMIT_M3_20: [f64; 20] = [
    3.595_834, // A
    3.219_474, // C
    0.026_777, // D
    0.038_144, // E
    0.123_596, // F
    0.805_094, // G
    0.146_207, // H
    1.245_290, // I
    0.040_350, // K
    0.423_929, // L
    0.250_139, // M
    0.226_644, // N
    0.065_172, // P
    0.065_532, // Q
    0.073_417, // R
    1.791_659, // S
    1.693_287, // T
    4.226_041, // V
    0.091_624, // W
    0.141_572, // Y
];

const VH_EMIT_M1_20: [f64; 20] = [
    8.303_110, // A
    3.304_866, // C
    0.004_000, // D
    0.004_000, // E
    0.004_000, // F
    2.770_022, // G
    0.004_000, // H
    0.004_000, // I
    0.004_000, // K
    0.004_000, // L
    0.004_000, // M
    0.004_000, // N
    0.004_000, // P
    0.004_000, // Q
    0.004_000, // R
    2.327_606, // S
    0.576_160, // T
    0.114_979, // V
    0.004_000, // W
    0.004_000, // Y
];

const VH_EMIT_P1_20: [f64; 20] = [
    1.778_521, // A
    0.829_730, // C
    1.204_731, // D
    1.138_601, // E
    0.897_038, // F
    0.691_150, // G
    1.164_087, // H
    0.685_872, // I
    0.843_857, // K
    0.744_966, // L
    1.026_556, // M
    0.760_962, // N
    0.005_000, // P
    3.140_648, // Q
    0.834_726, // R
    1.144_503, // S
    0.944_463, // T
    0.605_401, // V
    0.772_207, // W
    1.033_136, // Y
];

/// Evaluates whether candidate 1-based cleavage site `cleave_end1` satisfies the canonical
/// von Heijne (1986) `(-3, -1)` cleavage-competence floor (`detect_spase_i_cleavage_block_at == None`,
/// `P1' != Pro`, small-neutral `-1` in `{A, G, S, C, T, V}`, and joint `L_{-3} * L_{-1} >= 1.0`),
/// returning the positive `L_{-3} * L_{-1} * L_{+1}` likelihood-ratio product (`INV-B1`).
fn von_heijne_competent_cleavage_lr(residues: &[Residue], cleave_end1: u16) -> Option<f64> {
    let end = usize::from(cleave_end1);
    if end < pvault_core::biophysics::SIGNALP_HMM_MIN_CLEAVAGE_POS || end >= residues.len() {
        return None;
    }
    if pvault_core::biophysics::detect_spase_i_cleavage_block_at(residues, cleave_end1).is_some() {
        return None;
    }
    let r_m3 = residues[end - 3];
    let r_m1 = residues[end - 1];
    let r_p1 = residues[end];
    if r_p1 == Residue::P {
        return None;
    }
    if !matches!(
        r_m1,
        Residue::A | Residue::G | Residue::S | Residue::C | Residue::T | Residue::V
    ) {
        return None;
    }
    let idx_m3 = usize::from(r_m3.as_u8());
    let idx_m1 = usize::from(r_m1.as_u8());
    let idx_p1 = usize::from(r_p1.as_u8());
    if idx_m3 >= 20 || idx_m1 >= 20 || idx_p1 >= 20 {
        return None;
    }
    let pair_lr = VH_EMIT_M3_20[idx_m3] * VH_EMIT_M1_20[idx_m1];
    if !pair_lr.is_finite() || pair_lr < PVTOPO_SP_SNAP_MIN_VH_PAIR_LR {
        return None;
    }
    let total_lr = pair_lr * VH_EMIT_P1_20[idx_p1];
    (total_lr.is_finite() && total_lr > 0.0).then_some(total_lr)
}

/// Computes the exact prefix-CRF cleavage posterior `P(cleave = c) = P(y_{c-1} = SecSpi) - P(y_c = SecSpi)`
/// safely via checked `.get(...)` indexing (`0.0` if out-of-bounds or non-finite; `INV-B1`).
#[inline]
fn crf_local_cleavage_posterior(
    state_posteriors: &[[f32; PVTOPO_NUM_CRF_STATES]],
    cleave_end1: u16,
) -> f64 {
    let end = usize::from(cleave_end1);
    let sec_idx = CrfState::SecSpi.index();
    let Some(prev_row) = end.checked_sub(1).and_then(|i| state_posteriors.get(i)) else {
        return 0.0;
    };
    let Some(next_row) = state_posteriors.get(end) else {
        return 0.0;
    };
    let p_prev = prev_row[sec_idx];
    let p_next = next_row[sec_idx];
    if p_prev.is_finite() && p_next.is_finite() {
        f64::from((p_prev - p_next).clamp(0.0, 1.0))
    } else {
        0.0
    }
}

/// Pure sequence-based `±3 aa` von Heijne `(-3, -1)` cleavage snapping for admitted
/// (`p_sec_spi >= SP_HARD_CONFLICT_MIN_POSTERIOR == 0.50`) `PVTOPO01` `Sec/SPI` predictions whose
/// raw Viterbi argmax lands on a cleavage-blocked residue (`INV-B1`, `INV-SP-SNAP-FLOOR-SSOT-1`).
///
/// Ranks biochemically competent candidates in `[max(15, raw - 3)..=min(L - 1, raw + 3)]` by
/// exact Bayesian log-score `ln(p_cleave_crf(c).max(1e-4)) + ln(L_vonHeijne(-3, -1, +1))`,
/// breaking ties by proximity `|c - raw|` and then smaller `c`. Returns `raw_end` unchanged when
/// already unblocked, below `0.50` posterior, or no competent site exists in `±3 aa`.
#[must_use]
pub(crate) fn snap_sec_spi_cleavage_if_blocked(
    pred: &PvTopoPrediction,
    residues: &[Residue],
    raw_end: u16,
    p_sec_spi: f32,
) -> u16 {
    let min_end =
        u16::try_from(pvault_core::biophysics::SIGNALP_HMM_MIN_CLEAVAGE_POS).unwrap_or(15);
    let max_end = u16::try_from(residues.len().saturating_sub(1)).unwrap_or(u16::MAX);
    if !p_sec_spi.is_finite()
        || p_sec_spi < PVTOPO_SP_SNAP_MIN_POSTERIOR
        || raw_end < min_end
        || usize::from(raw_end) > residues.len()
        || max_end < min_end
    {
        return raw_end;
    }
    if pvault_core::biophysics::detect_spase_i_cleavage_block_at(residues, raw_end).is_none() {
        return raw_end;
    }

    let lo = raw_end
        .saturating_sub(PVTOPO_SP_SNAP_WINDOW_AA)
        .max(min_end);
    let hi = raw_end
        .saturating_add(PVTOPO_SP_SNAP_WINDOW_AA)
        .min(max_end);
    let mut best: Option<(u16, f64, u16)> = None;
    for cand in lo..=hi {
        if cand == raw_end {
            continue;
        }
        let Some(vh_lr) = von_heijne_competent_cleavage_lr(residues, cand) else {
            continue;
        };
        let p_crf = crf_local_cleavage_posterior(&pred.state_posteriors, cand);
        let score = p_crf.max(1e-4).ln() + vh_lr.ln();
        if !score.is_finite() {
            continue;
        }
        let dist = cand.abs_diff(raw_end);
        let is_better = match best {
            None => true,
            Some((best_c, best_score, best_dist)) => {
                (score - best_score) > 1e-12
                    || ((score - best_score).abs() <= 1e-12
                        && (dist < best_dist || (dist == best_dist && cand < best_c)))
            }
        };
        if is_better {
            best = Some((cand, score, dist));
        }
    }
    best.map_or(raw_end, |(c, _, _)| c)
}

/// Single-authority Stage-1 gate for `PVTOPO01 v3` `Sec/SPI` predictions: accepts
/// `TopoSortingKind::SecSpi` strictly when the calibrated N-terminal marginal posterior
/// `p_sec_spi` is finite and `>= SP_HARD_CONFLICT_MIN_POSTERIOR` (`0.50`), and applies pure
/// sequence-based `±3 aa` von Heijne `(-3, -1)` cleavage snapping when `residues` is supplied
/// (`INV-W11-SP-POSTERIOR-SSOT-2`, `INV-B1`).
#[inline]
#[must_use]
pub(crate) fn validated_sec_spi_cleavage_end_with_residues(
    pred: &PvTopoPrediction,
    residues: Option<&[Residue]>,
) -> Option<u16> {
    let sig = pred
        .sorting_signal
        .filter(|s| s.kind == TopoSortingKind::SecSpi)?;
    let p_sec_spi = pred
        .state_posteriors
        .first()
        .map_or(0.0, |row| row[CrfState::SecSpi.index()]);
    if !p_sec_spi.is_finite() || p_sec_spi < SP_HARD_CONFLICT_MIN_POSTERIOR {
        return None;
    }
    let snapped = match residues {
        Some(res) => snap_sec_spi_cleavage_if_blocked(pred, res, sig.cleavage_end0, p_sec_spi),
        None => sig.cleavage_end0,
    };
    Some(snapped)
}

/// Backwards-compatible wrapper without sequence snapping (used by synthetic prediction tests
/// lacking amino-acid sequences). Production callers must pass sequences via
/// [`validated_sec_spi_cleavage_end_with_residues`].
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn validated_sec_spi_cleavage_end(pred: &PvTopoPrediction) -> Option<u16> {
    validated_sec_spi_cleavage_end_with_residues(pred, None)
}

/// Extracts the calibrated N-terminal CRF marginal posterior `P(state_0 == sig.kind)` in `[0, 1]`
/// (`0.0` if absent or non-finite; `INV-W13-BACTERIAL-LEADER-CYTO-2`).
#[inline]
#[must_use]
fn extract_sorting_signal_posterior(
    state_posteriors: &[[f32; PVTOPO_NUM_CRF_STATES]],
    sig: Option<PvTopoSortingSignal>,
) -> f32 {
    let Some(sig) = sig else {
        return 0.0;
    };
    let state = match sig.kind {
        TopoSortingKind::SecSpi => CrfState::SecSpi,
        TopoSortingKind::SecSpii => CrfState::SecSpii,
        TopoSortingKind::Tat => CrfState::Tat,
        TopoSortingKind::Mtp => CrfState::Mtp,
        TopoSortingKind::Ctp => CrfState::Ctp,
    };
    match state_posteriors.first().map(|row| row[state.index()]) {
        Some(p) if p.is_finite() => p.clamp(0.0, 1.0),
        _ => 0.0,
    }
}

/// Extracts the peak calibrated CRF α-TM marginal posterior (`p_in_out + p_out_in`) across a
/// `1-based` inclusive `PvTopoSpan` (`0.0` if empty or non-finite; `INV-W13-TM-POSTERIOR-SSOT-1`).
#[inline]
#[must_use]
fn extract_alpha_tm_span_peak_posterior(
    state_posteriors: &[[f32; PVTOPO_NUM_CRF_STATES]],
    span: PvTopoSpan,
) -> f32 {
    let s0 = usize::from(span.start_1based.saturating_sub(1)).min(state_posteriors.len());
    let e0 = usize::from(span.end_1based).min(state_posteriors.len());
    if s0 >= e0 {
        return 0.0;
    }
    let tm_in = CrfState::AlphaTmInToOut.index();
    let tm_out = CrfState::AlphaTmOutToIn.index();
    let mut peak = 0.0_f32;
    for row in &state_posteriors[s0..e0] {
        let p = row[tm_in] + row[tm_out];
        if p.is_finite() {
            peak = peak.max(p.clamp(0.0, 1.0));
        }
    }
    peak
}

/// Minimum overlap (`5 aa`) for an `RM-177` `AlphaTm` slab span to govern a `PVTOPO01 v3` span.
const RM177_SPAN_OVERLAP_MIN_AA: u16 = 5;

/// Lightweight 1D `PVTOPO01 v3` leader summary evaluated on `expressed_chain` whenever
/// `expressed_chain.residues != eval_chain.residues` (e.g., N-terminal built-in fusions such as
/// `MBP-TEV-SP-Cargo`, `MalE-MBP-TEV-GPX4`, `IgK-Fc-Cargo`; `INV-SEAM-4`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExpressedLeaderPvTopoSummary {
    pub(crate) sorting_signal: Option<PvTopoSortingSignal>,
    pub(crate) sorting_signal_posterior: f32,
    pub(crate) cleavage_end0: Option<u16>,
    pub(crate) p_sec_spi: f32,
    pub(crate) p_tm1: f32,
    pub(crate) sec_spi_marginals: Vec<f32>,
}

impl ExpressedLeaderPvTopoSummary {
    fn from_prediction(pred: &PvTopoPrediction, residues: &[Residue]) -> Self {
        let sec_spi_cleavage = validated_sec_spi_cleavage_end_with_residues(pred, Some(residues));
        let sorting_signal = pred
            .sorting_signal
            .filter(|s| s.kind != TopoSortingKind::SecSpi || sec_spi_cleavage.is_some())
            .map(|mut s| {
                if s.kind == TopoSortingKind::SecSpi
                    && let Some(end) = sec_spi_cleavage
                {
                    s.cleavage_end0 = end;
                }
                s
            });
        let sorting_signal_posterior =
            extract_sorting_signal_posterior(&pred.state_posteriors, sorting_signal);
        let (p_sec_spi, p_tm1, sec_spi_marginals) =
            extract_nterm_posteriors(&pred.state_posteriors);
        Self {
            sorting_signal,
            sorting_signal_posterior,
            cleavage_end0: sec_spi_cleavage,
            p_sec_spi,
            p_tm1,
            sec_spi_marginals,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn sp_override(&self) -> SignalPeptideOverride {
        SignalPeptideOverride::NeuralPredicted {
            cleavage_end: self.cleavage_end0.and_then(NonZeroU16::new),
        }
    }
}

/// Single-pass `eval_chain`-aligned `PVTOPO01 v3` topology & sorting-signal cache stored on
/// [`PrecomputedChainSpine`] (`INV-TOPO-SINGLE-PASS-SPINE-1`).
///
/// Computed at most once per unique full-length chain inside `build_fresh_chain_spine`, rebased
/// deterministically from `cargo_chain` into `eval_chain` coordinates (`+cargo_offset_in_eval`),
/// and shared across Stage 1–4 consumers and homomer clones.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PvTopoSpineCache {
    pub(crate) eval_len: usize,
    pub(crate) cargo_offset_in_eval: u16,
    pub(crate) regime: ModalityRegime,
    pub(crate) primary_class: TopoProteinClass,
    pub(crate) sorting_signal: Option<PvTopoSortingSignal>,
    /// Calibrated N-terminal CRF marginal posterior for `sorting_signal` (`0.0` if absent).
    pub(crate) sorting_signal_posterior: f32,
    /// `Some(end)` strictly when `sorting_signal.kind == TopoSortingKind::SecSpi`, in `eval_chain` coords.
    pub(crate) cleavage_end0: Option<u16>,
    pub(crate) alpha_tm_spans: Vec<ConstructSpan1>,
    /// Peak calibrated CRF α-TM marginal posterior parallel 1:1 with `alpha_tm_spans`.
    pub(crate) alpha_tm_span_posteriors: Vec<f32>,
    pub(crate) beta_omp_spans: Vec<ConstructSpan1>,
    pub(crate) state_path: Vec<CrfState>,
    pub(crate) orientation_posteriors_q8: Vec<OrientationPosteriorQ8>,
    pub(crate) p_sec_spi: f32,
    pub(crate) p_tm1: f32,
    pub(crate) sec_spi_marginals: Vec<f32>,
    /// Native cargo `PVTOPO05` 10-compartment localization with `motif_spans` rebased into
    /// `eval_chain` 1-based closed coordinates (`+cargo_offset_in_eval`, validated `1..=eval_len`).
    pub(crate) loc10: Loc10Prediction,
    /// Native cargo `PVTOPO05` 4-class `DeepLoc 2.1` membrane association posteriors.
    pub(crate) mem_assoc4: MemAssoc4Prediction,
    pub(crate) expressed_leader_pred: Option<ExpressedLeaderPvTopoSummary>,
}

fn rebase_loc10_to_eval_frame(
    cargo_loc10: &Loc10Prediction,
    cargo_offset_in_eval: u16,
    eval_len: usize,
) -> Loc10Prediction {
    let offset_u32 = u32::from(cargo_offset_in_eval);
    let eval_len_u32 = u32::try_from(eval_len).unwrap_or(u32::MAX);
    let mut motif_spans = [None; pvault_core::biophysics::pvtopo::PVTOPO_NUM_LOC_CLASSES];
    for (dst, src_opt) in motif_spans.iter_mut().zip(cargo_loc10.motif_spans.iter()) {
        *dst = src_opt.and_then(|ms| {
            if ms.start_1based == 0 || ms.end_1based < ms.start_1based {
                return None;
            }
            let start_1based = ms.start_1based.checked_add(offset_u32)?;
            let end_1based = ms.end_1based.checked_add(offset_u32)?;
            if end_1based > eval_len_u32 || u16::try_from(end_1based).is_err() {
                return None;
            }
            Some(LocMotifSpan {
                start_1based,
                end_1based,
                attention_mass: ms.attention_mass,
            })
        });
    }
    Loc10Prediction {
        probs: cargo_loc10.probs,
        motif_spans,
    }
}

fn rebase_pvtopo_state_path(
    cargo_state_path: &[CrfState],
    offset: usize,
    eval_len: usize,
) -> Vec<CrfState> {
    let bg = |s: CrfState| {
        if matches!(s, CrfState::Outside | CrfState::OmpOutside) {
            CrfState::Outside
        } else {
            CrfState::Inside
        }
    };
    let prefix_bg = cargo_state_path
        .first()
        .copied()
        .map_or(CrfState::Inside, bg);
    let suffix_bg = cargo_state_path
        .last()
        .copied()
        .map_or(CrfState::Inside, bg);
    let mut state_path = vec![suffix_bg; eval_len];
    for slot in state_path.iter_mut().take(offset.min(eval_len)) {
        *slot = prefix_bg;
    }
    let copy_len = cargo_state_path.len().min(eval_len.saturating_sub(offset));
    state_path[offset..offset + copy_len].copy_from_slice(&cargo_state_path[..copy_len]);
    state_path
}

impl PvTopoSpineCache {
    /// Rebases a raw `cargo_chain` [`PvTopoPrediction`] into `eval_chain` coordinates
    /// (`0..eval_len`, shifted by `+cargo_offset_in_eval`), optionally applying pure
    /// sequence-based `±3 aa` von Heijne `(-3, -1)` cleavage snapping on `cargo_residues` (`INV-B1`).
    #[must_use]
    pub(crate) fn from_cargo_prediction_with_residues(
        pred: &PvTopoPrediction,
        cargo_residues: Option<&[Residue]>,
        cargo_offset_in_eval: u16,
        eval_len: usize,
        expressed_leader_pred: Option<ExpressedLeaderPvTopoSummary>,
    ) -> Self {
        let offset = usize::from(cargo_offset_in_eval);
        let eval_len_u16 = u16::try_from(eval_len).unwrap_or(u16::MAX);

        let gated_sec_spi = validated_sec_spi_cleavage_end_with_residues(pred, cargo_residues);
        let raw_sorting_signal = pred
            .sorting_signal
            .filter(|s| s.kind != TopoSortingKind::SecSpi || gated_sec_spi.is_some())
            .map(|mut s| {
                if s.kind == TopoSortingKind::SecSpi
                    && let Some(end) = gated_sec_spi
                {
                    s.cleavage_end0 = end;
                }
                s
            });
        let sorting_signal_posterior =
            extract_sorting_signal_posterior(&pred.state_posteriors, raw_sorting_signal);
        let sorting_signal = raw_sorting_signal.and_then(|sig| {
            let shifted_end = sig
                .cleavage_end0
                .saturating_add(cargo_offset_in_eval)
                .min(eval_len_u16);
            (shifted_end > cargo_offset_in_eval).then_some(PvTopoSortingSignal {
                kind: sig.kind,
                cleavage_end0: shifted_end,
            })
        });
        let cleavage_end0 = sorting_signal
            .filter(|s| s.kind == TopoSortingKind::SecSpi)
            .map(|s| s.cleavage_end0);

        let (alpha_tm_spans, alpha_tm_span_posteriors) = rebase_gated_pvtopo_alpha_tm_spans(
            &pred.alpha_tm_spans,
            &pred.state_posteriors,
            cargo_offset_in_eval,
            eval_len_u16,
        );
        let beta_omp_spans =
            rebase_pvtopo_spans(&pred.beta_omp_spans, cargo_offset_in_eval, eval_len_u16);

        let state_path = rebase_pvtopo_state_path(&pred.state_path, offset, eval_len);

        let orientation_posteriors_q8 = OrientationPosteriorQ8::rebase_from_cargo_posteriors(
            &pred.state_posteriors,
            offset,
            eval_len,
        );

        let (p_sec_spi, p_tm1, cargo_marginals) = extract_nterm_posteriors(&pred.state_posteriors);
        let marginal_len = eval_len.min(MAX_PVTOPO_SP_MARGINAL_PREFIX);
        let mut sec_spi_marginals = vec![0.0f32; marginal_len];
        if offset < marginal_len {
            let m_copy = cargo_marginals.len().min(marginal_len - offset);
            sec_spi_marginals[offset..offset + m_copy].copy_from_slice(&cargo_marginals[..m_copy]);
            // Preserve cleavage probability across stripped short N-tags preceding a cargo SP.
            if offset > 0 && m_copy > 0 && cleavage_end0.is_some() {
                let lead_p = cargo_marginals[0];
                for slot in &mut sec_spi_marginals[..offset] {
                    *slot = lead_p;
                }
            }
        }

        let loc10 = rebase_loc10_to_eval_frame(&pred.loc10, cargo_offset_in_eval, eval_len);

        Self {
            eval_len,
            cargo_offset_in_eval,
            regime: pred.regime,
            primary_class: pred.primary_class,
            sorting_signal,
            sorting_signal_posterior,
            cleavage_end0,
            alpha_tm_spans,
            alpha_tm_span_posteriors,
            beta_omp_spans,
            state_path,
            orientation_posteriors_q8,
            p_sec_spi,
            p_tm1,
            sec_spi_marginals,
            loc10,
            mem_assoc4: pred.mem_assoc4,
            expressed_leader_pred,
        }
    }

    /// Materializes the factual `eval_chain`-framed [`crate::dto::SubcellularLocalizationDto`]
    /// from multimodal cargo `PVTOPO05` predictions (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
    #[must_use]
    pub(crate) fn to_subcellular_localization_dto(&self) -> crate::dto::SubcellularLocalizationDto {
        crate::dto::SubcellularLocalizationDto::from_pvtopo_predictions(
            &self.loc10,
            &self.mem_assoc4,
            self.eval_len,
        )
    }

    /// Convenience constructor for synthetic tests lacking cargo amino-acid residues.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_cargo_prediction(
        pred: &PvTopoPrediction,
        cargo_offset_in_eval: u16,
        eval_len: usize,
        expressed_leader_pred: Option<ExpressedLeaderPvTopoSummary>,
    ) -> Self {
        Self::from_cargo_prediction_with_residues(
            pred,
            None,
            cargo_offset_in_eval,
            eval_len,
            expressed_leader_pred,
        )
    }

    /// Returns the authoritative [`SignalPeptideOverride::NeuralPredicted`] in `eval_chain` coordinates.
    #[inline]
    #[must_use]
    pub(crate) fn sp_override(&self) -> SignalPeptideOverride {
        SignalPeptideOverride::NeuralPredicted {
            cleavage_end: self.cleavage_end0.and_then(NonZeroU16::new),
        }
    }

    /// Returns the authoritative [`SignalPeptideOverride::NeuralPredicted`] in `expressed_chain` coordinates.
    #[inline]
    #[must_use]
    pub(crate) fn expressed_sp_override(&self) -> SignalPeptideOverride {
        self.expressed_leader_pred.as_ref().map_or_else(
            || self.sp_override(),
            ExpressedLeaderPvTopoSummary::sp_override,
        )
    }

    /// Returns `true` iff `PVTOPO01 v2` predicted a `Sec/SPI` signal peptide on `eval_chain`.
    #[inline]
    #[must_use]
    pub(crate) const fn has_sec_spi(&self) -> bool {
        self.cleavage_end0.is_some()
    }

    /// Returns `true` iff `PVTOPO01 v3` predicted a prokaryotic `Sec/SPII` lipoprotein leader on
    /// either `expressed_chain` or `eval_chain`.
    #[inline]
    #[must_use]
    pub(crate) fn has_sec_spii(&self) -> bool {
        self.sorting_signal
            .is_some_and(|s| s.kind == TopoSortingKind::SecSpii)
            || self.expressed_leader_pred.as_ref().is_some_and(|e| {
                e.sorting_signal
                    .is_some_and(|s| s.kind == TopoSortingKind::SecSpii)
            })
    }

    /// Extracts the validated N-terminal cleaved sorting leader in `cargo_chain` coordinates
    /// (`Sec/SPI`, Stage-1-accepted `mTP`/`cTP`, or `p >= 0.50` bacterial `Tat`/`Sec/SPII`) for
    /// Construct Audit Layer-2 intent-aware leader excision and overhang masking
    /// (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`, `INV-W12-PVTOPO-TRANSIT-GATE-4`).
    #[must_use]
    pub(crate) fn extract_validated_predicted_leader(
        &self,
        sp_cleavage_pos: Option<ConstructPos1>,
        organelle_verdict: OrganelleTransitVerdict,
        cargo_len: usize,
    ) -> Option<super::pvvep::AuditPredictedLeaderSpan> {
        use super::pvvep::{AuditPredictedLeaderKind, AuditPredictedLeaderSpan};

        if let Some(pos) = sp_cleavage_pos
            && pos.get() >= 10
            && usize::from(pos.get()) < cargo_len
        {
            return Some(AuditPredictedLeaderSpan {
                kind: AuditPredictedLeaderKind::SecSpi,
                end_1based: pos,
            });
        }
        if let OrganelleTransitVerdict::Accepted { kind, span } = organelle_verdict
            && span.start_1based() == 1
            && span.end_1based() >= 10
            && usize::from(span.end_1based()) < cargo_len
            && let Some(end_1based) = ConstructPos1::new(span.end_1based())
        {
            let leader_kind = match kind {
                TopoSortingKind::Ctp => AuditPredictedLeaderKind::Ctp,
                _ => AuditPredictedLeaderKind::Mtp,
            };
            return Some(AuditPredictedLeaderSpan {
                kind: leader_kind,
                end_1based,
            });
        }
        if let Some(sig) = self.sorting_signal
            && matches!(sig.kind, TopoSortingKind::Tat | TopoSortingKind::SecSpii)
            && self.sorting_signal_posterior.is_finite()
            && self.sorting_signal_posterior >= SP_HARD_CONFLICT_MIN_POSTERIOR
            && sig.cleavage_end0 >= 10
            && usize::from(sig.cleavage_end0) < cargo_len
            && let Some(end_1based) = ConstructPos1::new(sig.cleavage_end0)
        {
            let leader_kind = match sig.kind {
                TopoSortingKind::SecSpii => AuditPredictedLeaderKind::SecSpii,
                _ => AuditPredictedLeaderKind::Tat,
            };
            return Some(AuditPredictedLeaderSpan {
                kind: leader_kind,
                end_1based,
            });
        }
        None
    }

    /// Evaluates the Stage-1 structural & taxonomic sanity gate on a predicted `PVTOPO01 v3`
    /// organelle transit peptide (`mTP`/`cTP`) in `cargo_chain` coordinates
    /// (`INV-W12-PVTOPO-TRANSIT-GATE-4`).
    #[must_use]
    pub(crate) fn evaluate_organelle_transit_verdict(
        &self,
        ctx: &OrganelleTransitGateCtx<'_>,
    ) -> OrganelleTransitVerdict {
        let Some(sig) = self.sorting_signal else {
            return OrganelleTransitVerdict::None;
        };
        if !matches!(sig.kind, TopoSortingKind::Mtp | TopoSortingKind::Ctp) {
            return OrganelleTransitVerdict::None;
        }
        let Some(span) = ConstructSpan1::from_raw_1based(1, sig.cleavage_end0.max(1)) else {
            return OrganelleTransitVerdict::None;
        };
        let end1 = span.end_1based();
        let span_len = usize::from(span.len_u16());

        // 1. Experimental 3D globular core overlap (`>= 10 aa` or `>= 25%` of transit span).
        if let Some(proj) = ctx.experimental_modeled_proj {
            let overlap_3d = (0..usize::from(end1))
                .filter(|&q0| proj.construct_to_atom_usize(q0).is_some())
                .count();
            if overlap_3d >= ORGANELLE_TRANSIT_CORE_OVERLAP_MIN_AA
                || overlap_3d.saturating_mul(4) >= span_len
            {
                return OrganelleTransitVerdict::SuppressedByCoreOverlap;
            }
        }

        // 3. Mapped Pfam globular domain overlap (`>= 10 aa` or `>= 25%` of transit span).
        for &pfam_sp in ctx.pfam_domain_spans {
            let ov_start = 1u16.max(pfam_sp.start_1based());
            let ov_end = end1.min(pfam_sp.end_1based());
            if ov_end >= ov_start {
                let ov_len = usize::from(ov_end - ov_start) + 1;
                if ov_len >= ORGANELLE_TRANSIT_CORE_OVERLAP_MIN_AA
                    || ov_len.saturating_mul(4) >= span_len
                {
                    return OrganelleTransitVerdict::SuppressedByCoreOverlap;
                }
            }
        }

        // 4. Plant chloroplast transit peptide (`cTP`) on explicitly non-plant native taxonomy
        //    without plastid/chloroplast hints (strictly decoupled from heterologous `ExpressionHost`).
        if sig.kind == TopoSortingKind::Ctp
            && matches!(
                ctx.taxonomic_kingdom,
                super::biology::TaxonomicKingdom::Metazoa
                    | super::biology::TaxonomicKingdom::Fungi
                    | super::biology::TaxonomicKingdom::Bacteria
                    | super::biology::TaxonomicKingdom::Archaea
            )
            && !has_plastid_or_chloroplast_hint(ctx.compartment_hints)
        {
            return OrganelleTransitVerdict::SuppressedByNonPlantTaxonomy;
        }

        OrganelleTransitVerdict::Accepted {
            kind: sig.kind,
            span,
        }
    }

    /// Returns `true` iff `PVTOPO01 v3` predicted an outer-membrane β-barrel (`BetaOmp`).
    #[inline]
    #[must_use]
    pub(crate) fn has_beta_omp(&self) -> bool {
        self.primary_class == TopoProteinClass::BetaOmp || !self.beta_omp_spans.is_empty()
    }

    /// Derives [`MembraneNTermTopology`] via strict zero-heuristic physical & Bayesian precedence
    /// (`INV-W11B-TOPO-SIDEDNESS-1`):
    /// 1. Active `Sec/SPI` signal peptide (`has_active_sp == true`) => `LumenalOrPeriplasmicOutside`.
    /// 2. Empty `tm_spans` => `Indeterminate`.
    /// 3. Verified Stage-3 3D structural disulfide sidedness (`disulfide_anchor`): consistent
    ///    even-side => `LumenalOrPeriplasmicOutside`, consistent odd-side => `CytosolicInside`,
    ///    conflicting both-sides / cross-TM pair => fail-safe `Indeterminate`.
    /// 4. Calibrated `PVTOPO01 v2` orientation confidence floor (`>= 0.85`, Chow 1970 reject
    ///    option) over strictly polarity-separated TM1 directed crossing positions (excluding
    ///    `RM-177` loop overhangs) or cargo-frame N-tail (`cargo_offset_in_eval..s0`, excluding
    ///    stripped N-tags); fails closed to `Indeterminate` on empty windows, absent posteriors,
    ///    or confidence `< 0.85`.
    #[must_use]
    pub(crate) fn n_term_membrane_topology(
        &self,
        tm_spans: &[ConstructSpan1],
        has_active_sp: bool,
        disulfide_anchor: DisulfideSidednessAnchor,
    ) -> MembraneNTermTopology {
        if has_active_sp {
            return MembraneNTermTopology::LumenalOrPeriplasmicOutside;
        }
        let Some(first_tm) = tm_spans.first() else {
            return MembraneNTermTopology::Indeterminate;
        };
        if let Some(anchored) = disulfide_anchor.resolve_topology() {
            return anchored;
        }
        if self.orientation_posteriors_q8.len() != self.state_path.len()
            || self.orientation_posteriors_q8.is_empty()
        {
            return MembraneNTermTopology::Indeterminate;
        }
        let s0 = usize::from(first_tm.start_1based().saturating_sub(1)).min(self.state_path.len());
        let e0 = usize::from(first_tm.end_1based()).min(self.state_path.len());
        // Primary: inspect strictly directed CRF crossing positions inside TM1 (`s0..e0`),
        // ignoring opposite-side loop overhang residues contributed by RM-177 slab boundaries.
        let mut in_to_out = 0usize;
        let mut out_to_in = 0usize;
        let mut sum_tm_in_to_out_q8 = 0u64;
        let mut sum_tm_out_to_in_q8 = 0u64;
        let mut directed_count = 0u64;
        for t in s0..e0 {
            let st = self.state_path[t];
            match st {
                CrfState::AlphaTmInToOut | CrfState::BetaOmpInToOut => {
                    in_to_out += 1;
                    directed_count += 1;
                    let q = self.orientation_posteriors_q8[t];
                    sum_tm_in_to_out_q8 += u64::from(q.tm_in_to_out);
                    sum_tm_out_to_in_q8 += u64::from(q.tm_out_to_in);
                }
                CrfState::AlphaTmOutToIn | CrfState::BetaOmpOutToIn => {
                    out_to_in += 1;
                    directed_count += 1;
                    let q = self.orientation_posteriors_q8[t];
                    sum_tm_in_to_out_q8 += u64::from(q.tm_in_to_out);
                    sum_tm_out_to_in_q8 += u64::from(q.tm_out_to_in);
                }
                _ => {}
            }
        }
        if in_to_out != out_to_in && directed_count > 0 {
            let (cand, sum_q8) = if in_to_out > out_to_in {
                (MembraneNTermTopology::CytosolicInside, sum_tm_in_to_out_q8)
            } else {
                (
                    MembraneNTermTopology::LumenalOrPeriplasmicOutside,
                    sum_tm_out_to_in_q8,
                )
            };
            return Self::accept_orientation_above_floor(cand, sum_q8, directed_count);
        }
        // Fallback: vote over cargo-frame CRF loop states preceding TM1 (`cargo_start..s0`),
        // excluding stripped N-tag prefix (`0..cargo_offset_in_eval`).
        let cargo_start = usize::from(self.cargo_offset_in_eval).min(s0);
        if cargo_start >= s0 {
            return MembraneNTermTopology::Indeterminate;
        }
        let mut inside = 0usize;
        let mut outside = 0usize;
        let mut sum_loop_in_q8 = 0u64;
        let mut sum_loop_out_q8 = 0u64;
        let mut loop_count = 0u64;
        for t in cargo_start..s0 {
            match self.state_path[t] {
                CrfState::Inside | CrfState::OmpPeriplasm => inside += 1,
                CrfState::Outside | CrfState::OmpOutside | CrfState::SecSpi => outside += 1,
                _ => {}
            }
            let q = self.orientation_posteriors_q8[t];
            sum_loop_in_q8 += u64::from(q.loop_in);
            sum_loop_out_q8 += u64::from(q.loop_out);
            loop_count += 1;
        }
        match inside.cmp(&outside) {
            std::cmp::Ordering::Greater => Self::accept_orientation_above_floor(
                MembraneNTermTopology::CytosolicInside,
                sum_loop_in_q8,
                loop_count,
            ),
            std::cmp::Ordering::Less => Self::accept_orientation_above_floor(
                MembraneNTermTopology::LumenalOrPeriplasmicOutside,
                sum_loop_out_q8,
                loop_count,
            ),
            std::cmp::Ordering::Equal => MembraneNTermTopology::Indeterminate,
        }
    }

    #[inline]
    #[must_use]
    fn accept_orientation_above_floor(
        candidate: MembraneNTermTopology,
        sum_q8: u64,
        count: u64,
    ) -> MembraneNTermTopology {
        if count == 0 {
            return MembraneNTermTopology::Indeterminate;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_q8 <= 255 * 65_535 < 2^24 and count <= 65_535 < 2^24, both exact in f32"
        )]
        let mean_p = (sum_q8 as f32) / ((count as f32) * 255.0);
        if mean_p.is_finite() && mean_p >= PVTOPO_ORIENTATION_MIN_CONFIDENCE {
            candidate
        } else {
            MembraneNTermTopology::Indeterminate
        }
    }

    /// Extracts independent, already temperature-calibrated (`T = 1.0`) `PVTOPO01 v3` CRF
    /// `(p_sec_spi, p_tm1)` marginals and cleavage site into [`NtermTopologyEvidence`] without
    /// collapsing non-disjoint `(SP, TM1)` events into a 3-class simplex (`INV-PVTOPO-NTERM-SSOT`).
    #[must_use]
    pub(crate) fn nterm_topology_evidence(&self, use_expressed: bool) -> NtermTopologyEvidence {
        let (p_sp_raw, p_tm1_raw, map_pos) =
            if use_expressed && let Some(ref exp) = self.expressed_leader_pred {
                (exp.p_sec_spi, exp.p_tm1, exp.cleavage_end0)
            } else {
                (self.p_sec_spi, self.p_tm1, self.cleavage_end0)
            };
        NtermTopologyEvidence::from_pvtopo04(
            p_sp_raw,
            p_tm1_raw,
            map_pos,
            DecisionCostProfile::HighFpCostWarningOrCrop,
        )
    }

    /// Converts temperature-calibrated `PVTOPO01 v3` CRF marginals into a `Pvtopo01V3Crf`-tagged
    /// [`NTermSpVsTm1Posterior`] carrying independent Bernoulli marginal logits without `1.0 - p_sp`
    /// clamping (`INV-PVTOPO-NTERM-SSOT`, `INV-AUDIT-BAYESIAN-CALIBRATION-1`).
    #[must_use]
    pub(crate) fn sp_vs_tm1_posterior(&self, use_expressed: bool) -> NTermSpVsTm1Posterior {
        let (p_sp_raw, p_tm1_raw, map_pos) =
            if use_expressed && let Some(ref exp) = self.expressed_leader_pred {
                (exp.p_sec_spi, exp.p_tm1, exp.cleavage_end0)
            } else {
                (self.p_sec_spi, self.p_tm1, self.cleavage_end0)
            };
        NTermSpVsTm1Posterior::from_pvtopo04(
            p_sp_raw,
            p_tm1_raw,
            map_pos,
            DecisionCostProfile::HighFpCostWarningOrCrop,
        )
    }
}

/// Maps chain [`super::biology::TaxonomicKingdom`] into the closed 1-byte [`LipoboxGuardMode`]
/// gating prokaryotic `LspA` lipobox blocking strictly for confirmed prokaryotes (`HA-13`).
#[inline]
#[must_use]
pub(in crate::chain_eval) const fn lipobox_guard_mode_for_kingdom(
    kingdom: super::biology::TaxonomicKingdom,
) -> LipoboxGuardMode {
    LipoboxGuardMode::from_is_prokaryotic(kingdom.is_prokaryotic())
}

/// Unified `PVTOPO01`-first signal-peptide posterior source across loop-0 BP, N-terminal evidence,
/// and SP-cleaved cysteine adjustment (`INV-W1C-PVTOPO-FIRST-SP-POSTERIOR-3`).
pub(in crate::chain_eval) enum ResolvedSpPosteriorSource {
    /// Authoritative `PVTOPO01` calibrated CRF marginals (zero legacy `SignalP-HMM` execution).
    PvTopo {
        posterior: NTermSpVsTm1Posterior,
        nterm_evidence: NtermTopologyEvidence,
        raw_has_sp: bool,
    },
    /// Legacy 1D `SignalP-HMM` fallback executed strictly when `spine.pvtopo` is `None`.
    SignalPHmm(SignalPeptidePosteriorBundle),
}

impl ResolvedSpPosteriorSource {
    /// Returns finite calibrated `p_sp` clamped to `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub(in crate::chain_eval) fn p_sp(&self) -> f32 {
        let raw = match self {
            Self::PvTopo { posterior, .. } => posterior.p_sp,
            Self::SignalPHmm(bundle) => bundle.posterior.p_sp,
        };
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0_f32
        }
    }

    /// Returns `true` iff the raw un-retracted predictor called a `Sec/SPI` signal peptide.
    #[inline]
    #[must_use]
    pub(in crate::chain_eval) const fn raw_has_sp(&self) -> bool {
        match self {
            Self::PvTopo { raw_has_sp, .. } => *raw_has_sp,
            Self::SignalPHmm(bundle) => bundle.resolved.has_signal_peptide,
        }
    }

    /// Converts this posterior source into [`NtermTopologyEvidence`].
    #[inline]
    #[must_use]
    pub(in crate::chain_eval) fn into_nterm_evidence(self) -> NtermTopologyEvidence {
        match self {
            Self::PvTopo { nterm_evidence, .. } => nterm_evidence,
            Self::SignalPHmm(bundle) => NtermTopologyEvidence::from_signalp_hmm(bundle.posterior),
        }
    }
}

/// Resolves the authoritative `PVTOPO01`-first signal-peptide posterior, falling back to
/// [`LipoboxGuardMode`]-gated `SignalP-HMM` strictly when `pvtopo` is `None`
/// (`INV-W1C-PVTOPO-FIRST-SP-POSTERIOR-3`, `INV-W1C-LIPOBOX-KINGDOM-4`).
#[must_use]
pub(in crate::chain_eval) fn resolve_pvtopo_or_hmm_sp_posterior(
    pvtopo: Option<&PvTopoSpineCache>,
    use_expressed: bool,
    fallback_slice: PolypeptideSlice<'_>,
    fallback_sp_override: SignalPeptideOverride,
    lipobox_guard: LipoboxGuardMode,
) -> ResolvedSpPosteriorSource {
    if let Some(cache) = pvtopo {
        let posterior = cache.sp_vs_tm1_posterior(use_expressed);
        let nterm_evidence = cache.nterm_topology_evidence(use_expressed);
        let raw_has_sp = if use_expressed {
            cache
                .expressed_leader_pred
                .as_ref()
                .map_or_else(|| cache.has_sec_spi(), |e| e.cleavage_end0.is_some())
        } else {
            cache.has_sec_spi()
        };
        return ResolvedSpPosteriorSource::PvTopo {
            posterior,
            nterm_evidence,
            raw_has_sp,
        };
    }
    ResolvedSpPosteriorSource::SignalPHmm(
        resolve_signal_peptide_posterior_residues_with_lipobox_guard(
            fallback_slice,
            fallback_sp_override,
            lipobox_guard,
        ),
    )
}

/// Rebases `PVTOPO01 v3` `alpha_tm_spans` into `eval_chain` coordinates while gating each span
/// on calibrated CRF peak α-TM marginal posterior `>= TM_HARD_CONFLICT_MIN_POSTERIOR` (`0.50`,
/// `INV-W13-TM-POSTERIOR-SSOT-1`) when `state_posteriors` are present.
fn rebase_gated_pvtopo_alpha_tm_spans(
    spans: &[PvTopoSpan],
    state_posteriors: &[[f32; PVTOPO_NUM_CRF_STATES]],
    cargo_offset_in_eval: u16,
    eval_len_u16: u16,
) -> (Vec<ConstructSpan1>, Vec<f32>) {
    let mut pairs: Vec<(ConstructSpan1, f32)> = Vec::with_capacity(spans.len());
    for &sp in spans {
        let peak_p = if state_posteriors.is_empty() {
            1.0_f32
        } else {
            extract_alpha_tm_span_peak_posterior(state_posteriors, sp)
        };
        if !peak_p.is_finite() || peak_p < TM_HARD_CONFLICT_MIN_POSTERIOR {
            continue;
        }
        let s1 = sp.start_1based.saturating_add(cargo_offset_in_eval);
        let e1 = sp
            .end_1based
            .saturating_add(cargo_offset_in_eval)
            .min(eval_len_u16);
        if s1 <= e1
            && let Some(cspan) = ConstructSpan1::from_raw_1based(s1, e1)
        {
            pairs.push((cspan, peak_p));
        }
    }
    pairs.sort_by_key(|(s, _)| (s.start_1based(), s.end_1based()));
    let out_spans = pairs.iter().map(|(s, _)| *s).collect();
    let out_posts = pairs.iter().map(|(_, p)| *p).collect();
    (out_spans, out_posts)
}

fn rebase_pvtopo_spans(
    spans: &[PvTopoSpan],
    cargo_offset_in_eval: u16,
    eval_len_u16: u16,
) -> Vec<ConstructSpan1> {
    let mut out = Vec::with_capacity(spans.len());
    for sp in spans {
        let s1 = sp.start_1based.saturating_add(cargo_offset_in_eval);
        let e1 = sp
            .end_1based
            .saturating_add(cargo_offset_in_eval)
            .min(eval_len_u16);
        if s1 <= e1
            && let Some(cspan) = ConstructSpan1::from_raw_1based(s1, e1)
        {
            out.push(cspan);
        }
    }
    out.sort_by_key(|s| (s.start_1based(), s.end_1based()));
    out
}

/// Extracts `(p_sec_spi, p_tm1_nterm, per_pos_sec_spi_marginals[..min(L, 70)])` from CRF
/// forward-backward `state_posteriors`.
fn extract_nterm_posteriors(
    state_posteriors: &[[f32; PVTOPO_NUM_CRF_STATES]],
) -> (f32, f32, Vec<f32>) {
    if state_posteriors.is_empty() {
        return (0.0, 0.0, Vec::new());
    }
    let prefix_len = state_posteriors.len().min(MAX_PVTOPO_SP_MARGINAL_PREFIX);
    let sp_idx = CrfState::SecSpi.index();
    let tm_in_idx = CrfState::AlphaTmInToOut.index();
    let tm_out_idx = CrfState::AlphaTmOutToIn.index();

    let p_sec_spi = state_posteriors[0][sp_idx].clamp(0.0, 1.0);
    let mut p_tm1 = 0.0f32;
    let mut marginals = Vec::with_capacity(prefix_len);
    for row in &state_posteriors[..prefix_len] {
        marginals.push(row[sp_idx].clamp(0.0, 1.0));
        let p_tm_pos = (row[tm_in_idx] + row[tm_out_idx]).clamp(0.0, 1.0);
        p_tm1 = p_tm1.max(p_tm_pos);
    }
    (p_sec_spi, p_tm1, marginals)
}

/// Maximum residue capacity retained in the thread-local [`PvTopoScratch`] pool (`1,024 aa`,
/// `<= ~2.5 MiB` per worker thread) so outlier ultra-long chains do not pin RAM permanently.
const PVTOPO_TLS_SCRATCH_MAX_RETAINED_LEN: usize = 1_024;

thread_local! {
    static TLS_PVTOPO_SCRATCH: RefCell<PvTopoScratch> = RefCell::new(PvTopoScratch::new());
}

/// Runs `f` with a reusable bounded thread-local [`PvTopoScratch`], falling back cleanly to a
/// stack-owned scratch if re-entrantly borrowed on the same thread.
pub(crate) fn with_tls_pvtopo_scratch<R>(f: impl FnOnce(&mut PvTopoScratch) -> R) -> R {
    TLS_PVTOPO_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let out = f(&mut guard);
            guard.shrink_if_oversized(PVTOPO_TLS_SCRATCH_MAX_RETAINED_LEN);
            out
        } else {
            let mut local = PvTopoScratch::new();
            f(&mut local)
        }
    })
}

#[inline]
fn has_any_canonical_aa(residues: &[Residue]) -> bool {
    residues.iter().any(|r| r.as_usize() < 20)
}

/// Cohesive inputs for running `PVTOPO01 v2` once per unique chain inside `build_fresh_chain_spine`.
pub(crate) struct SpinePvTopoBuildSpec<'a, S: VaultStorage> {
    pub(crate) topo_model: &'a MappedPvTopoModel,
    pub(crate) reader: &'a VaultReader<S>,
    pub(crate) structure_vault: Option<&'a StructureVaultReader<LocalP3dMmapStorage>>,
    pub(crate) tax_view: Option<&'a TaxPvtaxView>,
    pub(crate) expressed_residues: &'a [Residue],
    pub(crate) eval_residues: &'a [Residue],
    pub(crate) cargo_residues: &'a [Residue],
    pub(crate) cargo_offset_in_eval: u16,
    pub(crate) primary_cluster_id: Option<ClusterId>,
    pub(crate) exact_seq_id: Option<SeqId>,
    pub(crate) precomputed_hits: PvTopoPrecomputedHits<'a>,
    pub(crate) universe_mask: Option<&'a roaring::RoaringBitmap>,
    pub(crate) primary_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) afdb_disorder_3d: Option<&'a PrecomputedCluster3d>,
}

/// Runs `PVTOPO01 v2` **once** on `cargo_residues` (feeding 22-ch Ekeberg MSA + strict full-length
/// AFDB 6-ch 3D + coarse taxonomy when available) plus an optional 1D pass on `expressed_residues`
/// whenever `expressed_residues != eval_residues` (`INV-TOPO-SINGLE-PASS-SPINE-1`, `INV-SEAM-4`).
#[must_use]
pub(crate) fn build_spine_pvtopo_cache<S: VaultStorage>(
    spec: &SpinePvTopoBuildSpec<'_, S>,
) -> Option<PvTopoSpineCache> {
    let cargo = spec.cargo_residues;
    if cargo.len() < MIN_PVTOPO_SEQ_LEN
        || cargo.len() > usize::from(u16::MAX)
        || !has_any_canonical_aa(cargo)
    {
        return None;
    }
    let view = spec.topo_model.view().ok()?;

    // 1. 6-bucket biological lineage taxonomy from exact match or primary cluster centroid.
    let tax_id = resolve_chain_tax_id(spec.reader, spec.primary_cluster_id, spec.exact_seq_id);
    let lineage_tax6 = resolve_pvtopo_lineage_tax6(spec.tax_view, tax_id);

    // 2. 22-channel Ekeberg MSA profile (reusing Stage-0 primary hits — zero duplicate search).
    let msa_feats = extract_pvtopo_msa_features(
        spec.reader,
        cargo,
        spec.primary_cluster_id,
        spec.exact_seq_id,
        spec.precomputed_hits,
        spec.universe_mask,
    );
    let use_msa = msa_feats.has_any_msa_col();

    // 3. Strictly full-length commercial AFDB 6-ch 3D features (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
    let afdb_feats = resolve_spine_afdb_3d_features(
        spec.structure_vault,
        spec.primary_3d,
        spec.afdb_disorder_3d,
        spec.reader,
        spec.primary_cluster_id,
        spec.exact_seq_id,
        cargo,
    );

    let mut inp = PvTopoInput::from_residues(cargo).with_lineage_tax6(lineage_tax6);
    if use_msa {
        inp = inp.with_msa(PvTopoMsaInput {
            profile_f32: &msa_feats.profile_f32,
            has_msa_col: &msa_feats.has_msa_col,
            n_eff: msa_feats.n_eff,
        });
    }
    if let Some(ref s3d) = afdb_feats {
        inp = inp.with_struct_3d(PvTopo3dInput {
            features_f32: &s3d.features_f32,
            has_3d_col: &s3d.has_3d_col,
        });
    }

    let (cargo_pred, expressed_leader_pred) = with_tls_pvtopo_scratch(|scratch| {
        let cargo_pred = infer_pvtopo(&view, &inp, scratch).ok()?;
        let expressed_leader_pred = if spec.expressed_residues != spec.eval_residues
            && spec.expressed_residues != spec.cargo_residues
            && spec.expressed_residues.len() >= MIN_PVTOPO_SEQ_LEN
            && u16::try_from(spec.expressed_residues.len()).is_ok()
            && has_any_canonical_aa(spec.expressed_residues)
        {
            let exp_inp =
                PvTopoInput::from_residues(spec.expressed_residues).with_lineage_tax6(lineage_tax6);
            infer_pvtopo(&view, &exp_inp, scratch)
                .ok()
                .map(|p| ExpressedLeaderPvTopoSummary::from_prediction(&p, spec.expressed_residues))
        } else {
            None
        };
        Some((cargo_pred, expressed_leader_pred))
    })?;

    Some(PvTopoSpineCache::from_cargo_prediction_with_residues(
        &cargo_pred,
        Some(cargo),
        spec.cargo_offset_in_eval,
        spec.eval_residues.len(),
        expressed_leader_pred,
    ))
}

fn resolve_chain_tax_id<S: VaultStorage>(
    reader: &VaultReader<S>,
    primary_cluster_id: Option<ClusterId>,
    exact_seq_id: Option<SeqId>,
) -> Option<TaxId> {
    let meta = reader.metadata();
    if let Some(sid) = exact_seq_id
        && let Some(tid) = meta
            .species_tax_id_for_seq(sid)
            .or_else(|| meta.seq_tax_id(sid))
    {
        return Some(tid);
    }
    let cid = primary_cluster_id?;
    let cmeta = reader.cluster_meta(cid)?;
    let centroid_sid = SeqId::new(cmeta.first_seq_id)?;
    meta.species_tax_id_for_seq(centroid_sid)
        .or_else(|| meta.seq_tax_id(centroid_sid))
}

fn resolve_spine_afdb_3d_features<S: VaultStorage>(
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    primary_3d: Option<&PrecomputedCluster3d>,
    afdb_disorder_3d: Option<&PrecomputedCluster3d>,
    reader: &VaultReader<S>,
    primary_cluster_id: Option<ClusterId>,
    exact_seq_id: Option<SeqId>,
    cargo: &[Residue],
) -> Option<PvTopoAfdb3dFeatures> {
    let p3d = p3d_reader?;
    // Prefer already-resolved AFDB chain handles (`afdb_disorder_3d` or `primary_3d`) before querying `.p3d`.
    for candidate in [afdb_disorder_3d, primary_3d].into_iter().flatten() {
        let is_afdb = candidate
            .resolved_3d
            .structure_source
            .is_some_and(is_pvtopo_eligible_afdb_source);
        if is_afdb
            && candidate.atoms0.len() == cargo.len()
            && let Some(cid) = candidate.p3d_chain_id()
            && let Ok(chain) = p3d.load_chain(cid)
            && let Some(feats) =
                extract_pvtopo_afdb_3d_features_from_chain(&chain, &candidate.atoms0, cargo)
        {
            return Some(feats);
        }
    }
    let seq_hash = SeqHash64::compute(cargo);
    let mut candidate_accs: Vec<String> = Vec::new();
    let mut push_acc = |acc: &str| {
        let trimmed = acc.trim();
        if !trimmed.is_empty() && !candidate_accs.iter().any(|a| a == trimmed) {
            candidate_accs.push(trimmed.to_owned());
        }
    };
    let meta = reader.metadata();
    if let Some(sid) = exact_seq_id
        && let Ok(acc) = meta.get_accession(sid)
    {
        push_acc(&acc);
    }
    // Bridge experimental PDB templates (`WwPdb`) to their full-length `AFDB` precursor via
    // `PV3DREF1` `chain_ref_segments` (`O(1)` slice lookup) so exact WT and 1-point mutants
    // resolve identical `>= 99%`-ID AFDB 3D features even when `exact_seq_id` is absent or
    // non-centroid in a 50%-ID cluster (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
    if let Some(p3d_hit) = primary_3d
        && let Some(cid) = p3d_hit.p3d_chain_id()
    {
        let view = p3d.index_view();
        if view.has_ref_seq_sub_arena() {
            for seg in view.chain_ref_segments(cid) {
                push_acc(seg.ref_accession_str());
            }
        }
    }
    if let Some(cid) = primary_cluster_id
        && let Some(cmeta) = reader.cluster_meta(cid)
        && let Some(centroid_sid) = SeqId::new(cmeta.first_seq_id)
        && let Ok(acc) = meta.get_accession(centroid_sid)
    {
        push_acc(&acc);
    }
    if candidate_accs.is_empty() {
        return extract_pvtopo_afdb_3d_features(p3d, None, cargo, seq_hash);
    }
    for acc in &candidate_accs {
        if let Some(feats) = extract_pvtopo_afdb_3d_features(p3d, Some(acc), cargo, seq_hash) {
            return Some(feats);
        }
    }
    // High-identity (`>= 98%` ID, `>= 99%` cov) `.p3d.p1d` fallback for 1-point mutants whose
    // `SeqHash64` missed exact AFDB join and whose cluster centroid is a non-human ortholog
    // (or whose primary 3D template is an experimental PDB chain). Strict `>= 99%` full-length
    // AFDB validation still runs inside `extract_pvtopo_afdb_3d_features_from_chain`
    // (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
    let cargo_len_u16 = u16::try_from(cargo.len()).ok()?;
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let p1d_hits = search_p1d_homolog_cids(
        p3d,
        cargo,
        P1dFallbackSpec {
            min_pct_id: 98,
            min_cov_query: 99,
        },
    );
    let mut probed = 0usize;
    for hit_cid in p1d_hits.into_iter().take(8) {
        let mut found: Option<PvTopoAfdb3dFeatures> = None;
        for_each_p1d_hit_with_seq_hash_siblings(p3d, hit_cid, |cid| {
            if found.is_some() || probed >= 4 {
                return;
            }
            let c_idx = cid.get() as usize;
            let Some(entry) = view.chain_entry(cid) else {
                return;
            };
            let src = soa
                .source(c_idx)
                .unwrap_or(pvault_core::types::StructureSource::AfdbSwissProt);
            if !is_pvtopo_eligible_afdb_source(src) || entry.span_len != cargo_len_u16 {
                return;
            }
            probed += 1;
            if let Ok(chain) = p3d.load_chain(cid)
                && chain.span.start().as_usize() == 0
                && let Ok(atoms) = chain.ensemble.state0.reconstruct_full(&chain.residues)
                && let Some(feats) =
                    extract_pvtopo_afdb_3d_features_from_chain(&chain, &atoms, cargo)
            {
                found = Some(feats);
            }
        });
        if found.is_some() {
            return found;
        }
    }
    None
}

/// Borrowed optional modalities (`22-ch Ekeberg MSA`, full-length commercial `AFDB 6-ch 3D`,
/// and 6-bucket biological lineage taxonomy) for `PVTOPO04` WT `Sec/SPI` cleavage detection
/// (`INV-OPT-SP-MSA-PARITY-2`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct PvTopoWtSpModalities<'a> {
    pub(crate) msa: Option<&'a pvault_query::service::PvTopoMsaFeatures>,
    pub(crate) afdb_3d: Option<&'a PvTopoAfdb3dFeatures>,
    pub(crate) lineage_tax6: LineageTax6,
}

impl Default for PvTopoWtSpModalities<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            msa: None,
            afdb_3d: None,
            lineage_tax6: LineageTax6::Unknown,
        }
    }
}

/// Cohesive vault-backed context for resolving WT `Sec/SPI` cleavage via `PVTOPO01 v3` with
/// identical MSA, full-length AFDB 3D, and coarse-taxonomy modalities as `build_spine_pvtopo_cache`
/// (`INV-OPT-SP-MSA-PARITY-2`).
pub(crate) struct VaultPvTopoSpContext<'a, S: VaultStorage> {
    pub(crate) reader: &'a VaultReader<S>,
    pub(crate) structure_vault: Option<&'a StructureVaultReader<LocalP3dMmapStorage>>,
    pub(crate) tax_view: Option<&'a TaxPvtaxView>,
    pub(crate) primary_cluster_id: Option<ClusterId>,
    pub(crate) exact_seq_id: Option<SeqId>,
    pub(crate) universe_mask: Option<&'a roaring::RoaringBitmap>,
    pub(crate) primary_3d: Option<&'a PrecomputedCluster3d>,
}

/// Queries `PVTOPO01 v3` on `wt_residues` with explicit optional MSA, full-length AFDB 3D, and
/// coarse-taxonomy modalities, applying the canonical Stage-1 `>= 0.50` posterior gate and
/// `±3 aa` von Heijne `(-3, -1)` cleavage snapping (`INV-OPT-SP-MSA-PARITY-2`, `INV-B1`).
#[must_use]
pub(crate) fn detect_wt_sp_end_with_pvtopo_modalities(
    topo_model: &MappedPvTopoModel,
    wt_residues: &[Residue],
    modalities: &PvTopoWtSpModalities<'_>,
) -> Option<u16> {
    if wt_residues.len() < MIN_PVTOPO_SEQ_LEN
        || wt_residues.len() > usize::from(u16::MAX)
        || !has_any_canonical_aa(wt_residues)
    {
        return None;
    }
    let view = topo_model.view().ok()?;
    let mut inp =
        PvTopoInput::from_residues(wt_residues).with_lineage_tax6(modalities.lineage_tax6);
    if let Some(msa) = modalities.msa
        && msa.has_any_msa_col()
    {
        inp = inp.with_msa(PvTopoMsaInput {
            profile_f32: &msa.profile_f32,
            has_msa_col: &msa.has_msa_col,
            n_eff: msa.n_eff,
        });
    }
    if let Some(s3d) = modalities.afdb_3d {
        inp = inp.with_struct_3d(PvTopo3dInput {
            features_f32: &s3d.features_f32,
            has_3d_col: &s3d.has_3d_col,
        });
    }
    let pred = with_tls_pvtopo_scratch(|scratch| infer_pvtopo(&view, &inp, scratch).ok())?;
    validated_sec_spi_cleavage_end_with_residues(&pred, Some(wt_residues))
}

/// Queries `PVTOPO01 v3` on `wt_residues` using the vault's 22-channel Ekeberg MSA profile,
/// coarse taxonomy, and full-length commercial AFDB 6-channel 3D features (matching
/// [`build_spine_pvtopo_cache`] 1:1 while honoring tenant `universe_mask` isolation;
/// `INV-OPT-SP-MSA-PARITY-2`).
#[must_use]
pub(crate) fn detect_wt_sp_end_with_pvtopo_in_vault<S: VaultStorage>(
    topo_model: &MappedPvTopoModel,
    wt_residues: &[Residue],
    vault_ctx: &VaultPvTopoSpContext<'_, S>,
) -> Option<u16> {
    if wt_residues.len() < MIN_PVTOPO_SEQ_LEN
        || wt_residues.len() > usize::from(u16::MAX)
        || !has_any_canonical_aa(wt_residues)
    {
        return None;
    }
    let tax_id = resolve_chain_tax_id(
        vault_ctx.reader,
        vault_ctx.primary_cluster_id,
        vault_ctx.exact_seq_id,
    );
    let lineage_tax6 = resolve_pvtopo_lineage_tax6(vault_ctx.tax_view, tax_id);
    let msa_feats = extract_pvtopo_msa_features(
        vault_ctx.reader,
        wt_residues,
        vault_ctx.primary_cluster_id,
        vault_ctx.exact_seq_id,
        PvTopoPrecomputedHits::Unsearched,
        vault_ctx.universe_mask,
    );
    let afdb_feats = resolve_spine_afdb_3d_features(
        vault_ctx.structure_vault,
        vault_ctx.primary_3d,
        None,
        vault_ctx.reader,
        vault_ctx.primary_cluster_id,
        vault_ctx.exact_seq_id,
        wt_residues,
    );
    let modalities = PvTopoWtSpModalities {
        msa: msa_feats.has_any_msa_col().then_some(&msa_feats),
        afdb_3d: afdb_feats.as_ref(),
        lineage_tax6,
    };
    detect_wt_sp_end_with_pvtopo_modalities(topo_model, wt_residues, &modalities)
}

/// Multimodal `PVTOPO01 v3` summary computed directly in `parent.residues` coordinates for
/// Stage-2 explicit-parent Layer-2 leader excision and overhang masking
/// (`INV-AUDIT-INTENT-LEADER-OVERHANG-1`, `INV-TOPO-MSA-PARITY-1`, `INV-W12-PVTOPO-TRANSIT-GATE-4`).
pub(crate) struct ParentPvTopoLayer2Summary {
    pub(crate) predicted_leader: Option<super::pvvep::AuditPredictedLeaderSpan>,
    pub(crate) alpha_tm_spans: Vec<ConstructSpan1>,
    pub(crate) has_beta_omp: bool,
}

/// Runs multimodal `PVTOPO01 v3` directly on `parent_residues` using the vault's 22-ch Ekeberg
/// MSA profile, coarse taxonomy, and full-length AFDB 3D features, and applies the canonical
/// [`OrganelleTransitVerdict`] core-overlap + non-plant taxonomy gate so Stage-2 explicit-parent
/// leader/TM authority stays in 1:1 parity with Stage-4 batch leader authority.
#[must_use]
pub(crate) fn infer_parent_pvtopo_layer2_in_vault<S: VaultStorage>(
    topo_model: &MappedPvTopoModel,
    parent_residues: &[Residue],
    vault_ctx: &VaultPvTopoSpContext<'_, S>,
    gate_ctx: &OrganelleTransitGateCtx<'_>,
) -> Option<ParentPvTopoLayer2Summary> {
    if parent_residues.len() < MIN_PVTOPO_SEQ_LEN
        || parent_residues.len() > usize::from(u16::MAX)
        || !has_any_canonical_aa(parent_residues)
    {
        return None;
    }
    let view = topo_model.view().ok()?;
    let tax_id = resolve_chain_tax_id(
        vault_ctx.reader,
        vault_ctx.primary_cluster_id,
        vault_ctx.exact_seq_id,
    );
    let lineage_tax6 = resolve_pvtopo_lineage_tax6(vault_ctx.tax_view, tax_id);
    let msa_feats = extract_pvtopo_msa_features(
        vault_ctx.reader,
        parent_residues,
        vault_ctx.primary_cluster_id,
        vault_ctx.exact_seq_id,
        PvTopoPrecomputedHits::Unsearched,
        vault_ctx.universe_mask,
    );
    let afdb_feats = resolve_spine_afdb_3d_features(
        vault_ctx.structure_vault,
        vault_ctx.primary_3d,
        None,
        vault_ctx.reader,
        vault_ctx.primary_cluster_id,
        vault_ctx.exact_seq_id,
        parent_residues,
    );
    let mut inp = PvTopoInput::from_residues(parent_residues).with_lineage_tax6(lineage_tax6);
    if msa_feats.has_any_msa_col() {
        inp = inp.with_msa(PvTopoMsaInput {
            profile_f32: &msa_feats.profile_f32,
            has_msa_col: &msa_feats.has_msa_col,
            n_eff: msa_feats.n_eff,
        });
    }
    if let Some(s3d) = afdb_feats.as_ref() {
        inp = inp.with_struct_3d(PvTopo3dInput {
            features_f32: &s3d.features_f32,
            has_3d_col: &s3d.has_3d_col,
        });
    }
    let pred = with_tls_pvtopo_scratch(|scratch| infer_pvtopo(&view, &inp, scratch).ok())?;
    let cache = PvTopoSpineCache::from_cargo_prediction_with_residues(
        &pred,
        Some(parent_residues),
        0,
        parent_residues.len(),
        None,
    );
    let sp_pos = cache.cleavage_end0.and_then(ConstructPos1::new);
    let organelle_verdict = cache.evaluate_organelle_transit_verdict(gate_ctx);
    let predicted_leader =
        cache.extract_validated_predicted_leader(sp_pos, organelle_verdict, parent_residues.len());
    let alpha_tm_spans = cache
        .alpha_tm_spans
        .iter()
        .zip(cache.alpha_tm_span_posteriors.iter())
        .filter_map(|(&sp, &p)| {
            (p.is_finite() && p >= TM_HARD_CONFLICT_MIN_POSTERIOR).then_some(sp)
        })
        .collect();
    Some(ParentPvTopoLayer2Summary {
        predicted_leader,
        alpha_tm_spans,
        has_beta_omp: cache.has_beta_omp(),
    })
}

/// Extracts strictly full-length commercial AFDB 6-channel 3D features for a standalone
/// `PrecomputedCluster3d` handle without an attached sequence vault (`INV-OPT-SP-MSA-PARITY-2`).
#[must_use]
pub(crate) fn extract_standalone_afdb_3d_features(
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    primary_3d: Option<&PrecomputedCluster3d>,
    wt_residues: &[Residue],
) -> Option<PvTopoAfdb3dFeatures> {
    let (p3d, candidate) = (p3d_reader?, primary_3d?);
    let is_afdb = candidate
        .resolved_3d
        .structure_source
        .is_some_and(is_pvtopo_eligible_afdb_source);
    if !is_afdb || candidate.atoms0.len() != wt_residues.len() {
        return None;
    }
    let cid = candidate.p3d_chain_id()?;
    let chain = p3d.load_chain(cid).ok()?;
    extract_pvtopo_afdb_3d_features_from_chain(&chain, &candidate.atoms0, wt_residues)
}

/// Queries `PVTOPO01 v3` (1D single-sequence) on `wt_residues` for
/// `try_detect_wt_spase_i_block_on_ref` (`INV-W7-8`), falling back to `None` if `wt_residues` is
/// outside `[19..=u16::MAX]` or no `Sec/SPI` is predicted.
#[must_use]
pub(crate) fn detect_wt_sp_end_with_pvtopo(
    topo_model: &MappedPvTopoModel,
    wt_residues: &[Residue],
) -> Option<u16> {
    detect_wt_sp_end_with_pvtopo_modalities(
        topo_model,
        wt_residues,
        &PvTopoWtSpModalities::default(),
    )
}

/// Output of the interval-scoped `PVTOPO01 v3 + RM-177` 3D membrane-slab hybrid.
#[derive(Clone)]
pub(crate) struct PvTopoHybridOutcome<'s> {
    pub(crate) alpha_tm_spans: Vec<TopologySpanDto>,
    /// Per-retained-span `PVTOPO01 v3` CRF α-TM marginal posterior (`0..alpha_tm_spans.len()`):
    /// `Some(p_crf)` for neural `PVTOPO01 v3` spans and `RM-177` spans overlapped (`>= 5 aa`) by
    /// one or more `PVTOPO01 v3` spans (taking the maximum overlapping `p_crf`), or `None` for
    /// pure `RM-177` 3D-rescued spans lacking neural overlap (`INV-W1-PVTOPO-TM-AUTHORITY-3`).
    pub(crate) alpha_tm_posteriors: Vec<Option<f32>>,
    pub(crate) rescued_3d_tm_spans: Vec<ConstructSpan1>,
    pub(crate) tm_3d_cache: Option<Tm3dChainEvalCache<'s>>,
    pub(crate) has_omp_beta_barrel: bool,
}

#[inline]
fn spans_overlap_min(a: ConstructSpan1, b: ConstructSpan1, min_aa: u16) -> bool {
    let ov_s = a.start_1based().max(b.start_1based());
    let ov_e = a.end_1based().min(b.end_1based());
    ov_e >= ov_s && (ov_e - ov_s + 1) >= min_aa
}

#[inline]
fn span_modeled_fraction_pct(span: ConstructSpan1, modeled_mask: &[bool]) -> usize {
    let s0 = usize::from(span.start_1based().saturating_sub(1)).min(modeled_mask.len());
    let e0 = usize::from(span.end_1based()).min(modeled_mask.len());
    let len = e0.saturating_sub(s0);
    if len == 0 {
        return 0;
    }
    let modeled = modeled_mask[s0..e0].iter().filter(|&&m| m).count();
    modeled.saturating_mul(100) / len
}

fn build_track_modeled_3d_mask(track: Option<Tm3dTemplateTrack<'_>>, seq_len: usize) -> Vec<bool> {
    let mut mask = vec![false; seq_len];
    let Some(t) = track else {
        return mask;
    };
    for (q0, slot) in mask.iter_mut().enumerate() {
        if let Some(a_idx) = t.proj.construct_to_atom_usize(q0)
            && let Some(atom) = t.p3d_ctx.atoms0.get(a_idx)
            && pvault_3d::math::is_finite_xyz(atom.ca)
        {
            *slot = true;
        }
    }
    mask
}

/// Returns `true` iff per-span 3D physical geometry (`NonSpanningLoop` hairpin `< 16 Å` or
/// `BuriedInHydrophilicGlobularShell` inside a soluble globular/solenoid fold) or an `RM-177`
/// β-barrel slab contradicts a neural `PVTOPO01 v2` α-TM span prediction.
///
/// Crucially, global `MembraneSlabClass::Soluble` on a large receptor with small TM fraction
/// (e.g. full-length 1-TM `EGFR` `P00533`, 1210 aa) does NOT veto an exposed 1-TM helix whose
/// per-span 3D environment is `ExposedLipidBeltOrTmBundle` or `Unmodeled`.
#[inline]
pub(crate) const fn is_pvtopo_alpha_span_refuted_by_3d_env(
    env: TmSpan3dEnvironment,
    contradicted_by_beta_barrel: bool,
) -> bool {
    contradicted_by_beta_barrel
        || matches!(
            env,
            TmSpan3dEnvironment::NonSpanningLoop
                | TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
        )
}

/// Closed 1-byte provenance tag distinguishing `RM-177` 3D membrane-slab spans from neural
/// `PVTOPO01` α-TM span predictions inside the unified hybrid merge kernel (`HA-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum TmSpanOrigin {
    Rm177Slab3d = 1,
    PvTopoNeural = 2,
}

const _: () = assert!(core::mem::size_of::<TmSpanOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TmSpanOrigin>>() == 1);

#[derive(Copy, Clone, Debug)]
struct TaggedTmCandidate {
    dto: TopologySpanDto,
    origin: TmSpanOrigin,
    crf_posterior: Option<f32>,
}

#[inline]
fn build_candidate_tm_topology_dto(
    residues: &[Residue],
    span: ConstructSpan1,
    chain_bounds: Option<ConstructSpan1>,
) -> TopologySpanDto {
    let dg = chain_bounds
        .and_then(|bounds| best_hessa_window_dg_kcal_overlapping(residues, span, bounds, 1))
        .map(|(_, dg)| dg)
        .filter(|dg| dg.is_finite())
        .unwrap_or(0.0);
    TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span,
        peak_score: ((-dg) * 100.0).round() / 100.0,
        provenance: None,
        heptad_stutters: None,
    }
}

/// Shared single-source-of-truth hybrid α-TM candidate merger and 3D-refutation filter used by
/// both [`evaluate_pvtopo_rm177_hybrid`] and [`evaluate_pvtopo_rm177_hybrid_standalone`] (`HA-6`):
/// - All `Rm177Slab3d` spans are accepted unconditionally.
/// - Non-overlapping `PvTopoNeural` spans not contradicted by an `RM-177` β-barrel slab are
///   trusted directly unless physically refuted per-span by 3D geometry
///   (`NonSpanningLoop` / `BuriedInHydrophilicGlobularShell`), retiring legacy 1D Hessa re-gating.
fn merge_and_filter_hybrid_tm_candidates<'s, F>(
    residues: &[Residue],
    rm177_alpha_spans: &[ConstructSpan1],
    pvtopo_alpha_spans: &[ConstructSpan1],
    pvtopo_alpha_posteriors: &[f32],
    is_contradicted_by_beta_barrel: impl Fn(ConstructSpan1) -> bool,
    eval_3d_envs: F,
) -> (
    Vec<TopologySpanDto>,
    Vec<Option<f32>>,
    Option<Tm3dChainEvalCache<'s>>,
)
where
    F: FnOnce(Vec<TopologySpanDto>) -> (Vec<TmSpan3dEnvironment>, Option<Tm3dChainEvalCache<'s>>),
{
    let chain_bounds =
        ConstructSpan1::from_raw_1based(1, u16::try_from(residues.len()).unwrap_or(u16::MAX));
    let mut tagged: Vec<TaggedTmCandidate> = Vec::with_capacity(
        rm177_alpha_spans
            .len()
            .saturating_add(pvtopo_alpha_spans.len()),
    );
    for &r_span in rm177_alpha_spans {
        let mut max_overlapping_p_crf: Option<f32> = None;
        for (idx, &p_span) in pvtopo_alpha_spans.iter().enumerate() {
            if spans_overlap_min(r_span, p_span, RM177_SPAN_OVERLAP_MIN_AA)
                && let Some(&p) = pvtopo_alpha_posteriors.get(idx)
                && p.is_finite()
            {
                max_overlapping_p_crf = Some(max_overlapping_p_crf.map_or(p, |cur| cur.max(p)));
            }
        }
        tagged.push(TaggedTmCandidate {
            dto: build_candidate_tm_topology_dto(residues, r_span, chain_bounds),
            origin: TmSpanOrigin::Rm177Slab3d,
            crf_posterior: max_overlapping_p_crf,
        });
    }
    let mut has_pvtopo_extra = false;
    for (idx, &p_span) in pvtopo_alpha_spans.iter().enumerate() {
        if rm177_alpha_spans
            .iter()
            .any(|&rs| spans_overlap_min(rs, p_span, RM177_SPAN_OVERLAP_MIN_AA))
            || is_contradicted_by_beta_barrel(p_span)
        {
            continue;
        }
        let crf_posterior = pvtopo_alpha_posteriors
            .get(idx)
            .copied()
            .filter(|p| p.is_finite());
        tagged.push(TaggedTmCandidate {
            dto: build_candidate_tm_topology_dto(residues, p_span, chain_bounds),
            origin: TmSpanOrigin::PvTopoNeural,
            crf_posterior,
        });
        has_pvtopo_extra = true;
    }
    tagged.sort_by_key(|c| (c.dto.span.start_1based(), c.dto.span.end_1based()));

    let sorted_dtos: Vec<TopologySpanDto> = tagged.iter().map(|c| c.dto).collect();
    if !has_pvtopo_extra {
        let posteriors: Vec<Option<f32>> = tagged.iter().map(|c| c.crf_posterior).collect();
        return (sorted_dtos, posteriors, None);
    }

    let (envs, tm_cache) = eval_3d_envs(sorted_dtos);
    let mut kept: Vec<TopologySpanDto> = Vec::with_capacity(tagged.len());
    let mut kept_posteriors: Vec<Option<f32>> = Vec::with_capacity(tagged.len());
    for (cand, env) in tagged.iter().zip(envs.iter().copied()) {
        match cand.origin {
            TmSpanOrigin::Rm177Slab3d => {
                kept.push(cand.dto);
                kept_posteriors.push(cand.crf_posterior);
            }
            TmSpanOrigin::PvTopoNeural => {
                if !is_pvtopo_alpha_span_refuted_by_3d_env(env, false) {
                    kept.push(cand.dto);
                    kept_posteriors.push(cand.crf_posterior);
                }
            }
        }
    }
    let reusable_cache = (kept.len() == tagged.len()).then_some(tm_cache).flatten();
    (kept, kept_posteriors, reusable_cache)
}

/// Canonical `AlphaTm` / `BetaOmp` mutual exclusivity shared verbatim between production and
/// standalone `PVTOPO01 + RM-177` hybrid evaluators (`HA-6`).
#[inline]
const fn resolve_hybrid_beta_omp(
    alpha_span_count: usize,
    rm177_alpha_count: usize,
    has_omp_beta_barrel_3d: bool,
    pvtopo_has_beta_omp: bool,
) -> bool {
    alpha_span_count == 0
        && (has_omp_beta_barrel_3d || (pvtopo_has_beta_omp && rm177_alpha_count == 0))
}

/// Evaluates the interval-scoped `PVTOPO01 v3 + RM-177` 3D membrane-slab hybrid (`INV-TOPO-SINGLE-PASS-SPINE-1`,
/// `HA-6`):
/// - Inside modeled 3D regions, `RM-177` `AlphaTm` spans govern and replace overlapping `PVTOPO01` spans.
/// - Non-overlapping `PVTOPO01` α-TM spans (including exposed 1-TM receptors such as `EGFR` and
///   unmodeled C-terminal TM anchors on partial crystals) are trusted directly unless physically
///   refuted per-span by `TmSpan3dEnvironment::{NonSpanningLoop, BuriedInHydrophilicGlobularShell}`
///   or an overlapping `RM-177` β-barrel slab (zero legacy 1D Hessa re-gating).
/// - β-barrel OMP detection enforces strict `AlphaTm`/`BetaOmp` mutual exclusivity via
///   [`resolve_hybrid_beta_omp`].
#[must_use]
pub(crate) fn evaluate_pvtopo_rm177_hybrid<'s>(
    residues: &[Residue],
    pvtopo: &PvTopoSpineCache,
    spine: &'s PrecomputedChainSpine,
) -> PvTopoHybridOutcome<'s> {
    let seq_len = residues.len();
    let slabs = &spine.core.membrane_slabs_3d;
    let (primary_track, _afdb_track) = spine.tm_3d_tracks();
    let primary_modeled = build_track_modeled_3d_mask(primary_track, seq_len);

    // 1. Collect active RM-177 AlphaTm slab spans (prefer primary, add non-overlapping AFDB spans
    //    outside primary's modeled 3D region).
    let mut rm177_alpha_spans: Vec<ConstructSpan1> = Vec::new();
    if let Some(ref p) = slabs.primary
        && p.class == MembraneSlabClass::AlphaTm
    {
        for sp in &p.spans {
            rm177_alpha_spans.push(sp.span);
        }
    }
    if let Some(ref a) = slabs.afdb
        && a.class == MembraneSlabClass::AlphaTm
    {
        for sp in &a.spans {
            let covered_by_primary = rm177_alpha_spans
                .iter()
                .any(|&ps| spans_overlap_min(ps, sp.span, RM177_SPAN_OVERLAP_MIN_AA))
                || (slabs
                    .primary
                    .as_ref()
                    .is_some_and(|p| p.class == MembraneSlabClass::Soluble)
                    && span_modeled_fraction_pct(sp.span, &primary_modeled)
                        >= RM177_SOLUBLE_REFUTATION_MIN_MODELED_PCT);
            if !covered_by_primary {
                rm177_alpha_spans.push(sp.span);
            }
        }
    }

    // 2. Unified span merge & per-span 3D physical refutation check (zero legacy Hessa re-gating).
    let (alpha_tm_spans, alpha_tm_posteriors, tm_3d_cache) = merge_and_filter_hybrid_tm_candidates(
        residues,
        &rm177_alpha_spans,
        &pvtopo.alpha_tm_spans,
        &pvtopo.alpha_tm_span_posteriors,
        |p_span| slabs.span_contradicted_by_beta_barrel(p_span),
        |sorted_dtos| {
            let n = sorted_dtos.len();
            let tm_cache = Tm3dChainEvalCache::build_owned(residues, sorted_dtos, spine);
            let envs = (0..n).map(|i| tm_cache.resolved_env(i)).collect();
            (envs, Some(tm_cache))
        },
    );

    // 3. Unified AlphaTm/BetaOmp mutual exclusivity (parity with standalone evaluator).
    let has_omp_beta_barrel = resolve_hybrid_beta_omp(
        alpha_tm_spans.len(),
        rm177_alpha_spans.len(),
        slabs.has_omp_beta_barrel_3d,
        pvtopo.has_beta_omp(),
    );

    PvTopoHybridOutcome {
        alpha_tm_spans,
        alpha_tm_posteriors,
        rescued_3d_tm_spans: rm177_alpha_spans,
        tm_3d_cache,
        has_omp_beta_barrel,
    }
}

/// Compact query-projected `RM-177` 3D membrane-slab summary and per-residue 3D backbone track
/// for standalone `PVTOPO01 + RM-177` hybrid evaluation without constructing a full chain spine
/// (`HA-6`).
#[derive(Clone, Debug, Default)]
pub struct StandaloneMembraneSlab3d {
    pub class: MembraneSlabClass,
    pub proj_spans: Vec<ConstructSpan1>,
    /// Projected per-query-residue Cα coordinates (`None` when unmodeled or non-finite).
    pub modeled_ca: Vec<Option<[f32; 3]>>,
    /// Projected per-query-residue unit Cα->Cβ (or pseudo-sidechain) direction vectors.
    pub modeled_sc_dir: Vec<Option<[f32; 3]>>,
    /// Per-query-residue `PerResidue3dQuality::is_globular_structured_at` flag matching `tm_3d_bayes`.
    pub is_globular_structured: Vec<bool>,
    /// `true` at query residue `q0` iff a polymer chain gap intervenes immediately after `q0`.
    pub crosses_gap_after: Vec<bool>,
}

impl StandaloneMembraneSlab3d {
    /// Minimal unmodeled slab summary carrying only `class` and projected spans.
    #[must_use]
    pub const fn minimal(class: MembraneSlabClass, proj_spans: Vec<ConstructSpan1>) -> Self {
        Self {
            class,
            proj_spans,
            modeled_ca: Vec::new(),
            modeled_sc_dir: Vec::new(),
            is_globular_structured: Vec::new(),
            crosses_gap_after: Vec::new(),
        }
    }
}

/// Output of [`evaluate_pvtopo_rm177_hybrid_standalone`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandalonePvTopoHybridOutcome {
    pub pred_alpha: bool,
    pub pred_beta: bool,
    pub alpha_spans: Vec<ConstructSpan1>,
    pub beta_spans: Vec<ConstructSpan1>,
}

/// Canonical standalone Single-Source-of-Truth `PVTOPO01 v3 + RM-177` 3D membrane-slab hybrid
/// evaluator sharing [`merge_and_filter_hybrid_tm_candidates`] and [`resolve_hybrid_beta_omp`]
/// verbatim with [`evaluate_pvtopo_rm177_hybrid`] (`HA-6`).
#[must_use]
pub fn evaluate_pvtopo_rm177_hybrid_standalone(
    residues: &[Residue],
    pred: &PvTopoPrediction,
    slab: &StandaloneMembraneSlab3d,
) -> StandalonePvTopoHybridOutcome {
    let seq_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);

    let rm177_alpha_spans: Vec<ConstructSpan1> = if slab.class == MembraneSlabClass::AlphaTm {
        slab.proj_spans.clone()
    } else {
        Vec::new()
    };
    let (pvtopo_alpha_spans, pvtopo_alpha_posteriors) = rebase_gated_pvtopo_alpha_tm_spans(
        &pred.alpha_tm_spans,
        &pred.state_posteriors,
        0,
        seq_len_u16,
    );

    let (alpha_dtos, _, _) = merge_and_filter_hybrid_tm_candidates(
        residues,
        &rm177_alpha_spans,
        &pvtopo_alpha_spans,
        &pvtopo_alpha_posteriors,
        |p_span| {
            slab.class == MembraneSlabClass::BetaOmp
                && span_contradicted_by_beta_barrel_spans(p_span, &slab.proj_spans)
        },
        |sorted_dtos| {
            let track = StandaloneProjected3dTrack {
                modeled_ca: &slab.modeled_ca,
                modeled_sc_dir: &slab.modeled_sc_dir,
                is_globular_structured: &slab.is_globular_structured,
                crosses_gap_after: &slab.crosses_gap_after,
            };
            (
                evaluate_standalone_span_envs(residues, &sorted_dtos, &track),
                None,
            )
        },
    );
    let alpha_spans: Vec<ConstructSpan1> = alpha_dtos.into_iter().map(|s| s.span).collect();

    let pred_alpha = !alpha_spans.is_empty();
    let pred_beta = resolve_hybrid_beta_omp(
        alpha_spans.len(),
        rm177_alpha_spans.len(),
        slab.class == MembraneSlabClass::BetaOmp,
        pred.primary_class == TopoProteinClass::BetaOmp,
    );
    let beta_spans = if pred_beta {
        if slab.class == MembraneSlabClass::BetaOmp {
            slab.proj_spans.clone()
        } else {
            rebase_pvtopo_spans(&pred.beta_omp_spans, 0, seq_len_u16)
        }
    } else {
        Vec::new()
    };

    StandalonePvTopoHybridOutcome {
        pred_alpha,
        pred_beta,
        alpha_spans,
        beta_spans,
    }
}

/// Applies [`PvTopoHybridOutcome`] onto Stage-1 `topology` and `bio.tm_helices`, replacing 1D
/// Hessa `TransmembraneHelix` spans while preserving `SignalPeptide` and `CoiledCoil` spans.
pub(crate) fn apply_pvtopo_hybrid_to_topology(
    hybrid: &PvTopoHybridOutcome<'_>,
    topology: &mut SolubleCoreCropDto,
    bio: &mut BiophysicsSummaryDto,
) {
    topology
        .topology_spans
        .retain(|ts| ts.kind != TopologySpanKind::TransmembraneHelix);
    topology
        .topology_spans
        .extend(hybrid.alpha_tm_spans.iter().copied());
    topology
        .topology_spans
        .sort_by_key(|ts| (ts.span.start_1based(), ts.span.end_1based(), ts.kind as u8));
    bio.tm_helices = u8::try_from(hybrid.alpha_tm_spans.len()).unwrap_or(u8::MAX);
}

#[cfg(test)]
#[path = "pvtopo_tests.rs"]
mod tests;
