//! Strictly 3D-Overhang-Corroborated Organelle Targeting & GPI Maturation Advisory Engine
//! (`pvault_audit::chain_eval::organelle`).
//!
//! Detects proteolytically excised Mitochondrial Targeting Sequences (**MTS**, e.g. `SOD2`),
//! Chloroplast Transit Peptides (**CTP**, e.g. `FER1`), and C-terminal **GPI-anchor propeptides**
//! (`CD59`) strictly when double-keyed by:
//! 1. **Experimental Mature-3D Overhang Corroboration**: A qualifying experimental PDB structure
//!    (`StructureSource::is_experimental()`, `pct_id_1d >= 80%`, `aligned_pairs >= 40`) in
//!    `ChainStructuralModel` (multi-domain gap-exact leftmost/rightmost boundary algebra,
//!    subtracting crystallized `seqres_n_lead`/`seqres_c_tail`, unaligned modeled template atoms,
//!    and internal `PolymerGapRun` missing-density loops, and trimming synthetic terminal cassettes
//!    plus built-in/`.pdom` large fusion partners).
//! 2. **Peer-Reviewed Biochemical Tail Signature**:
//!    - **MTS**: Eisenberg et al. (1984) normalized consensus $\alpha$-helical hydrophobic moment
//!      `mu_H(100 deg) >= 0.30` + basic Arg-rich, acidic-depleted N-tail
//!      (Claros & Vincens 1996 `MitoProt` II; Emanuelsson et al. 2000 `TargetP`; Fukasawa et al. 2015).
//!    - **CTP**: Ser/Thr-rich (`S + T >= 20%`), acidic-depleted, basic N-tail
//!      (Bruce 2000; Emanuelsson et al. 1999 `ChloroP`, 2000 `TargetP`).
//!    - **GPI**: Small-residue $\omega$-site (`G, A, S, N, D, C`) within `[-3, +2]` of the net
//!      mature PDB C-terminus + polar spacer (`4..=12 aa`) + C-terminal hydrophobic stretch
//!      (`>= 12 aa`, Kyte-Doolittle mean `>= 1.2`, `<= 1` charged residue)
//!      (Eisenhaber et al. 1999 `big-PI`; Pierleoni et al. 2008 `PredGPI`).
//! 3. **Explicit `INV-SCI-EXTERNAL-ORACLE-1` `SKIPPED` Abstention**: When no qualifying
//!    experimental mature-3D reference exists on a `FullProtein` chain (apo / AFDB-only / low-ID),
//!    emits `OrganelleTargetingOutcome::Skipped(OrganelleTargetingAbstention::NoExperimental3dReference)`
//!    and NEVER fires from raw 1D sequence heuristics alone.

use super::biology::{
    ChainBiologyClass, ChainTopologyClass, CompartmentHintFlags, TaxonomicKingdom,
};
use super::frames::CargoToExpressedFrame;
use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};
use crate::projection::AtomConstructProjection;
use crate::structural_model::ChainStructuralModel;
use crate::surface_and_rescue::{AfdbDisorderTrack, SecondaryExperimentalRef};
use pvault_3d::PerResidue3dQuality;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, CleavageMatureProfileDto, ConstructCompartmentIntent, ExtremeCTagPolicy,
    FusionTagTerminus, scan_terminal_engineering_cassettes_with_policy,
};
use pvault_core::types::{
    ConstructPos1, ConstructSpan1, Residue, StructureSource, canonicalize_polymer_gap_runs,
    decode_predicted_plddt_q,
};
use pvault_query::service::discovery::PrecomputedCluster3d;

/// Minimum experimental PDB projected 1D sequence identity (`80%`) required to corroborate
/// proteolytic N-/C-overhang excision (`INV-4`, `AUDIT-KI-06`).
pub(crate) const MIN_EXP_3D_CORROB_PCT_ID: u8 = 80;
/// Minimum experimental PDB aligned residue pairs (`40 aa`) required for overhang corroboration.
pub(crate) const MIN_EXP_3D_CORROB_ALIGNED_PAIRS: usize = 40;
/// Minimum surviving overhang length (`15 aa`) after cropping to retain a pre-crop detection.
const MIN_SURVIVING_CROPPED_OVERHANG_AA: u16 = 15;

/// MTS biochemical thresholds (Eisenberg et al. 1984; Claros & Vincens 1996; Fukasawa et al. 2015).
const MTS_MIN_OVERHANG_AA: usize = 15;
const MTS_MAX_OVERHANG_AA: usize = 80;
const MTS_MIN_HYDROPHOBIC_MOMENT: f64 = 0.30;
const MTS_WINDOW_AA: usize = 18;

/// CTP biochemical thresholds (Bruce 2000; Emanuelsson et al. 1999, 2000).
const CTP_MIN_OVERHANG_AA: usize = 20;
const CTP_MAX_OVERHANG_AA: usize = 90;

/// GPI propeptide biochemical thresholds (Eisenhaber et al. 1999; Pierleoni et al. 2008).
const GPI_MIN_OVERHANG_AA: usize = 15;
const GPI_MAX_OVERHANG_AA: usize = 45;
const GPI_MIN_HYDRO_STRETCH_AA: usize = 12;
const GPI_MIN_HYDRO_MEAN_KD: f64 = 1.2;
const GPI_MAX_SPACER_MEAN_KD: f64 = 0.5;

/// Eisenberg et al. (1984) *J. Mol. Biol.* 179:125–142 normalized consensus hydrophobicity scale
/// indexed by canonical `Residue` (`0..20`: `A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`),
/// matching `MitoProt` II (Claros & Vincens 1996).
const EISENBERG_1984_NORMALIZED: [f64; 20] = [
    0.62,  // A (0)
    0.29,  // C (1)
    -0.90, // D (2)
    -0.74, // E (3)
    1.19,  // F (4)
    0.48,  // G (5)
    -0.40, // H (6)
    1.38,  // I (7)
    -1.50, // K (8)
    1.06,  // L (9)
    0.64,  // M (10)
    -0.78, // N (11)
    0.12,  // P (12)
    -0.85, // Q (13)
    -2.53, // R (14)
    -0.18, // S (15)
    -0.05, // T (16)
    1.08,  // V (17)
    0.81,  // W (18)
    0.26,  // Y (19)
];

/// Kyte & Doolittle (1982) hydropathy scale indexed by canonical `Residue` (`0..20`).
const KYTE_DOOLITTLE: [f64; 20] = [
    1.8,  // A
    2.5,  // C
    -3.5, // D
    -3.5, // E
    2.8,  // F
    -0.4, // G
    -3.2, // H
    4.5,  // I
    -3.9, // K
    3.8,  // L
    1.9,  // M
    -3.5, // N
    -1.6, // P
    -3.5, // Q
    -4.5, // R
    -0.8, // S
    -0.7, // T
    4.2,  // V
    -0.9, // W
    -1.3, // Y
];

/// Closed 1-byte classification of 3D-corroborated organelle targeting / maturation peptides
/// (`size_of::<OrganelleTargetingKind>() == 1`, `size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum OrganelleTargetingKind {
    /// N-terminal Mitochondrial Targeting Sequence (e.g., `SOD2`).
    MitochondrialTargetingSequence = 1,
    /// N-terminal Chloroplast Transit Peptide (e.g., `FER1`).
    ChloroplastTransitPeptide = 2,
    /// C-terminal GPI-anchor propeptide cleaved at the $\omega$-site (e.g., `CD59`).
    GpiAnchorPropeptide = 3,
}

const _: () = assert!(core::mem::size_of::<OrganelleTargetingKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<OrganelleTargetingKind>>() == 1);

impl OrganelleTargetingKind {
    #[inline]
    #[must_use]
    pub(crate) const fn display_label(self) -> &'static str {
        match self {
            Self::MitochondrialTargetingSequence => "mitochondrial targeting sequence (MTS)",
            Self::ChloroplastTransitPeptide => "chloroplast transit peptide (CTP)",
            Self::GpiAnchorPropeptide => "C-terminal GPI-anchor propeptide",
        }
    }
}

/// Closed 1-byte abstention reason for organelle targeting / GPI detection (`INV-SCI-EXTERNAL-ORACLE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OrganelleTargetingAbstention {
    /// No qualifying experimental mature-3D PDB reference (`>= 80%` ID, `>= 40` aligned pairs)
    /// was available to corroborate proteolytic overhang excision.
    NoExperimental3dReference = 1,
}

const _: () = assert!(core::mem::size_of::<OrganelleTargetingAbstention>() == 1);
const _: () = assert!(core::mem::size_of::<Option<OrganelleTargetingAbstention>>() == 1);

/// Authoritative per-chain outcome of strictly 3D-overhang-corroborated organelle targeting / GPI
/// maturation auditing (`INV-4`, `INV-SCI-EXTERNAL-ORACLE-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum OrganelleTargetingOutcome {
    /// Short-circuit chain (`Empty`/`Invalid`/`TooShort`/`ShortPeptide`); emits neither advisory nor skip.
    #[default]
    NotApplicable,
    /// Explicit `INV-SCI-EXTERNAL-ORACLE-1` abstention routed into `checks.skipped`.
    Skipped(OrganelleTargetingAbstention),
    /// Qualifying experimental mature-3D reference evaluated; no corroborated MTS/CTP/GPI overhang found.
    NoneDetected,
    /// Corroborated proteolytically excised MTS, CTP, or GPI propeptide overhang detected.
    Detected {
        kind: OrganelleTargetingKind,
        overhang_span: ConstructSpan1,
        mature_boundary_1based: ConstructPos1,
        template_pct_id: u8,
    },
}

impl OrganelleTargetingOutcome {
    /// Projects a raw-chain outcome onto a `CroppedCore` (`post_crop`) span without re-running raw
    /// 3D overhang discovery (`INV-4`): excised overhangs project to `NoneDetected` (resolving
    /// `ORGANELLE_TARGETING_SIGNAL_DETECTED` into `post_crop.resolved_codes`), while retained
    /// overhangs stay `Detected` and `Skipped` deduplicates cleanly against raw `checks.skipped`.
    #[must_use]
    pub(crate) fn for_cropped_span(self, crop_span: ConstructSpan1) -> Self {
        match self {
            Self::Detected {
                kind,
                overhang_span,
                mature_boundary_1based,
                template_pct_id,
            } => {
                let ov_s = overhang_span.start_1based().max(crop_span.start_1based());
                let ov_e = overhang_span.end_1based().min(crop_span.end_1based());
                if ov_e >= ov_s
                    && ov_e.saturating_sub(ov_s).saturating_add(1)
                        >= MIN_SURVIVING_CROPPED_OVERHANG_AA
                    && let Some(clamped_span) = ConstructSpan1::from_raw_1based(ov_s, ov_e)
                {
                    let clamped_boundary = mature_boundary_1based
                        .get()
                        .clamp(crop_span.start_1based(), crop_span.end_1based());
                    Self::Detected {
                        kind,
                        overhang_span: clamped_span,
                        mature_boundary_1based: ConstructPos1::new(clamped_boundary)
                            .unwrap_or(mature_boundary_1based),
                        template_pct_id,
                    }
                } else {
                    Self::NoneDetected
                }
            }
            other => other,
        }
    }
}

/// Cohesive input descriptor for [`evaluate_corroborated_organelle_targeting`].
///
/// **Coordinate Frame Contract (`INV-4`, `AUDIT-KI-06`)**:
/// - `structural_model.domains[*].residue_map` is already in **expressed-construct coordinates**
///   (`0..expressed_residues.len()`) because Stage-4 executes `frame.rebase_stage2_and_stage3`
///   prior to organelle targeting evaluation.
/// - Immutable spine tracks (`spine_projection`, `afdb_disorder_track`, and
///   `secondary_experimental_ref`) remain in **cargo (`eval_chain`) coordinates** and are shifted
///   by `frame.cargo_offset0()` when translating to/from expressed coordinates.
pub(crate) struct OrganelleEvalInput<'a> {
    pub(crate) chain_kind: super::EvaluatedChainKind,
    pub(crate) expressed_residues: &'a [Residue],
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) biology: ChainBiologyClass,
    pub(crate) cleavage_profile: &'a CleavageMatureProfileDto,
    pub(crate) builtin_fusion: Option<BuiltInFusionTagHit>,
    pub(crate) frame: CargoToExpressedFrame,
    pub(crate) structural_model: &'a ChainStructuralModel,
    pub(crate) spine_projection: Option<&'a AtomConstructProjection>,
    pub(crate) afdb_disorder_track: Option<&'a AfdbDisorderTrack>,
    pub(crate) secondary_experimental_ref: Option<&'a SecondaryExperimentalRef>,
    pub(crate) domains: &'a [ConstructDomainSpanDto],
    pub(crate) taxonomic_kingdom: TaxonomicKingdom,
}

/// Extracted gap-exact experimental PDB boundary candidate in expressed-chain 0-based coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpDomainBoundarySummary {
    min_q0: usize,
    max_q0: usize,
    pct_id_1d: u8,
    aligned_pairs: usize,
    net_n_end0: usize,
    mature_c_end0: usize,
    net_c_overhang: usize,
    template_accession: String,
}

/// Computes maximum sliding-window amphipathic $\alpha$-helical hydrophobic moment
/// `mu_H(100 deg)` using the exact Eisenberg et al. (1984) normalized consensus scale
/// with $1/W$ window normalization (`W = min(residues.len(), 18)`).
#[must_use]
pub(crate) fn max_eisenberg_1984_hydrophobic_moment(residues: &[Residue]) -> f64 {
    let n = residues.len();
    if n == 0 {
        return 0.0;
    }
    let w = n.min(MTS_WINDOW_AA);
    let delta_rad = 100.0_f64.to_radians();
    let mut cos_lut = [0.0_f64; MTS_WINDOW_AA];
    let mut sin_lut = [0.0_f64; MTS_WINDOW_AA];
    for k in 0..w {
        #[expect(
            clippy::cast_precision_loss,
            reason = "k < MTS_WINDOW_AA (18) fits losslessly in f64"
        )]
        let angle = (k as f64) * delta_rad;
        cos_lut[k] = angle.cos();
        sin_lut[k] = angle.sin();
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "w <= MTS_WINDOW_AA (18) fits losslessly in f64"
    )]
    let inv_w = 1.0_f64 / (w as f64);
    let mut best = 0.0_f64;
    for start in 0..=(n - w) {
        let mut sum_cos = 0.0_f64;
        let mut sum_sin = 0.0_f64;
        for (k, &r) in residues[start..(start + w)].iter().enumerate() {
            let idx = r.as_usize();
            if idx < 20 {
                let h = EISENBERG_1984_NORMALIZED[idx];
                sum_cos += h * cos_lut[k];
                sum_sin += h * sin_lut[k];
            }
        }
        let mu = (sum_cos * sum_cos + sum_sin * sum_sin).sqrt() * inv_w;
        if mu > best {
            best = mu;
        }
    }
    best
}

/// Computes exact `(pre_internal_gaps, post_internal_gaps)` from canonicalized template `gap_runs`
/// using exact `PolymerGapRun::atom_idx` semantics (`gap.atom_idx` is the 0-based atom index
/// immediately FOLLOWING the missing-density break, `INV-4`):
/// - `pre_internal_gaps`: sum of `missing_residues` with `usize::from(gap.atom_idx) <= first_mapped_atom_idx`
/// - `post_internal_gaps`: sum of `missing_residues` with `usize::from(gap.atom_idx) > last_mapped_atom_idx`
#[must_use]
pub(crate) fn compute_pre_post_internal_template_gaps(
    raw_gap_runs: &[pvault_3d::PolymerGapRun],
    template_atom_len: usize,
    first_mapped_atom_idx: usize,
    last_mapped_atom_idx: usize,
) -> (usize, usize) {
    let canon = canonicalize_polymer_gap_runs(raw_gap_runs, template_atom_len);
    let mut pre = 0usize;
    let mut post = 0usize;
    for g in canon.iter() {
        let idx = usize::from(g.atom_idx);
        let miss = usize::from(g.missing_residues);
        if idx <= first_mapped_atom_idx {
            pre = pre.saturating_add(miss);
        }
        if idx > last_mapped_atom_idx {
            post = post.saturating_add(miss);
        }
    }
    (pre, post)
}

/// Resolves the expressed-frame biological core exclusion window `(n_start0, c_end0)` combining
/// `cleavage_profile.target_core_span`, built-in N-/C-fusion cargo spans, and small terminal
/// cassette `search_cargo_bounds` (including blocked-protease cassettes).
fn resolve_biological_core_bounds(
    residues: &[Residue],
    cleavage_profile: &CleavageMatureProfileDto,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    frame: CargoToExpressedFrame,
) -> (usize, usize) {
    let seq_len = residues.len();
    let mut n_start0 = 0usize;
    let mut c_end0 = seq_len;

    if let Some(hit) = builtin_fusion {
        match hit.terminus {
            FusionTagTerminus::NTerm => {
                let s0 = usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1));
                n_start0 = n_start0.max(s0);
            }
            FusionTagTerminus::CTerm => {
                let e0 = usize::from(hit.cargo_span_1based.end_1based());
                c_end0 = c_end0.min(e0);
            }
        }
    } else if frame.is_shifted() {
        n_start0 = n_start0.max(frame.cargo_offset0());
    }

    if let Some(tc) = cleavage_profile.target_core_span {
        n_start0 = n_start0.max(usize::from(tc.start_1based().saturating_sub(1)));
        c_end0 = c_end0.min(usize::from(tc.end_1based()));
    }

    let cassette = scan_terminal_engineering_cassettes_with_policy(
        residues,
        cleavage_profile.cleavage_pos.map(ConstructPos1::get),
        ExtremeCTagPolicy::SuppressExactWildType,
    );
    let bounds = cassette.search_cargo_bounds(residues);
    n_start0 = n_start0.max(bounds.start);
    c_end0 = c_end0.min(bounds.end);

    let clamped_n = n_start0.min(seq_len);
    let clamped_c = c_end0.min(seq_len).max(clamped_n);
    (clamped_n, clamped_c)
}

fn summarize_experimental_template_mapping(
    template: &PrecomputedCluster3d,
    expressed_residues: &[Residue],
    c_end0: usize,
    mapped_pairs: impl Iterator<Item = (usize, usize)>,
) -> Option<ExpDomainBoundarySummary> {
    if !template
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental)
    {
        return None;
    }
    let active_seq = template.active_3d_residues();
    let atom_len = template.atoms0.len();
    let mut aligned_pairs = 0usize;
    let mut exact_matches = 0usize;
    let mut first_pair: Option<(usize, usize)> = None;
    let mut last_pair: Option<(usize, usize)> = None;

    for (exp_q0, atom_idx) in mapped_pairs {
        let (Some(&q_res), Some(&t_res)) =
            (expressed_residues.get(exp_q0), active_seq.get(atom_idx))
        else {
            continue;
        };
        aligned_pairs += 1;
        if q_res == t_res {
            exact_matches += 1;
        }
        if first_pair.is_none_or(|(prev_q, _)| exp_q0 < prev_q) {
            first_pair = Some((exp_q0, atom_idx));
        }
        if last_pair.is_none_or(|(prev_q, _)| exp_q0 > prev_q) {
            last_pair = Some((exp_q0, atom_idx));
        }
    }
    if aligned_pairs < MIN_EXP_3D_CORROB_ALIGNED_PAIRS {
        return None;
    }
    let pct_id_usize = (exact_matches.saturating_mul(100)) / aligned_pairs;
    let pct_id_1d = u8::try_from(pct_id_usize.min(100)).unwrap_or(100);
    if pct_id_1d < MIN_EXP_3D_CORROB_PCT_ID {
        return None;
    }
    let ((min_q0, first_mapped_atom_idx), (max_q0, last_mapped_atom_idx)) =
        (first_pair?, last_pair?);
    let (pre_internal_gaps, post_internal_gaps) = compute_pre_post_internal_template_gaps(
        &template.resolved_3d.ensemble.state0.gap_runs,
        atom_len,
        first_mapped_atom_idx,
        last_mapped_atom_idx,
    );
    let net_n_end0 = min_q0.saturating_sub(
        usize::from(template.resolved_3d.seqres_n_lead)
            .saturating_add(first_mapped_atom_idx)
            .saturating_add(pre_internal_gaps),
    );
    let trailing_unaligned_atoms = atom_len.saturating_sub(last_mapped_atom_idx.saturating_add(1));
    let mature_c_end0 = max_q0
        .saturating_add(1)
        .saturating_add(usize::from(template.resolved_3d.seqres_c_tail))
        .saturating_add(trailing_unaligned_atoms)
        .saturating_add(post_internal_gaps)
        .min(c_end0);
    let net_c_overhang = c_end0.saturating_sub(mature_c_end0);
    let template_accession = template
        .resolved_3d
        .primary_accession
        .clone()
        .unwrap_or_default();

    Some(ExpDomainBoundarySummary {
        min_q0,
        max_q0,
        pct_id_1d,
        aligned_pairs,
        net_n_end0,
        mature_c_end0,
        net_c_overhang,
        template_accession,
    })
}

fn collect_qualifying_experimental_boundaries(
    inp: &OrganelleEvalInput<'_>,
    c_end0: usize,
) -> Vec<ExpDomainBoundarySummary> {
    let mut out = Vec::new();
    let offset0 = inp.frame.cargo_offset0();
    if !inp.structural_model.domains.is_empty() {
        for dom in &inp.structural_model.domains {
            let pairs = (0..dom.residue_map.domain_len()).filter_map(|local_q0| {
                let atom_idx = dom.projection.construct_to_atom_usize(local_q0)?;
                // `structural_model.domains[*].residue_map` is already in expressed coordinates
                // after `frame.rebase_stage2_and_stage3`.
                let exp_q0 = dom.residue_map.local_to_construct0(local_q0)?;
                Some((exp_q0, atom_idx))
            });
            if let Some(summary) = summarize_experimental_template_mapping(
                dom.template.as_ref(),
                inp.expressed_residues,
                c_end0,
                pairs,
            ) {
                out.push(summary);
            }
        }
    } else if let (Some(tpl), Some(proj)) = (
        inp.structural_model.primary_template.as_deref(),
        inp.spine_projection,
    ) {
        let pairs = (0..proj.construct_to_atom.len()).filter_map(|cargo_q0| {
            let atom_idx = proj.construct_to_atom_usize(cargo_q0)?;
            let exp_q0 = cargo_q0.checked_add(offset0)?;
            Some((exp_q0, atom_idx))
        });
        if let Some(summary) =
            summarize_experimental_template_mapping(tpl, inp.expressed_residues, c_end0, pairs)
        {
            out.push(summary);
        }
    }

    // AUDIT-KI-06: When primary 3D resolution selected a non-experimental template (e.g. AFDB)
    // and Stage-2 resolved a qualifying secondary mature experimental PDB (>= 80% id, >= 40 aa),
    // evaluate overhang corroboration against that experimental reference instead of skipping.
    if out.is_empty()
        && let Some(sec_ref) = inp.secondary_experimental_ref
    {
        let pairs = (0..sec_ref.projection.construct_to_atom.len()).filter_map(|cargo_q0| {
            let atom_idx = sec_ref.projection.construct_to_atom_usize(cargo_q0)?;
            let exp_q0 = cargo_q0.checked_add(offset0)?;
            Some((exp_q0, atom_idx))
        });
        if let Some(summary) = summarize_experimental_template_mapping(
            sec_ref.p3d.as_ref(),
            inp.expressed_residues,
            c_end0,
            pairs,
        ) {
            out.push(summary);
        }
    }
    out
}

fn select_n_most_boundary(
    summaries: &[ExpDomainBoundarySummary],
) -> Option<&ExpDomainBoundarySummary> {
    summaries.iter().min_by(|a, b| {
        a.min_q0
            .cmp(&b.min_q0)
            .then_with(|| b.pct_id_1d.cmp(&a.pct_id_1d))
            .then_with(|| b.aligned_pairs.cmp(&a.aligned_pairs))
            .then_with(|| a.net_n_end0.cmp(&b.net_n_end0))
            .then_with(|| a.template_accession.cmp(&b.template_accession))
    })
}

fn select_c_most_boundary(
    summaries: &[ExpDomainBoundarySummary],
) -> Option<&ExpDomainBoundarySummary> {
    summaries.iter().min_by(|a, b| {
        b.max_q0
            .cmp(&a.max_q0)
            .then_with(|| b.pct_id_1d.cmp(&a.pct_id_1d))
            .then_with(|| b.aligned_pairs.cmp(&a.aligned_pairs))
            .then_with(|| a.net_c_overhang.cmp(&b.net_c_overhang))
            .then_with(|| a.template_accession.cmp(&b.template_accession))
    })
}

fn count_high_plddt_positions_in_single_track(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    overhang_s0: usize,
    overhang_e0: usize,
    offset0: usize,
) -> usize {
    let PerResidue3dQuality::PredictedPlddt(plddt_slice) = p3d.quality_track() else {
        return 0;
    };
    let mut high_plddt = 0usize;
    for q_exp in overhang_s0..overhang_e0 {
        if let Some(q_cargo) = q_exp.checked_sub(offset0)
            && let Some(atom_idx) = proj.construct_to_atom_usize(q_cargo)
            && plddt_slice
                .get(atom_idx)
                .copied()
                .and_then(decode_predicted_plddt_q)
                .is_some_and(|p| p >= 70)
        {
            high_plddt += 1;
        }
    }
    high_plddt
}

fn count_high_plddt_positions_in_model(
    overhang_s0: usize,
    overhang_e0: usize,
    inp: &OrganelleEvalInput<'_>,
) -> usize {
    let offset0 = inp.frame.cargo_offset0();
    if let Some(track) = inp.afdb_disorder_track {
        return count_high_plddt_positions_in_single_track(
            track.p3d.as_ref(),
            &track.projection,
            overhang_s0,
            overhang_e0,
            offset0,
        );
    }
    // AUDIT-KI-06: When primary is AFDB (no separate parallel `afdb_disorder_track`), inspect
    // each admitted domain's own matched `(dom.template, dom.projection, dom.residue_map)` so
    // folded N-terminal domains on multi-domain AFDB chains veto false transit peptides without
    // cross-template atom-index mismatch. Fall back to `(primary_template, spine_projection)`
    // strictly when `domains` is empty (`primary_template == spine.pre_resolved_3d`).
    if !inp.structural_model.domains.is_empty() {
        let mut high_plddt = 0usize;
        for q_exp in overhang_s0..overhang_e0 {
            let covered = inp.structural_model.domains.iter().any(|dom| {
                let PerResidue3dQuality::PredictedPlddt(plddt_slice) = dom.template.quality_track()
                else {
                    return false;
                };
                // `dom.residue_map` is already rebased into expressed coordinates by Stage 4.
                dom.residue_map
                    .construct0_to_local(q_exp)
                    .and_then(|local_q0| dom.projection.construct_to_atom_usize(local_q0))
                    .and_then(|atom_idx| plddt_slice.get(atom_idx).copied())
                    .and_then(decode_predicted_plddt_q)
                    .is_some_and(|p| p >= 70)
            });
            if covered {
                high_plddt += 1;
            }
        }
        return high_plddt;
    }
    if let (Some(tpl), Some(proj)) = (
        inp.structural_model.primary_template.as_deref(),
        inp.spine_projection,
    ) {
        return count_high_plddt_positions_in_single_track(
            tpl,
            proj,
            overhang_s0,
            overhang_e0,
            offset0,
        );
    }
    0
}

fn is_overhang_covered_by_folded_domain(
    overhang_s0: usize,
    overhang_e0: usize,
    inp: &OrganelleEvalInput<'_>,
) -> bool {
    let overhang_len = overhang_e0.saturating_sub(overhang_s0);
    if overhang_len == 0 {
        return false;
    }
    // 1. Annotated Pfam `.pdom` folded-domain veto (>= 50% coverage)
    let mut pdom_covered = 0usize;
    for q0 in overhang_s0..overhang_e0 {
        let Ok(pos1) = u16::try_from(q0.saturating_add(1)) else {
            break;
        };
        let in_pdom = inp.domains.iter().any(|d| {
            d.source == ConstructDomainSource::PfamPdom
                && pos1 >= d.span.start_1based()
                && pos1 <= d.span.end_1based()
        });
        if in_pdom {
            pdom_covered += 1;
        }
    }
    if pdom_covered.saturating_mul(2) >= overhang_len {
        return true;
    }

    // 2. High-confidence AFDB folded-domain veto (>= 50% of overhang residues with decoded pLDDT >= 70;
    //    `UNANNOTATED_PLDDT_SENTINEL = 255` decodes to `None` and NEVER vetoes).
    let high_plddt = count_high_plddt_positions_in_model(overhang_s0, overhang_e0, inp);
    high_plddt.saturating_mul(2) >= overhang_len
}

#[inline]
const fn is_prokaryotic_context(
    topology: ChainTopologyClass,
    compartment_flags: CompartmentHintFlags,
    kingdom: TaxonomicKingdom,
) -> bool {
    kingdom.is_prokaryotic()
        || topology.is_outer_membrane_beta_barrel()
        || compartment_flags.is_prokaryotic_compartment()
}

/// Classifies an N-terminal experimental-3D-corroborated overhang slice (`residues[n_start0..net_n_end0]`)
/// into MTS or CTP using canonical peer-reviewed biochemical criteria gated by typed
/// [`CompartmentHintFlags`] and [`TaxonomicKingdom`] (`INV-4`, `INV-AUDIT-ADT-TRUST-2`).
fn classify_n_terminal_transit_peptide(
    tail: &[Residue],
    compartment_flags: CompartmentHintFlags,
    kingdom: TaxonomicKingdom,
) -> Option<OrganelleTargetingKind> {
    let len = tail.len();
    if !(MTS_MIN_OVERHANG_AA..=CTP_MAX_OVERHANG_AA).contains(&len) {
        return None;
    }
    let mut r_cnt = 0usize;
    let mut k_cnt = 0usize;
    let mut acidic_cnt = 0usize;
    let mut st_cnt = 0usize;
    for &res in tail {
        match res {
            Residue::R => r_cnt += 1,
            Residue::K => k_cnt += 1,
            Residue::D | Residue::E => acidic_cnt += 1,
            Residue::S | Residue::T => st_cnt += 1,
            _ => {}
        }
    }
    // Acidic-depleted ((D + E) / L <= 0.05 and D + E <= 2) & net positive charge >= +2
    if acidic_cnt > 2 || acidic_cnt.saturating_mul(20) > len {
        return None;
    }
    let basic_cnt = r_cnt.saturating_add(k_cnt);
    if basic_cnt < acidic_cnt.saturating_add(2) {
        return None;
    }

    let is_st_rich = st_cnt.saturating_mul(5) >= len; // (S + T) / L >= 0.20
    let ctp_len_ok = (CTP_MIN_OVERHANG_AA..=CTP_MAX_OVERHANG_AA).contains(&len);
    let mts_len_ok = (MTS_MIN_OVERHANG_AA..=MTS_MAX_OVERHANG_AA).contains(&len);
    let ctp_biologically_allowed = !kingdom.forbids_chloroplast()
        && (compartment_flags.has_chloroplast()
            || !compartment_flags.has_non_plastid_compartment());

    // 1. Chloroplast Transit Peptide (CTP): Ser/Thr-rich (>= 20%), basic, acidic-depleted,
    //    strictly gated out on non-plastid compartments and non-plant kingdoms.
    if ctp_len_ok && is_st_rich && ctp_biologically_allowed {
        return Some(OrganelleTargetingKind::ChloroplastTransitPeptide);
    }

    // 2. Mitochondrial Targeting Sequence (MTS): Arg-enriched, acidic-depleted, amphipathic
    //    Eisenberg (1984) alpha-helical hydrophobic moment >= 0.30.
    let arg_or_basic_ok = r_cnt >= 2 || basic_cnt.saturating_mul(10) >= len;
    if mts_len_ok
        && arg_or_basic_ok
        && !compartment_flags.has_chloroplast()
        && (!is_st_rich
            || compartment_flags.has_metazoan_or_mitochondrial_hint()
            || !ctp_biologically_allowed)
        && max_eisenberg_1984_hydrophobic_moment(tail) >= MTS_MIN_HYDROPHOBIC_MOMENT
    {
        return Some(OrganelleTargetingKind::MitochondrialTargetingSequence);
    }
    None
}

fn mean_kyte_doolittle(slice: &[Residue]) -> f64 {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &r in slice {
        let idx = r.as_usize();
        if idx < 20 {
            sum += KYTE_DOOLITTLE[idx];
            cnt += 1;
        }
    }
    if cnt == 0 {
        0.0
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "GPI propeptide tail window is <= 45 aa, exact in f64"
        )]
        {
            sum / (cnt as f64)
        }
    }
}

#[inline]
const fn is_gpi_omega_residue(r: Residue) -> bool {
    matches!(
        r,
        Residue::G | Residue::A | Residue::S | Residue::N | Residue::D | Residue::C
    )
}

/// Validates a canonical C-terminal GPI-anchor propeptide (Eisenhaber et al. 1999 `big-PI`;
/// Pierleoni et al. 2008 `PredGPI`): small-residue $\omega$-site within `[-3, +2]` of the net
/// mature PDB C-terminus (`mature_c_end0`), short polar spacer (`4..=12 aa`, KD mean `< 0.5`),
/// followed by a hydrophobic tail stretch (`>= 12 aa`, KD mean `>= 1.2`, `<= 1` charged residue).
fn matches_gpi_propeptide_biochemistry(
    expressed_residues: &[Residue],
    mature_c_end0: usize,
    c_end0: usize,
) -> bool {
    let tail_len = c_end0.saturating_sub(mature_c_end0);
    if !(GPI_MIN_OVERHANG_AA..=GPI_MAX_OVERHANG_AA).contains(&tail_len) {
        return false;
    }
    // Check small-residue omega-site within [-3, +2] of mature_c_boundary_1based (= mature_c_end0).
    // 0-based omega index corresponding to mature_c_boundary_1based is `mature_c_end0 - 1`.
    let omega_center0 = mature_c_end0.saturating_sub(1);
    let omega_lo = omega_center0.saturating_sub(3);
    let omega_hi = (omega_center0 + 2).min(c_end0.saturating_sub(1));
    let mut has_valid_architecture = false;

    for omega0 in omega_lo..=omega_hi {
        if !expressed_residues
            .get(omega0)
            .is_some_and(|&r| is_gpi_omega_residue(r))
        {
            continue;
        }
        let after_omega = omega0.saturating_add(1);
        for spacer_len in 4usize..=12 {
            let hydro_start = after_omega.saturating_add(spacer_len);
            if hydro_start.saturating_add(GPI_MIN_HYDRO_STRETCH_AA) > c_end0 {
                break;
            }
            let spacer = &expressed_residues[after_omega..hydro_start];
            if mean_kyte_doolittle(spacer) >= GPI_MAX_SPACER_MEAN_KD {
                continue;
            }
            let hydro_tail = &expressed_residues[hydro_start..c_end0];
            let has_hydro_window = hydro_tail.windows(GPI_MIN_HYDRO_STRETCH_AA).any(|win| {
                let charged = win
                    .iter()
                    .filter(|&&r| matches!(r, Residue::D | Residue::E | Residue::K | Residue::R))
                    .count();
                charged <= 1 && mean_kyte_doolittle(win) >= GPI_MIN_HYDRO_MEAN_KD
            });
            if has_hydro_window {
                has_valid_architecture = true;
                break;
            }
        }
        if has_valid_architecture {
            break;
        }
    }
    has_valid_architecture
}

fn try_detect_n_terminal_transit_peptide(
    inp: &OrganelleEvalInput<'_>,
    summaries: &[ExpDomainBoundarySummary],
    n_start0: usize,
    c_end0: usize,
) -> Option<OrganelleTargetingOutcome> {
    let n_dom = select_n_most_boundary(summaries)?;
    let net_n_end0 = n_dom.net_n_end0.min(c_end0);
    let ctp_only = match inp.biology.signal_peptide {
        super::biology::ResolvedSignalPeptide::None
        | super::biology::ResolvedSignalPeptide::Absent(_)
        | super::biology::ResolvedSignalPeptide::SuppressedCytoplasmic { .. } => false,
        super::biology::ResolvedSignalPeptide::Active {
            cleavage_pos: sp_pos,
            provenance: pvault_core::biophysics::SignalPeptideProvenance::Predicted,
        } if pvault_core::biophysics::detect_canonical_expression_leader_with_core(
            inp.expressed_residues,
        )
        .is_none()
            && net_n_end0 >= usize::from(sp_pos.get()).saturating_add(15) =>
        {
            true
        }
        super::biology::ResolvedSignalPeptide::Active { .. }
        | super::biology::ResolvedSignalPeptide::ActiveUnlocalizedCurated => return None,
    };
    let n_eval_start0 = if ctp_only
        && inp.cleavage_profile.n_cleavage_mechanism
            == pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase
    {
        0
    } else {
        n_start0
    };
    if net_n_end0 <= n_eval_start0
        || is_overhang_covered_by_folded_domain(n_eval_start0, net_n_end0, inp)
    {
        return None;
    }
    let kind = classify_n_terminal_transit_peptide(
        &inp.expressed_residues[n_eval_start0..net_n_end0],
        inp.biology.compartment_flags,
        inp.taxonomic_kingdom,
    )?;
    if ctp_only && kind != OrganelleTargetingKind::ChloroplastTransitPeptide {
        return None;
    }
    let s1 = u16::try_from(n_eval_start0.saturating_add(1)).ok()?;
    let e1 = u16::try_from(net_n_end0).ok()?;
    let overhang_span = ConstructSpan1::from_raw_1based(s1, e1)?;
    let mature_boundary_1based = ConstructPos1::try_from_usize(net_n_end0.saturating_add(1))?;
    Some(OrganelleTargetingOutcome::Detected {
        kind,
        overhang_span,
        mature_boundary_1based,
        template_pct_id: n_dom.pct_id_1d,
    })
}

/// Evaluates strictly 3D-overhang-corroborated MTS, CTP, and GPI-anchor propeptide maturation
/// signals with explicit `INV-SCI-EXTERNAL-ORACLE-1` `SKIPPED` abstention when no qualifying
/// experimental mature-3D reference exists (`INV-4`).
#[must_use]
pub(crate) fn evaluate_corroborated_organelle_targeting(
    inp: &OrganelleEvalInput<'_>,
) -> OrganelleTargetingOutcome {
    if !inp.chain_kind.is_full_protein() || inp.expressed_residues.is_empty() {
        return OrganelleTargetingOutcome::NotApplicable;
    }

    let (n_start0, c_end0) = resolve_biological_core_bounds(
        inp.expressed_residues,
        inp.cleavage_profile,
        inp.builtin_fusion,
        inp.frame,
    );
    let summaries = collect_qualifying_experimental_boundaries(inp, c_end0);
    if summaries.is_empty() {
        return OrganelleTargetingOutcome::Skipped(
            OrganelleTargetingAbstention::NoExperimental3dReference,
        );
    }

    if is_prokaryotic_context(
        inp.biology.topology,
        inp.biology.compartment_flags,
        inp.taxonomic_kingdom,
    ) {
        return OrganelleTargetingOutcome::NoneDetected;
    }

    if let Some(detected) = try_detect_n_terminal_transit_peptide(inp, &summaries, n_start0, c_end0)
    {
        return detected;
    }

    // 2. C-terminal GPI-anchor propeptide check (gated to secreted/membrane/SP-bearing eukaryotic constructs)
    let gpi_compartment_eligible = inp.biology.signal_peptide.is_active()
        || matches!(
            inp.intent,
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
        );
    if gpi_compartment_eligible && let Some(c_dom) = select_c_most_boundary(&summaries) {
        let mature_c_end0 = c_dom.mature_c_end0;
        if c_end0 > mature_c_end0
            && !is_overhang_covered_by_folded_domain(mature_c_end0, c_end0, inp)
            && matches_gpi_propeptide_biochemistry(inp.expressed_residues, mature_c_end0, c_end0)
            && let Ok(s1) = u16::try_from(mature_c_end0.saturating_add(1))
            && let Ok(e1) = u16::try_from(c_end0)
            && let Some(overhang_span) = ConstructSpan1::from_raw_1based(s1, e1)
            && let Some(mature_boundary_1based) = ConstructPos1::try_from_usize(mature_c_end0)
        {
            return OrganelleTargetingOutcome::Detected {
                kind: OrganelleTargetingKind::GpiAnchorPropeptide,
                overhang_span,
                mature_boundary_1based,
                template_pct_id: c_dom.pct_id_1d,
            };
        }
    }

    OrganelleTargetingOutcome::NoneDetected
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_res(seq: &str) -> Vec<Residue> {
        seq.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn eisenberg_1984_normalized_hydrophobic_moment_matches_canonical_sod2_mts() {
        // Human SOD2 (P04179) 24-aa MTS: MLSRAVCGTSRQLAPVLGYLGSRQ
        let sod2_mts = parse_res("MLSRAVCGTSRQLAPVLGYLGSRQ");
        let mu_h = max_eisenberg_1984_hydrophobic_moment(&sod2_mts);
        assert!(
            (mu_h - 0.4617).abs() < 0.01,
            "SOD2 MTS Eisenberg (1984) normalized mu_H must be ~0.4617, got {mu_h:.4}"
        );
        assert_eq!(
            classify_n_terminal_transit_peptide(
                &sod2_mts,
                CompartmentHintFlags::NONE,
                TaxonomicKingdom::Metazoa,
            ),
            Some(OrganelleTargetingKind::MitochondrialTargetingSequence)
        );
    }

    #[test]
    fn fer1_ctp_and_cd59_gpi_biochemistry_match_canonical_thresholds() {
        // Spinach FER1 (P00221) 50-aa chloroplast transit peptide (Ser/Thr-rich, basic, acidic-depleted)
        let fer1_ctp = parse_res("MAATTALSTMVSTTSAFTSGAKATLPSSSLKSSGFVPRRVAITAAYKVTL");
        assert_eq!(
            classify_n_terminal_transit_peptide(
                &fer1_ctp,
                CompartmentHintFlags::NONE,
                TaxonomicKingdom::Viridiplantae,
            ),
            Some(OrganelleTargetingKind::ChloroplastTransitPeptide)
        );
        // Unknown kingdom + empty flags still classifies FER1 CTP, whereas Metazoa / Secreted
        // strictly vetoes CTP (`INV-AUDIT-ADT-TRUST-2`, e.g., Bovine Pro-BPTI P00974).
        assert_eq!(
            classify_n_terminal_transit_peptide(
                &fer1_ctp,
                CompartmentHintFlags::NONE,
                TaxonomicKingdom::Unknown,
            ),
            Some(OrganelleTargetingKind::ChloroplastTransitPeptide)
        );
        assert_ne!(
            classify_n_terminal_transit_peptide(
                &fer1_ctp,
                CompartmentHintFlags::from_hint_strings(&["Secreted".to_owned()]),
                TaxonomicKingdom::Metazoa,
            ),
            Some(OrganelleTargetingKind::ChloroplastTransitPeptide)
        );
        assert!(is_prokaryotic_context(
            ChainTopologyClass::Globular,
            CompartmentHintFlags::NONE,
            TaxonomicKingdom::Bacteria,
        ));
        // Remote `< 50%` ID cross-kingdom centroid (`*_ECOLI`) must NOT coerce an unanchored
        // eukaryotic construct (`has_trusted_homology == false`) to `Bacteria` (`INV-AUDIT-ADT-TRUST-2`).
        let low_id_hint =
            TaxonomicKingdom::select_accession_hint(false, Some("FER_ECOLI"), "my_euk_query");
        assert_eq!(
            TaxonomicKingdom::resolve(None, None, low_id_hint),
            TaxonomicKingdom::Unknown
        );
        let high_id_hint =
            TaxonomicKingdom::select_accession_hint(true, Some("FER_ECOLI"), "my_euk_query");
        assert_eq!(
            TaxonomicKingdom::resolve(None, None, high_id_hint),
            TaxonomicKingdom::Bacteria
        );

        // Human CD59 (P13987) mature C-terminus (...NEQLEN, omega = N102) + 26-aa GPI propeptide
        let cd59_full = parse_res(concat!(
            "MGIQGGSVLFGLLLVLAVFCHSGHSLQCYNCPNPTADCKTAVNCSSDFDACLITKAGLQV",
            "YNKCWKFEHCNFNDVTTRLRENELTYYCCKKDLCNFNEQLENGGTSLSEKTVLLLVTPFL",
            "AAAWSLHP"
        ));
        assert_eq!(cd59_full.len(), 128);
        assert!(matches_gpi_propeptide_biochemistry(&cd59_full, 102, 128));
        // Random charged cytosolic C-tail must NOT match GPI
        let non_gpi = parse_res(concat!(
            "MGIQGGSVLFGLLLVLAVFCHSGHSLQCYNCPNPTADCKTAVNCSSDFDACLITKAGLQV",
            "YNKCWKFEHCNFNDVTTRLRENELTYYCCKKDLCNFNEQLENDDKEKEKDDKEREKEKDD",
            "KEREKDDD"
        ));
        assert!(!matches_gpi_propeptide_biochemistry(&non_gpi, 102, 128));
    }

    #[test]
    fn polymer_gap_run_atom_idx_boundary_semantics_are_exact() {
        // Gaps at atom_idx = 5 (missing 4 res between atom 4 and atom 5),
        // atom_idx = 50 (interior missing 6 res between atom 49 and atom 50),
        // and atom_idx = 51 (trailing missing 7 res between atom 50 and atom 51).
        let gaps = vec![
            pvault_3d::PolymerGapRun {
                atom_idx: 5,
                missing_residues: 4,
            },
            pvault_3d::PolymerGapRun {
                atom_idx: 50,
                missing_residues: 6,
            },
            pvault_3d::PolymerGapRun {
                atom_idx: 51,
                missing_residues: 7,
            },
        ];
        // first_mapped_atom_idx == 5 -> gap at atom_idx == 5 MUST be in pre_internal_gaps (<= 5).
        // last_mapped_atom_idx == 50 -> interior gap at atom_idx == 50 MUST NOT be in post_internal_gaps (> 50);
        // trailing gap at atom_idx == 51 MUST be in post_internal_gaps (> 50).
        let (pre, post) = compute_pre_post_internal_template_gaps(&gaps, 60, 5, 50);
        assert_eq!(
            pre, 4,
            "gap.atom_idx == first_mapped_atom_idx must count as pre-gap"
        );
        assert_eq!(
            post, 7,
            "interior gap.atom_idx == last_mapped_atom_idx must be excluded; atom_idx == last + 1 must count"
        );
    }

    #[test]
    fn cropped_span_projection_resolves_excised_overhang_and_preserves_retained() {
        let detected = OrganelleTargetingOutcome::Detected {
            kind: OrganelleTargetingKind::MitochondrialTargetingSequence,
            overhang_span: ConstructSpan1::from_raw_1based(1, 24).expect("span"),
            mature_boundary_1based: ConstructPos1::new(25).expect("pos"),
            template_pct_id: 98,
        };
        let cropped_mature = ConstructSpan1::from_raw_1based(25, 222).expect("mature");
        assert_eq!(
            detected.for_cropped_span(cropped_mature),
            OrganelleTargetingOutcome::NoneDetected
        );
        let cropped_retaining_mts = ConstructSpan1::from_raw_1based(1, 200).expect("keep");
        assert!(matches!(
            detected.for_cropped_span(cropped_retaining_mts),
            OrganelleTargetingOutcome::Detected { .. }
        ));
        let skipped = OrganelleTargetingOutcome::Skipped(
            OrganelleTargetingAbstention::NoExperimental3dReference,
        );
        assert_eq!(skipped.for_cropped_span(cropped_mature), skipped);
    }

    #[test]
    fn multi_domain_tie_breaking_is_permutation_invariant() {
        let a = ExpDomainBoundarySummary {
            min_q0: 24,
            max_q0: 150,
            pct_id_1d: 95,
            aligned_pairs: 120,
            net_n_end0: 24,
            mature_c_end0: 151,
            net_c_overhang: 10,
            template_accession: "1AAA_A".to_owned(),
        };
        let b = ExpDomainBoundarySummary {
            template_accession: "1BBB_A".to_owned(),
            ..a.clone()
        };
        let ab = [a.clone(), b.clone()];
        let ba = [b, a];
        assert_eq!(
            select_n_most_boundary(&ab).map(|s| s.template_accession.as_str()),
            Some("1AAA_A")
        );
        assert_eq!(
            select_n_most_boundary(&ba).map(|s| s.template_accession.as_str()),
            Some("1AAA_A")
        );
        assert_eq!(
            select_c_most_boundary(&ab).map(|s| s.template_accession.as_str()),
            Some("1AAA_A")
        );
        assert_eq!(
            select_c_most_boundary(&ba).map(|s| s.template_accession.as_str()),
            Some("1AAA_A")
        );
    }

    fn make_synthetic_p3d(
        res: &[Residue],
        source: StructureSource,
        acc: &str,
        quality_q: Vec<u8>,
    ) -> PrecomputedCluster3d {
        let n = res.len();
        #[expect(
            clippy::cast_precision_loss,
            reason = "test synthetic chain length <= 500 fits losslessly in f32"
        )]
        let atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
            .map(|i| {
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
        let mut state0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(res, &atoms0, None)
            .expect("valid synthetic frame");
        state0.quality_q = quality_q;
        PrecomputedCluster3d {
            rep_residues: res.to_vec(),
            resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
                source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                    chain_id: pvault_core::types::P3dChainId::new(0).expect("valid P3dChainId"),
                },
                structure_source: Some(source),
                license: None,
                chain_residues: res.to_vec(),
                ensemble: pvault_storage::p3d::StoredEnsemble3D {
                    state0,
                    variant_deltas: Vec::new(),
                },
                states_3di: None,
                span: None,
                full_chain_len: u16::try_from(n).ok(),
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
                ref_segments: Vec::new(),
                seqres_n_lead: 0,
                seqres_c_tail: 0,
                mean_plddt: None,
                mean_b_factor: None,
                resolution_angstroms: None,
                primary_accession: Some(acc.to_owned()),
                secondary_accession: None,
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            atoms0,
        }
    }

    fn make_synthetic_afdb_track(res: &[Residue], quality_q: Vec<u8>) -> AfdbDisorderTrack {
        let p3d = make_synthetic_p3d(res, StructureSource::AfdbSwissProt, "AF-TEST-F1", quality_q);
        let proj = AtomConstructProjection::build(&p3d, res);
        AfdbDisorderTrack {
            p3d: std::sync::Arc::new(p3d),
            projection: proj,
        }
    }

    fn make_test_eval_input<'a>(
        expressed_residues: &'a [Residue],
        cleavage_profile: &'a CleavageMatureProfileDto,
        frame: CargoToExpressedFrame,
        structural_model: &'a ChainStructuralModel,
        afdb_disorder_track: Option<&'a AfdbDisorderTrack>,
        secondary_experimental_ref: Option<&'a SecondaryExperimentalRef>,
    ) -> OrganelleEvalInput<'a> {
        OrganelleEvalInput {
            chain_kind: super::super::EvaluatedChainKind::FullProtein,
            expressed_residues,
            intent: ConstructCompartmentIntent::Cytosolic,
            biology: ChainBiologyClass {
                topology: ChainTopologyClass::Globular,
                signal_peptide: super::super::biology::ResolvedSignalPeptide::None,
                ig_class: super::super::biology::IgBiologyClass::None,
                compartment_flags: CompartmentHintFlags::NONE,
                complexity: super::super::biology::SequenceComplexityClass::Normal,
            },
            cleavage_profile,
            builtin_fusion: None,
            frame,
            structural_model,
            spine_projection: None,
            afdb_disorder_track,
            secondary_experimental_ref,
            domains: &[],
            taxonomic_kingdom: TaxonomicKingdom::Metazoa,
        }
    }

    #[test]
    fn afdb_unannotated_plddt_sentinel_does_not_veto_overhang_while_high_plddt_does() {
        let seq_str = "MLSRAVCGTSRQLAPVLGYLGSRQKHSLPDLPYDYGALEPHINAQIMQLHHSKHHAAYVNNLNVTEEKYQEALAKGDVTAQIALQPALK";
        let res = parse_res(seq_str);
        let n = res.len();
        let frame = CargoToExpressedFrame::from_fusion(None, n);
        let cleavage = CleavageMatureProfileDto::default();
        let empty_model = ChainStructuralModel::default();

        let sentinel_track = make_synthetic_afdb_track(
            &res,
            vec![pvault_core::types::UNANNOTATED_PLDDT_SENTINEL; n],
        );
        let inp_sentinel = make_test_eval_input(
            &res,
            &cleavage,
            frame,
            &empty_model,
            Some(&sentinel_track),
            None,
        );
        assert!(
            !is_overhang_covered_by_folded_domain(0, 24, &inp_sentinel),
            "UNANNOTATED_PLDDT_SENTINEL (255) must decode to None and never veto valid MTS overhang"
        );

        let folded_track = make_synthetic_afdb_track(&res, vec![85u8; n]);
        let inp_folded = make_test_eval_input(
            &res,
            &cleavage,
            frame,
            &empty_model,
            Some(&folded_track),
            None,
        );
        assert!(
            is_overhang_covered_by_folded_domain(0, 24, &inp_folded),
            "valid AFDB pLDDT 85 (>= 70) across overhang must trigger folded-domain veto"
        );
    }

    fn make_test_projected_domain(
        cargo: &[Residue],
        tpl: std::sync::Arc<PrecomputedCluster3d>,
        s0: usize,
        e0: usize,
    ) -> crate::structural_model::ProjectedDomain3d {
        let proj = AtomConstructProjection::build(&tpl, &cargo[s0..e0]);
        let atom_len = tpl.atoms0.len();
        crate::structural_model::ProjectedDomain3d {
            topology: crate::structural_model::DomainTopologySpan::Contiguous(
                ConstructSpan1::from_raw_1based(
                    u16::try_from(s0 + 1).expect("u16"),
                    u16::try_from(e0).expect("u16"),
                )
                .expect("span"),
            ),
            residue_map: crate::structural_model::DomainResidueMap::contiguous(s0, e0),
            template: tpl,
            projection: proj,
            vetted_cofactor_contacts:
                crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
            verified_cofactor_spans: Vec::new(),
            propagated_metal_cys_construct_indices: Vec::new(),
            provenance_segments: Vec::new(),
            per_res_hse: Vec::new(),
            atom_topo_mask: pvault_core::types::FrameMask::falses(atom_len),
            fold_authority: crate::crop_3d::GlobularFoldAuthority::GlobularCompact,
        }
    }

    fn make_test_sumo_fusion(fusion_len: usize, expressed_len: usize) -> BuiltInFusionTagHit {
        BuiltInFusionTagHit {
            kind: pvault_core::biophysics::BuiltInFusionTagKind::Sumo,
            tag_label: "SUMO",
            protease_label: "Ulp1",
            terminus: FusionTagTerminus::NTerm,
            tag_span_1based: ConstructSpan1::from_raw_1based(1, 20).expect("tag span"),
            scissile_cut_0based: fusion_len,
            motif_recognition_end_0based: fusion_len,
            cargo_span_1based: ConstructSpan1::from_raw_1based(
                u16::try_from(fusion_len + 1).expect("u16"),
                u16::try_from(expressed_len).expect("u16"),
            )
            .expect("cargo span"),
            identity_pct: 100,
        }
    }

    #[test]
    fn audit_ki06_multidomain_afdb_and_nterm_fusion_rebase_preserve_folded_veto_and_boundaries() {
        let fusion_prefix = "MGSSHHHHHHSSGLVPRGSH";
        let mts_tail = "MLSRAVCGTSRQLAPVLGYLGSRQ";
        let mature_core = "KHSLPDLPYDYGALEPHINAQIMQLHHSKHHAAYVNNLNVTEEKYQEALAKGDVTAQIALQPALK";
        let expressed = parse_res(&format!("{fusion_prefix}{mts_tail}{mature_core}"));
        let cargo = parse_res(&format!("{mts_tail}{mature_core}"));
        let (mts_len, cargo_len) = (mts_tail.len(), cargo.len());
        let fusion_hit = make_test_sumo_fusion(fusion_prefix.len(), expressed.len());
        let frame = CargoToExpressedFrame::from_fusion(Some(fusion_hit), expressed.len());
        let cleavage = CleavageMatureProfileDto::default();
        let (n_dom_res, c_dom_res) = (&cargo[..mts_len], &cargo[mts_len..]);
        let c_afdb = std::sync::Arc::new(make_synthetic_p3d(
            c_dom_res,
            StructureSource::AfdbSwissProt,
            "AF-CDOM-F1",
            vec![90u8; c_dom_res.len()],
        ));
        let sec_pdb_p3d = std::sync::Arc::new(make_synthetic_p3d(
            c_dom_res,
            StructureSource::WwPdb,
            "9GYR_A",
            vec![20u8; c_dom_res.len()],
        ));
        let sec_ref = SecondaryExperimentalRef {
            projection: AtomConstructProjection::build(&sec_pdb_p3d, &cargo),
            p3d: std::sync::Arc::clone(&sec_pdb_p3d),
        };
        let eval_with = |model: &ChainStructuralModel, sec: Option<&SecondaryExperimentalRef>| {
            let mut inp = make_test_eval_input(&expressed, &cleavage, frame, model, None, sec);
            inp.builtin_fusion = Some(fusion_hit);
            evaluate_corroborated_organelle_targeting(&inp)
        };

        let n_afdb = std::sync::Arc::new(make_synthetic_p3d(
            n_dom_res,
            StructureSource::AfdbSwissProt,
            "AF-NDOM-F1",
            vec![90u8; n_dom_res.len()],
        ));
        let mut model_folded = ChainStructuralModel {
            primary_template: Some(std::sync::Arc::clone(&c_afdb)),
            domains: vec![
                make_test_projected_domain(&cargo, n_afdb, 0, mts_len),
                make_test_projected_domain(
                    &cargo,
                    std::sync::Arc::clone(&c_afdb),
                    mts_len,
                    cargo_len,
                ),
            ],
            ..ChainStructuralModel::default()
        };
        model_folded.rebase_construct_positions(frame.cargo_offset0(), expressed.len());
        assert_eq!(
            eval_with(&model_folded, Some(&sec_ref)),
            OrganelleTargetingOutcome::NoneDetected
        );

        let n_afdb_dis = std::sync::Arc::new(make_synthetic_p3d(
            n_dom_res,
            StructureSource::AfdbSwissProt,
            "AF-NDOM-DIS",
            vec![40u8; n_dom_res.len()],
        ));
        let mut model_dis = ChainStructuralModel {
            primary_template: Some(std::sync::Arc::clone(&c_afdb)),
            domains: vec![
                make_test_projected_domain(&cargo, n_afdb_dis, 0, mts_len),
                make_test_projected_domain(&cargo, c_afdb, mts_len, cargo_len),
            ],
            ..ChainStructuralModel::default()
        };
        model_dis.rebase_construct_positions(frame.cargo_offset0(), expressed.len());
        assert!(matches!(
            eval_with(&model_dis, Some(&sec_ref)),
            OrganelleTargetingOutcome::Detected {
                kind: OrganelleTargetingKind::MitochondrialTargetingSequence,
                overhang_span,
                ..
            } if overhang_span.start_1based() == 21 && overhang_span.end_1based() == 44
        ));

        let mut model_exp = ChainStructuralModel {
            primary_template: Some(std::sync::Arc::clone(&sec_pdb_p3d)),
            domains: vec![make_test_projected_domain(
                &cargo,
                sec_pdb_p3d,
                mts_len,
                cargo_len,
            )],
            ..ChainStructuralModel::default()
        };
        model_exp.rebase_construct_positions(frame.cargo_offset0(), expressed.len());
        assert!(matches!(
            eval_with(&model_exp, None),
            OrganelleTargetingOutcome::Detected {
                kind: OrganelleTargetingKind::MitochondrialTargetingSequence,
                overhang_span,
                ..
            } if overhang_span.start_1based() == 21 && overhang_span.end_1based() == 44
        ));
    }
}
