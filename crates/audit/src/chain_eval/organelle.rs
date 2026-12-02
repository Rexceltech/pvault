//! Objective Experimental Mature-PDB N-Terminal Overhang & Eukaryotic KDELR ER-Retention
//! Engine (`pvault_audit::chain_eval::organelle`).
//!
//! Replaces unvalidated amino-acid composition MTS/CTP/GPI classifiers (`NEW-08`) with two
//! orthogonal, objective, falsifiable mechanisms emitting `ORGANELLE_TARGETING_SIGNAL_DETECTED`:
//! 1. **Experimental Mature-PDB N-Terminal Overhang**: When a non-prokaryotic `FullProtein` maps
//!    to an experimental mature PDB chain (`StructureSource::is_experimental()`, `pct_id_1d >= 80%`,
//!    `aligned_pairs >= 40` on primary domains/template or Phase 1 `SecondaryExperimentalRef`, e.g.,
//!    Spinach `FER1` -> `9GYR`/`6HN3`) and carries a `15..=85 aa` unmodeled native N-terminal
//!    presequence upstream of the mature experimental start — strictly excluding synthetic N-terminal
//!    tags/fusions (His6/TEV/SUMO/MBP/GST), already-classified Sec/SPI signal peptides, folded
//!    N-terminal domains (`.pdom` or AFDB `pLDDT >= 70`), and purely cytosolic/nuclear curated
//!    compartment hints — surfaces the exact PDB template ID and N-terminal residue range.
//!    When no qualifying experimental mature-3D reference exists, emits an explicit
//!    `INV-SCI-EXTERNAL-ORACLE-1` `SKIPPED` abstention (`NoExperimental3dReference`).
//! 2. **C-Terminal Mammalian KDELR ER-Retention Signals (Munro & Pelham 1987; Raykhel et al. 2007)**:
//!    Independently of 3D template availability, warns whenever a eukaryotic `Secreted` construct
//!    (`!effective_host.is_ecoli()`: `Mammalian | Insect | Yeast | Unspecified/Auto`) terminates
//!    with one of the 7 experimentally validated mammalian KDELR ligands (`KDEL`, `HDEL`, `RDEL`,
//!    `KEEL`, `QDEL`, `ADEL`, `SDEL`; intentionally narrower than unconstrained `PROSITE PS00014`
//!    to avoid false positives on rare non-ER C-termini such as `SNEL`/`AQEL`, and never firing
//!    under `EColi` or `Cytosolic`/`Membrane`).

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
    BuiltInFusionTagHit, CleavageMatureProfileDto, ConstructCompartmentIntent,
    EffectiveExpressionHost, ExtremeCTagPolicy, FusionTagTerminus,
    scan_terminal_engineering_cassettes_with_policy,
};
use pvault_core::types::{
    ConstructPos1, ConstructSpan1, Residue, StructureSource, canonicalize_polymer_gap_runs,
    decode_predicted_plddt_q,
};
use pvault_query::service::discovery::PrecomputedCluster3d;

/// Minimum experimental PDB projected 1D sequence identity (`80%`) required for mature-PDB
/// N-terminal overhang corroboration (`INV-4`, `AUDIT-KI-06`).
pub(crate) const MIN_EXP_3D_CORROB_PCT_ID: u8 = 80;
/// Minimum experimental PDB aligned residue pairs (`40 aa`) required for overhang corroboration.
pub(crate) const MIN_EXP_3D_CORROB_ALIGNED_PAIRS: usize = 40;
/// Minimum native N-terminal presequence overhang length (`15 aa`) upstream of mature PDB start.
pub(crate) const MIN_MATURE_PDB_NTERM_OVERHANG_AA: usize = 15;
/// Maximum native N-terminal presequence overhang length (`85 aa`) before treating as an unmodeled
/// multi-domain / large IDR region rather than a cleaved presequence.
pub(crate) const MAX_MATURE_PDB_NTERM_OVERHANG_AA: usize = 85;
/// Minimum surviving overhang length (`15 aa`) after cropping to retain a pre-crop detection.
const MIN_SURVIVING_CROPPED_OVERHANG_AA: u16 = 15;

/// Closed 1-byte abstention reason for mature-PDB overhang detection (`INV-SCI-EXTERNAL-ORACLE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OrganelleTargetingAbstention {
    /// No qualifying experimental mature-3D PDB reference (`>= 80%` ID, `>= 40` aligned pairs)
    /// was available to evaluate mature-PDB N-terminal overhang.
    NoExperimental3dReference = 1,
}

const _: () = assert!(core::mem::size_of::<OrganelleTargetingAbstention>() == 1);
const _: () = assert!(core::mem::size_of::<Option<OrganelleTargetingAbstention>>() == 1);

/// Objective experimental mature-PDB N-terminal overhang evaluation outcome.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ExperimentalNTermOverhangOutcome {
    /// Short-circuit chain (`Empty`/`Invalid`/`TooShort`/`ShortPeptide`); emits neither issue nor skip.
    #[default]
    NotApplicable,
    /// Explicit `INV-SCI-EXTERNAL-ORACLE-1` abstention routed into `checks.skipped`.
    Skipped(OrganelleTargetingAbstention),
    /// Qualifying experimental mature-3D reference evaluated; no native N-terminal presequence overhang found.
    NoneDetected,
    /// Objective native N-terminal presequence overhang upstream of an experimental mature PDB chain.
    Detected {
        overhang_span: ConstructSpan1,
        mature_boundary_1based: ConstructPos1,
        template_pct_id: u8,
        template_accession: String,
        has_organelle_hint: bool,
    },
}

impl ExperimentalNTermOverhangOutcome {
    #[must_use]
    fn for_cropped_span(&self, crop_span: ConstructSpan1) -> Self {
        match self {
            Self::Detected {
                overhang_span,
                mature_boundary_1based,
                template_pct_id,
                template_accession,
                has_organelle_hint,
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
                        overhang_span: clamped_span,
                        mature_boundary_1based: ConstructPos1::new(clamped_boundary)
                            .unwrap_or(*mature_boundary_1based),
                        template_pct_id: *template_pct_id,
                        template_accession: template_accession.clone(),
                        has_organelle_hint: *has_organelle_hint,
                    }
                } else {
                    Self::NoneDetected
                }
            }
            other => other.clone(),
        }
    }
}

/// Closed 1-byte niche enum covering the 7 experimentally validated mammalian KDELR
/// endoplasmic-reticulum luminal retention signals (Munro & Pelham 1987; Raykhel et al. 2007,
/// *J. Cell Biol.* 179(6):1193–1204). Intentionally narrower than unconstrained `PROSITE PS00014`
/// (`[KRHQSA]-[DENQ]-E-L>`) to avoid false positives on rare non-ER C-termini (`SNEL`, `AQEL`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ErRetentionSignalKind {
    Kdel = 1,
    Hdel = 2,
    Rdel = 3,
    Keel = 4,
    Qdel = 5,
    Adel = 6,
    Sdel = 7,
}

const _: () = assert!(core::mem::size_of::<ErRetentionSignalKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ErRetentionSignalKind>>() == 1);

impl ErRetentionSignalKind {
    #[inline]
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Kdel => "KDEL",
            Self::Hdel => "HDEL",
            Self::Rdel => "RDEL",
            Self::Keel => "KEEL",
            Self::Qdel => "QDEL",
            Self::Adel => "ADEL",
            Self::Sdel => "SDEL",
        }
    }
}

/// Objective canonical C-terminal KDELR endoplasmic-reticulum luminal retention signal hit
/// (Munro & Pelham 1987; Raykhel et al. 2007).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ErRetentionMotifHit {
    pub(crate) motif_span: ConstructSpan1,
    pub(crate) kind: ErRetentionSignalKind,
}

impl ErRetentionMotifHit {
    #[inline]
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        self.kind.label()
    }
}

/// Closed 1-byte bitflags recording whether a unique chain emitted
/// `AuditSkippedCode::OrganelleTargetingCheckSkipped` on its raw and/or cropped slices, enabling
/// write-only-sink-pure multi-chain roll-up (`INV-AUDIT-WRITEONLY-SINK-1`,
/// `INV-W3C-HYGIENE-TOTALITY-3`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct OrganelleSkipFlags(u8);

const _: () = assert!(core::mem::size_of::<OrganelleSkipFlags>() == 1);

impl OrganelleSkipFlags {
    const RAW: u8 = 0x01;
    const CROPPED: u8 = 0x02;

    pub(crate) const NONE: Self = Self(0);

    #[inline]
    #[must_use]
    pub(crate) const fn from_slices(raw_skipped: bool, cropped_skipped: bool) -> Self {
        let mut bits = 0u8;
        if raw_skipped {
            bits |= Self::RAW;
        }
        if cropped_skipped {
            bits |= Self::CROPPED;
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn raw_skipped(self) -> bool {
        (self.0 & Self::RAW) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cropped_skipped(self) -> bool {
        (self.0 & Self::CROPPED) != 0
    }
}

/// Orthogonal two-channel organelle targeting & ER-retention audit result (`NEW-08`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct OrganelleTargetingAudit {
    pub(crate) pdb_n_overhang: ExperimentalNTermOverhangOutcome,
    pub(crate) er_retention: Option<ErRetentionMotifHit>,
}

impl OrganelleTargetingAudit {
    /// Returns `true` iff this slice emits `AuditSkippedCode::OrganelleTargetingCheckSkipped`
    /// (`NoExperimental3dReference` and no KDELR ER-retention warning).
    #[inline]
    #[must_use]
    pub(crate) const fn emits_no_experimental_ref_skip(&self) -> bool {
        matches!(
            self.pdb_n_overhang,
            ExperimentalNTermOverhangOutcome::Skipped(
                OrganelleTargetingAbstention::NoExperimental3dReference
            )
        ) && self.er_retention.is_none()
    }
    /// Projects a raw-chain organelle audit onto a `CroppedCore` (`post_crop`) span:
    /// - Excised N-terminal overhangs resolve to `NoneDetected`.
    /// - C-terminal KDELR ER-retention signals are re-evaluated on the cropped slice's exact
    ///   C-terminus so cropping off a retention tetrapeptide resolves the warning (and exposing a
    ///   new C-terminal KDELR ligand triggers it).
    #[must_use]
    pub(crate) fn for_cropped_span(
        &self,
        expressed_residues: &[Residue],
        crop_span: ConstructSpan1,
        intent: ConstructCompartmentIntent,
        effective_host: EffectiveExpressionHost,
    ) -> Self {
        let s0 =
            usize::from(crop_span.start_1based().saturating_sub(1)).min(expressed_residues.len());
        let e0 = usize::from(crop_span.end_1based()).min(expressed_residues.len());
        let er_retention = if e0 > s0 {
            detect_c_terminal_er_retention_motif(
                &expressed_residues[s0..e0],
                s0,
                intent,
                effective_host,
            )
        } else {
            None
        };
        Self {
            pdb_n_overhang: self.pdb_n_overhang.for_cropped_span(crop_span),
            er_retention,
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
    pub(crate) effective_host: EffectiveExpressionHost,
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

/// Extracted gap-exact experimental PDB N-terminal boundary candidate in expressed 0-based coords.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpDomainBoundarySummary {
    min_q0: usize,
    pct_id_1d: u8,
    aligned_pairs: usize,
    net_n_end0: usize,
    template_accession: String,
}

/// Detects one of the 7 experimentally validated mammalian C-terminal KDELR ER-retention signals
/// (`KDEL`, `HDEL`, `RDEL`, `KEEL`, `QDEL`, `ADEL`, `SDEL`; Munro & Pelham 1987; Raykhel et al.
/// 2007) strictly under eukaryotic `Secreted` intent
/// (`intent == Secreted && !effective_host.is_ecoli()`).
#[must_use]
pub(crate) fn detect_c_terminal_er_retention_motif(
    slice_residues: &[Residue],
    slice_start0: usize,
    intent: ConstructCompartmentIntent,
    effective_host: EffectiveExpressionHost,
) -> Option<ErRetentionMotifHit> {
    if intent != ConstructCompartmentIntent::Secreted || effective_host.is_ecoli() {
        return None;
    }
    let len = slice_residues.len();
    if len < 4 {
        return None;
    }
    let tail = &slice_residues[(len - 4)..];
    let kind = match tail {
        [Residue::K, Residue::D, Residue::E, Residue::L] => ErRetentionSignalKind::Kdel,
        [Residue::H, Residue::D, Residue::E, Residue::L] => ErRetentionSignalKind::Hdel,
        [Residue::R, Residue::D, Residue::E, Residue::L] => ErRetentionSignalKind::Rdel,
        [Residue::K, Residue::E, Residue::E, Residue::L] => ErRetentionSignalKind::Keel,
        [Residue::Q, Residue::D, Residue::E, Residue::L] => ErRetentionSignalKind::Qdel,
        [Residue::A, Residue::D, Residue::E, Residue::L] => ErRetentionSignalKind::Adel,
        [Residue::S, Residue::D, Residue::E, Residue::L] => ErRetentionSignalKind::Sdel,
        _ => return None,
    };
    let s1 = u16::try_from(slice_start0.checked_add(len - 4)?.checked_add(1)?).ok()?;
    let e1 = u16::try_from(slice_start0.checked_add(len)?).ok()?;
    let motif_span = ConstructSpan1::from_raw_1based(s1, e1)?;
    Some(ErRetentionMotifHit { motif_span, kind })
}

/// Computes exact `(pre_internal_gaps, post_internal_gaps)` from canonicalized template `gap_runs`
/// using exact `PolymerGapRun::atom_idx` semantics (`gap.atom_idx` is the 0-based atom index
/// immediately FOLLOWING the missing-density break, `INV-4`).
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
    let ((min_q0, first_mapped_atom_idx), (_, last_mapped_atom_idx)) = (first_pair?, last_pair?);
    let (pre_internal_gaps, _) = compute_pre_post_internal_template_gaps(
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
    let template_accession = template
        .resolved_3d
        .primary_accession
        .clone()
        .unwrap_or_default();

    Some(ExpDomainBoundarySummary {
        min_q0,
        pct_id_1d,
        aligned_pairs,
        net_n_end0,
        template_accession,
    })
}

fn collect_qualifying_experimental_boundaries(
    inp: &OrganelleEvalInput<'_>,
) -> Vec<ExpDomainBoundarySummary> {
    let mut out = Vec::new();
    let offset0 = inp.frame.cargo_offset0();
    if !inp.structural_model.domains.is_empty() {
        for dom in &inp.structural_model.domains {
            let pairs = (0..dom.residue_map.domain_len()).filter_map(|local_q0| {
                let atom_idx = dom.projection.construct_to_atom_usize(local_q0)?;
                let exp_q0 = dom.residue_map.local_to_construct0(local_q0)?;
                Some((exp_q0, atom_idx))
            });
            if let Some(summary) = summarize_experimental_template_mapping(
                dom.template.as_ref(),
                inp.expressed_residues,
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
            summarize_experimental_template_mapping(tpl, inp.expressed_residues, pairs)
        {
            out.push(summary);
        }
    }

    // AUDIT-KI-06: When primary 3D resolution selected a non-experimental template (e.g. AFDB)
    // and Stage-2 resolved a qualifying secondary mature experimental PDB (>= 80% id, >= 40 aa),
    // evaluate mature-PDB N-terminal overhang against that experimental reference.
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
    if !inp.structural_model.domains.is_empty() {
        let mut high_plddt = 0usize;
        for q_exp in overhang_s0..overhang_e0 {
            let covered = inp.structural_model.domains.iter().any(|dom| {
                let PerResidue3dQuality::PredictedPlddt(plddt_slice) = dom.template.quality_track()
                else {
                    return false;
                };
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

fn evaluate_experimental_n_term_overhang(
    inp: &OrganelleEvalInput<'_>,
) -> ExperimentalNTermOverhangOutcome {
    let (n_start0, c_end0) = resolve_biological_core_bounds(
        inp.expressed_residues,
        inp.cleavage_profile,
        inp.builtin_fusion,
        inp.frame,
    );
    let summaries = collect_qualifying_experimental_boundaries(inp);
    if summaries.is_empty() {
        return ExperimentalNTermOverhangOutcome::Skipped(
            OrganelleTargetingAbstention::NoExperimental3dReference,
        );
    }
    if is_prokaryotic_context(
        inp.biology.topology,
        inp.biology.compartment_flags,
        inp.taxonomic_kingdom,
    ) || inp.biology.compartment_flags.is_pure_cytosolic_or_nuclear()
    {
        return ExperimentalNTermOverhangOutcome::NoneDetected;
    }

    let Some(n_dom) = select_n_most_boundary(&summaries) else {
        return ExperimentalNTermOverhangOutcome::NoneDetected;
    };
    let net_n_end0 = n_dom.net_n_end0.min(c_end0);

    // Exclude already-classified Sec/SPI signal peptides, while preserving long transit
    // presequences (e.g., Spinach FER1 -> 9GYR where mature start lies >= 15 aa past a weak
    // predicted SP cut with no canonical expression leader).
    let long_presequence_past_predicted_sp = match inp.biology.signal_peptide {
        super::biology::ResolvedSignalPeptide::Absent => false,
        super::biology::ResolvedSignalPeptide::Active {
            cleavage_pos: sp_pos,
        } if pvault_core::biophysics::detect_canonical_expression_leader_with_core(
            inp.expressed_residues,
        )
        .is_none()
            && net_n_end0
                >= usize::from(sp_pos.get()).saturating_add(MIN_MATURE_PDB_NTERM_OVERHANG_AA) =>
        {
            true
        }
        super::biology::ResolvedSignalPeptide::Active { .. } => {
            return ExperimentalNTermOverhangOutcome::NoneDetected;
        }
    };

    let n_eval_start0 = if long_presequence_past_predicted_sp
        && inp.cleavage_profile.n_cleavage_mechanism
            == pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase
    {
        0
    } else {
        n_start0
    };
    let overhang_len = net_n_end0.saturating_sub(n_eval_start0);
    if !(MIN_MATURE_PDB_NTERM_OVERHANG_AA..=MAX_MATURE_PDB_NTERM_OVERHANG_AA)
        .contains(&overhang_len)
        || is_overhang_covered_by_folded_domain(n_eval_start0, net_n_end0, inp)
    {
        return ExperimentalNTermOverhangOutcome::NoneDetected;
    }

    let (Ok(s1), Ok(e1)) = (
        u16::try_from(n_eval_start0.saturating_add(1)),
        u16::try_from(net_n_end0),
    ) else {
        return ExperimentalNTermOverhangOutcome::NoneDetected;
    };
    let (Some(overhang_span), Some(mature_boundary_1based)) = (
        ConstructSpan1::from_raw_1based(s1, e1),
        ConstructPos1::try_from_usize(net_n_end0.saturating_add(1)),
    ) else {
        return ExperimentalNTermOverhangOutcome::NoneDetected;
    };
    ExperimentalNTermOverhangOutcome::Detected {
        overhang_span,
        mature_boundary_1based,
        template_pct_id: n_dom.pct_id_1d,
        template_accession: n_dom.template_accession.clone(),
        has_organelle_hint: inp.biology.compartment_flags.has_explicit_organelle_hint(),
    }
}

/// Evaluates objective experimental mature-PDB N-terminal overhang reporting (with explicit
/// `INV-SCI-EXTERNAL-ORACLE-1` `SKIPPED` abstention when no experimental PDB reference exists)
/// and eukaryotic `Secreted` C-terminal Raykhel (2007) KDELR ER-retention signal detection
/// (`NEW-08`).
#[must_use]
pub(crate) fn evaluate_corroborated_organelle_targeting(
    inp: &OrganelleEvalInput<'_>,
) -> OrganelleTargetingAudit {
    if !inp.chain_kind.is_full_protein() || inp.expressed_residues.is_empty() {
        return OrganelleTargetingAudit::default();
    }
    let er_retention = detect_c_terminal_er_retention_motif(
        inp.expressed_residues,
        0,
        inp.intent,
        inp.effective_host,
    );
    let pdb_n_overhang = evaluate_experimental_n_term_overhang(inp);
    OrganelleTargetingAudit {
        pdb_n_overhang,
        er_retention,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_res(seq: &str) -> Vec<Residue> {
        seq.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn raykhel_kdelr_signals_fire_strictly_under_eukaryotic_secreted_intent_at_exact_c_terminus() {
        let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ";
        let validated = [
            ("KDEL", ErRetentionSignalKind::Kdel),
            ("HDEL", ErRetentionSignalKind::Hdel),
            ("RDEL", ErRetentionSignalKind::Rdel),
            ("KEEL", ErRetentionSignalKind::Keel),
            ("QDEL", ErRetentionSignalKind::Qdel),
            ("ADEL", ErRetentionSignalKind::Adel),
            ("SDEL", ErRetentionSignalKind::Sdel),
        ];
        let with_kdel = parse_res(&format!("{base}KDEL"));
        let non_terminal = parse_res(&format!("{base}KDELG"));
        let plain = parse_res(base);

        for host in [
            EffectiveExpressionHost::Mammalian,
            EffectiveExpressionHost::Insect,
            EffectiveExpressionHost::Yeast,
            EffectiveExpressionHost::Unspecified,
        ] {
            for (tetrapeptide, expected_kind) in validated {
                let seq = parse_res(&format!("{base}{tetrapeptide}"));
                let hit = detect_c_terminal_er_retention_motif(
                    &seq,
                    0,
                    ConstructCompartmentIntent::Secreted,
                    host,
                )
                .unwrap_or_else(|| {
                    panic!("{tetrapeptide} under eukaryotic Secreted ({host:?}) must trigger")
                });
                assert_eq!(hit.kind, expected_kind);
                assert_eq!(hit.label(), tetrapeptide);
                assert_eq!(
                    (hit.motif_span.start_1based(), hit.motif_span.end_1based()),
                    (34, 37)
                );
            }
        }

        // Reject unvalidated PS00014 tails (SNEL, AQEL) and non-KDELR KDEA even under Mammalian Secreted.
        for rejected in ["SNEL", "AQEL", "KDEA"] {
            let seq = parse_res(&format!("{base}{rejected}"));
            assert_eq!(
                detect_c_terminal_er_retention_motif(
                    &seq,
                    0,
                    ConstructCompartmentIntent::Secreted,
                    EffectiveExpressionHost::Mammalian,
                ),
                None,
                "{rejected} must NOT trigger Raykhel (2007) KDELR warning"
            );
        }

        // Never fires under E. coli, Cytosolic, Membrane, non-terminal KDELG, or absent motif.
        assert_eq!(
            detect_c_terminal_er_retention_motif(
                &with_kdel,
                0,
                ConstructCompartmentIntent::Secreted,
                EffectiveExpressionHost::EColi,
            ),
            None
        );
        assert_eq!(
            detect_c_terminal_er_retention_motif(
                &with_kdel,
                0,
                ConstructCompartmentIntent::Cytosolic,
                EffectiveExpressionHost::Mammalian,
            ),
            None
        );
        assert_eq!(
            detect_c_terminal_er_retention_motif(
                &with_kdel,
                0,
                ConstructCompartmentIntent::Membrane,
                EffectiveExpressionHost::Mammalian,
            ),
            None
        );
        assert_eq!(
            detect_c_terminal_er_retention_motif(
                &non_terminal,
                0,
                ConstructCompartmentIntent::Secreted,
                EffectiveExpressionHost::Mammalian,
            ),
            None
        );
        assert_eq!(
            detect_c_terminal_er_retention_motif(
                &plain,
                0,
                ConstructCompartmentIntent::Secreted,
                EffectiveExpressionHost::Mammalian,
            ),
            None
        );
    }

    #[test]
    fn polymer_gap_run_atom_idx_boundary_semantics_are_exact() {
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
        let (pre, post) = compute_pre_post_internal_template_gaps(&gaps, 60, 5, 50);
        assert_eq!(pre, 4);
        assert_eq!(post, 7);
    }

    #[test]
    fn cropped_span_projection_resolves_excised_overhang_and_kdel() {
        let seq = parse_res("MLSRAVCGTSRQLAPVLGYLGSRQKHSLPDLPYDYGALEPHINAQIMQLHHSKHHKDEL");
        let audit = OrganelleTargetingAudit {
            pdb_n_overhang: ExperimentalNTermOverhangOutcome::Detected {
                overhang_span: ConstructSpan1::from_raw_1based(1, 24).expect("span"),
                mature_boundary_1based: ConstructPos1::new(25).expect("pos"),
                template_pct_id: 98,
                template_accession: "1LUV_A".to_owned(),
                has_organelle_hint: true,
            },
            er_retention: Some(ErRetentionMotifHit {
                motif_span: ConstructSpan1::from_raw_1based(56, 59).expect("kdel"),
                kind: ErRetentionSignalKind::Kdel,
            }),
        };
        // Cropping both N-overhang and C-terminal KDEL resolves both.
        let cropped_both = audit.for_cropped_span(
            &seq,
            ConstructSpan1::from_raw_1based(25, 55).expect("core"),
            ConstructCompartmentIntent::Secreted,
            EffectiveExpressionHost::Mammalian,
        );
        assert_eq!(
            cropped_both.pdb_n_overhang,
            ExperimentalNTermOverhangOutcome::NoneDetected
        );
        assert_eq!(cropped_both.er_retention, None);

        // Retaining N-overhang and KDEL preserves both.
        let retained = audit.for_cropped_span(
            &seq,
            ConstructSpan1::from_raw_1based(1, 59).expect("full"),
            ConstructCompartmentIntent::Secreted,
            EffectiveExpressionHost::Mammalian,
        );
        assert!(matches!(
            retained.pdb_n_overhang,
            ExperimentalNTermOverhangOutcome::Detected { .. }
        ));
        assert!(retained.er_retention.is_some());
    }

    #[test]
    fn multi_domain_tie_breaking_is_permutation_invariant() {
        let a = ExpDomainBoundarySummary {
            min_q0: 24,
            pct_id_1d: 95,
            aligned_pairs: 120,
            net_n_end0: 24,
            template_accession: "1AAA_A".to_owned(),
        };
        let b = ExpDomainBoundarySummary {
            template_accession: "1BBB_A".to_owned(),
            ..a.clone()
        };
        assert_eq!(
            select_n_most_boundary(&[a.clone(), b.clone()]).map(|s| s.template_accession.as_str()),
            Some("1AAA_A")
        );
        assert_eq!(
            select_n_most_boundary(&[b, a]).map(|s| s.template_accession.as_str()),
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
            effective_host: EffectiveExpressionHost::EColi,
            biology: ChainBiologyClass {
                topology: ChainTopologyClass::Globular,
                signal_peptide: super::super::biology::ResolvedSignalPeptide::Absent,
                ig_class: super::super::biology::IgBiologyClass::None,
                compartment_flags: CompartmentHintFlags::NONE,
                complexity: super::super::biology::SequenceComplexityClass::Normal,
                authoritative_kingdom: TaxonomicKingdom::Unknown,
                taxonomic_kingdom: TaxonomicKingdom::Unknown,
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
        assert!(!is_overhang_covered_by_folded_domain(0, 24, &inp_sentinel));

        let folded_track = make_synthetic_afdb_track(&res, vec![85u8; n]);
        let inp_folded = make_test_eval_input(
            &res,
            &cleavage,
            frame,
            &empty_model,
            Some(&folded_track),
            None,
        );
        assert!(is_overhang_covered_by_folded_domain(0, 24, &inp_folded));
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
            max_sap_8a: 0.0,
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
    fn mature_pdb_9gyr_overhang_reports_template_id_and_suppresses_cytosolic_nuclear() {
        let fusion_prefix = "MGSSHHHHHHSSGLVPRGSH";
        let preseq = "MAATTALSTMVSTTSAFTSGAKATLPSSSL";
        let mature_core = "KHSLPDLPYDYGALEPHINAQIMQLHHSKHHAAYVNNLNVTEEKYQEALAKGDVTAQIALQPALK";
        let expressed = parse_res(&format!("{fusion_prefix}{preseq}{mature_core}"));
        let cargo = parse_res(&format!("{preseq}{mature_core}"));
        let (pre_len, cargo_len) = (preseq.len(), cargo.len());
        let fusion_hit = make_test_sumo_fusion(fusion_prefix.len(), expressed.len());
        let frame = CargoToExpressedFrame::from_fusion(Some(fusion_hit), expressed.len());
        let cleavage = CleavageMatureProfileDto::default();
        let (n_dom_res, c_dom_res) = (&cargo[..pre_len], &cargo[pre_len..]);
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

        let n_afdb_dis = std::sync::Arc::new(make_synthetic_p3d(
            n_dom_res,
            StructureSource::AfdbSwissProt,
            "AF-NDOM-DIS",
            vec![40u8; n_dom_res.len()],
        ));
        let mut model_dis = ChainStructuralModel {
            primary_template: Some(std::sync::Arc::clone(&c_afdb)),
            domains: vec![
                make_test_projected_domain(&cargo, n_afdb_dis, 0, pre_len),
                make_test_projected_domain(
                    &cargo,
                    std::sync::Arc::clone(&c_afdb),
                    pre_len,
                    cargo_len,
                ),
            ],
            ..ChainStructuralModel::default()
        };
        model_dis.rebase_construct_positions(frame.cargo_offset0(), expressed.len());

        let mut inp = make_test_eval_input(
            &expressed,
            &cleavage,
            frame,
            &model_dis,
            None,
            Some(&sec_ref),
        );
        inp.builtin_fusion = Some(fusion_hit);
        let res = evaluate_corroborated_organelle_targeting(&inp);
        assert!(matches!(
            res.pdb_n_overhang,
            ExperimentalNTermOverhangOutcome::Detected {
                overhang_span,
                ref template_accession,
                has_organelle_hint: false,
                ..
            } if overhang_span.start_1based() == 21
                && overhang_span.end_1based() == 50
                && template_accession == "9GYR_A"
        ));

        // Curated pure Cytoplasm / Nucleus suppresses natural disordered N-terminus.
        inp.biology.compartment_flags =
            CompartmentHintFlags::from_hint_strings(&["Cytoplasm".to_owned()]);
        assert_eq!(
            evaluate_corroborated_organelle_targeting(&inp).pdb_n_overhang,
            ExperimentalNTermOverhangOutcome::NoneDetected
        );

        // Curated Chloroplast sets has_organelle_hint = true.
        inp.biology.compartment_flags =
            CompartmentHintFlags::from_hint_strings(&["Chloroplast".to_owned()]);
        assert!(matches!(
            evaluate_corroborated_organelle_targeting(&inp).pdb_n_overhang,
            ExperimentalNTermOverhangOutcome::Detected {
                has_organelle_hint: true,
                ..
            }
        ));
    }
}
