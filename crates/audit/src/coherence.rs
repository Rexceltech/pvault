//! Pure, Zero-I/O End-to-End Coherence Oracle (`pvault_audit::coherence`).
//!
//! Audits a finalized [`ConstructAuditReportDto`] against 17 end-to-end biological, cross-chain,
//! variant/crop, orphan/DMS exclusivity, buffer SSOT parity, and wire-contract invariants without
//! mutating state or performing I/O (`INV-W4-7`, `INV-COH-41-ORPHAN-CLUSTER-DMS-EXCLUSIVITY-1`,
//! `INV-W3B-BUFFER-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`).

use crate::diagnostics::{AuditIssueCode, AuditPassCode, AuditSkippedCode, canonical_f32_bits};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainViabilityDto, ConstructAuditReportDto,
    ConstructDomainSource, DiagnosticAction, DiagnosticActionKind, SharedPdbAssemblyDto,
    SynthesizedConstructVariantDto, SynthesizedVariantKind,
};
use crate::multimer::{ChainConflictCompartment, classify_chain_conflict_compartment};
use pvault_core::biophysics::{
    BufferZoneVerdict, ConstructCompartmentIntent, ConstructPreFlightStatus,
    classify_buffer_zone_ph74,
};
use pvault_core::epistasis::{
    BatchRankingMode, BatchVariantStatus, FitnessScope, FitnessSource, MutationalEffectClass,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};
use std::collections::HashSet;

use CoherenceViolationKind as K;

const VERIFIED_COCOMPLEX_MIN_PCT_ID: u8 = 80;
const TREVINO_GUARD_MEAN_SAP_THRESHOLD: f32 = 0.65;

/// Closed 1-byte classifier of end-to-end coherence invariants (`size_of == 1`, `Option == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoherenceViolationKind {
    CompartmentConflictErrorWithVerifiedCoComplex = 2,
    SynthesizedVariantInducesIsoelectricCrash = 5,
    StripSignalExceedsCleavagePos = 9,
    CropBisectsIntactDomain = 10,
    CropLeavesAllIdr = 11,
    SerpVariantIgnoresTrevinoGuard = 12,
    CropSpanFrameAccountingMismatch = 14,
    CysScrubbedMutatesProtectedHingeCys = 32,
    AllParentMutationsUnscoredZeroDeltaE = 35,
    BatchWtMpnnNotZero = 36,
    ReportStatusCountMismatch = 37,
    InvalidCoordinateSpan = 38,
    MultimerStoichiometryOrBufferInconsistent = 39,
    PostCropParityViolation = 40,
    OrphanClusterDmsExclusivity = 41,
    BufferAuditDiagnosticParity = 42,
    ComplexBufferPassContradictsPh74Crash = 43,
}

const _: () = assert!(core::mem::size_of::<CoherenceViolationKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CoherenceViolationKind>>() == 1);

/// Concrete cross-diagnostic contradiction detected by [`check_report_coherence`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoherenceViolation {
    pub kind: CoherenceViolationKind,
    pub chain_id: Option<u32>,
    pub detail: String,
}

#[derive(Default)]
struct Out(Vec<CoherenceViolation>);

impl Out {
    #[inline]
    fn c(&mut self, kind: K, cid: u32, detail: String) {
        self.0.push(CoherenceViolation {
            kind,
            chain_id: Some(cid),
            detail,
        });
    }

    #[inline]
    fn r(&mut self, kind: K, detail: String) {
        self.0.push(CoherenceViolation {
            kind,
            chain_id: None,
            detail,
        });
    }
}

/// Audits `report` against all 17 end-to-end coherence invariants in a pure, zero-I/O pass.
#[must_use]
pub fn check_report_coherence(report: &ConstructAuditReportDto) -> Vec<CoherenceViolation> {
    let mut out = Out::default();
    check_compartment_conflict_with_verified_co_complex(report, &mut out);
    check_synthesized_variant_induces_isoelectric_crash(report, &mut out);
    check_strip_signal_exceeds_cleavage_pos(report, &mut out);
    check_crop_bisects_intact_domain(report, &mut out);
    check_crop_leaves_all_idr(report, &mut out);
    check_serp_variant_ignores_trevino_guard(report, &mut out);
    check_crop_span_frame_accounting(report, &mut out);
    check_cys_scrubbed_mutates_protected_hinge_cys(report, &mut out);
    check_fitness_unscored_and_batch_wt_zero(report, &mut out);
    check_report_status_and_counts(report, &mut out);
    check_valid_coordinate_spans(report, &mut out);
    check_multimer_stoichiometry_and_buffer(report, &mut out);
    check_post_crop_parity(report, &mut out);
    check_orphan_cluster_and_dms_exclusivity(report, &mut out);
    check_buffer_audit_diagnostic_parity(report, &mut out);
    check_complex_buffer_pass_non_contradiction(report, &mut out);
    out.0
}

#[inline]
fn has_ci(h: &str, n_lower: &str) -> bool {
    let (hb, nb) = (h.as_bytes(), n_lower.as_bytes());
    !nb.is_empty()
        && hb.len() >= nb.len()
        && hb.windows(nb.len()).any(|w| w.eq_ignore_ascii_case(nb))
}

#[inline]
fn sp_pos(ch: &ChainViabilityDto) -> Option<ConstructPos1> {
    ch.signal_peptide_cleavage_pos.or_else(|| {
        ch.soluble_core_crop
            .as_ref()
            .and_then(|c| c.signal_peptide_cleavage_pos)
    })
}

#[inline]
fn max_pos(seq_len: usize) -> u16 {
    u16::try_from(seq_len.min(usize::from(u16::MAX))).unwrap_or(u16::MAX)
}

#[inline]
fn is_inc<T: Ord>(s: &[T]) -> bool {
    s.windows(2).all(|w| w[0] < w[1])
}

fn has_intra_and_extra<'a>(chains: impl Iterator<Item = &'a ChainViabilityDto>) -> bool {
    let (mut intra, mut extra) = (false, false);
    for ch in chains {
        match classify_chain_conflict_compartment(ch) {
            ChainConflictCompartment::PureIntracellular => intra = true,
            ChainConflictCompartment::PureExtracellular => extra = true,
            ChainConflictCompartment::Abstain => {}
        }
    }
    intra && extra
}

fn assembly_bridges_conflict(
    report: &ConstructAuditReportDto,
    diag: &AuditIssueDto,
    asm: &SharedPdbAssemblyDto,
    has_pair: bool,
) -> bool {
    let mut verified = HashSet::new();
    for m in &asm.subunit_mappings {
        if m.pct_id_1d >= VERIFIED_COCOMPLEX_MIN_PCT_ID
            && (diag.chain_ids.is_empty() || diag.chain_ids.contains(&m.query_chain_id))
        {
            verified.insert(m.query_chain_id);
        }
    }
    verified.len() >= 2
        && (!has_pair
            || has_intra_and_extra(verified.iter().filter_map(|&cid| report.resolve_chain(cid))))
}

/// Rule 2: `MULTIMER_COMPARTMENT_CONFLICT` (`Error`) vs verified bridging PDB co-complex.
fn check_compartment_conflict_with_verified_co_complex(
    report: &ConstructAuditReportDto,
    out: &mut Out,
) {
    let has_pair = has_intra_and_extra(
        report
            .chains
            .iter()
            .map(|c| report.resolve_chain(c.chain_id).unwrap_or(c)),
    );
    for d in &report.issues {
        if d.code == AuditIssueCode::MultimerCompartmentConflict
            && d.severity == AuditIssueSeverity::Error
            && let Some(asm) = report
                .shared_pdb_assemblies
                .iter()
                .find(|a| assembly_bridges_conflict(report, d, a, has_pair))
        {
            out.r(
                K::CompartmentConflictErrorWithVerifiedCoComplex,
                format!("Conflict vs PDB '{}'", asm.pdb_id),
            );
        }
    }
}

/// Rule 5: Mutagenic variants must not induce `IsoelectricCrash` from a safe baseline.
fn check_synthesized_variant_induces_isoelectric_crash(
    report: &ConstructAuditReportDto,
    out: &mut Out,
) {
    for ch in &report.chains {
        let base = ch
            .recommended_variants
            .iter()
            .find(|v| v.variant_id == SynthesizedVariantKind::WtCroppedCore)
            .map(|wt| classify_buffer_zone_ph74(wt.isoelectric_point))
            .or_else(|| {
                ch.cropped_buffer_audit
                    .or(ch.buffer_audit)
                    .map(|b| b.buffer_zone_verdict())
            });
        if !base.is_some_and(|b| b != BufferZoneVerdict::IsoelectricCrash) {
            continue;
        }
        for v in &ch.recommended_variants {
            if v.variant_id != SynthesizedVariantKind::WtCroppedCore
                && classify_buffer_zone_ph74(v.isoelectric_point)
                    == BufferZoneVerdict::IsoelectricCrash
            {
                let msg = format!(
                    "Chain #{} '{}' induces IsoelectricCrash",
                    ch.chain_id,
                    v.variant_id.as_str()
                );
                out.c(
                    K::SynthesizedVariantInducesIsoelectricCrash,
                    ch.chain_id,
                    msg,
                );
            }
        }
    }
}

/// Rule 9: `strip_signal` payload start must not exceed `signal_peptide_cleavage_pos + 1`.
fn check_strip_signal_exceeds_cleavage_pos(report: &ConstructAuditReportDto, out: &mut Out) {
    for d in &report.issues {
        if !matches!(
            d.code,
            AuditIssueCode::MisorderedTagBeforeSignalPeptide
                | AuditIssueCode::SignalPeptideInCytosolic
        ) {
            continue;
        }
        if let Some(DiagnosticAction::StripSignal(span)) = d.parsed_action()
            && let Some(cid) = d.chain_id
            && let Some(sp) = report.resolve_chain(cid).and_then(sp_pos)
            && span.start_1based() > sp.get().saturating_add(1)
        {
            out.c(
                K::StripSignalExceedsCleavagePos,
                cid,
                format!(
                    "Chain #{cid} strip_signal '{}:{}' > SP+1",
                    span.start_1based(),
                    span.end_1based()
                ),
            );
        }
    }
}

/// Rule 10: `crop_applied == true` must not bisect an intact domain by `>= 20 aa`.
/// Delegates to the single-authority `pvault-core` predicate (`INV-AUDIT-ADT-TRUST-1`).
fn check_crop_bisects_intact_domain(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(crop) = ch.soluble_core_crop.as_ref().filter(|c| c.crop_applied) else {
            continue;
        };
        let Some(rec) = crop.recommended_span else {
            continue;
        };
        let sp_end = sp_pos(ch).map_or(0, ConstructPos1::get);
        for dom in &ch.domains {
            let whole = dom.source == ConstructDomainSource::PfamPdom
                && dom.span.start_1based() == 1
                && usize::from(dom.span.end_1based()) >= ch.seq_len;
            if pvault_core::biophysics::domain_span_bisected_by_crop_with_topology(
                rec,
                dom.span,
                whole,
                sp_end,
                &crop.topology_spans,
            ) {
                out.c(
                    K::CropBisectsIntactDomain,
                    ch.chain_id,
                    format!("Chain #{} crop bisects '{}'", ch.chain_id, dom.label),
                );
            }
        }
    }
}

/// Rule 11: `crop_applied == true` must not crop a 100%-IDR chain leaving zero folded core.
fn check_crop_leaves_all_idr(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some()
            || ch.seq_len == 0
            || usize::from(ch.longest_idr) < ch.seq_len
        {
            continue;
        }
        let Some(crop) = ch.soluble_core_crop.as_ref().filter(|c| c.crop_applied) else {
            continue;
        };
        let Some(rec) = crop.recommended_span else {
            continue;
        };
        let idr = crop.contiguous_idr_union_spans();
        let cov: u16 = idr
            .iter()
            .filter_map(|sp| {
                let (s, e) = (
                    rec.start_1based().max(sp.start_1based()),
                    rec.end_1based().min(sp.end_1based()),
                );
                (s <= e).then(|| e - s + 1)
            })
            .fold(0u16, u16::saturating_add);
        if idr.is_empty() || cov >= rec.len_u16() {
            out.c(
                K::CropLeavesAllIdr,
                ch.chain_id,
                format!("Chain #{} crop leaves 100% IDR", ch.chain_id),
            );
        }
    }
}

fn parse_serp_sub(token: &str) -> Option<(Residue, ConstructPos1, Residue)> {
    let b = token.trim().as_bytes();
    let p: u16 = core::str::from_utf8(b.get(1..b.len().checked_sub(1)?)?)
        .ok()?
        .parse()
        .ok()?;
    Some((
        Residue::from_ascii(*b.first()?)?,
        ConstructPos1::new(p)?,
        Residue::from_ascii(*b.last()?)?,
    ))
}

#[inline]
const fn is_trevino_forbidden(wt: Residue, alt: Residue) -> bool {
    matches!(wt, Residue::E) || (matches!(wt, Residue::K | Residue::Q) && matches!(alt, Residue::A))
}

fn check_serp_patch(
    cid: u32,
    v: &SynthesizedConstructVariantDto,
    p: &pvault_3d::SerpPatchDto,
    out: &mut Out,
) {
    let bad = |m: &crate::dto::VariantMutationDto| {
        p.span.contains(m.expressed_pos) && is_trevino_forbidden(m.wt, m.alt)
    };
    let mut err: Option<String> = None;
    if p.mean_sap_8a.is_finite() && p.mean_sap_8a >= TREVINO_GUARD_MEAN_SAP_THRESHOLD {
        if !p.trevino_solubility_guarded {
            err = Some(format!("Chain #{cid} hydrophobic SERp lacks guard"));
        } else if let Some(m) = v.mutations_applied.iter().find(|m| bad(m)) {
            err = Some(format!("Chain #{cid} serp applied forbidden '{m}'"));
        } else if let Some(tok) = p.suggested_substitutions.iter().find(|t| {
            parse_serp_sub(t)
                .is_some_and(|(w, pos, a)| p.span.contains(pos) && is_trevino_forbidden(w, a))
        }) {
            err = Some(format!("Chain #{cid} SERp suggests forbidden '{tok}'"));
        }
    } else if p.trevino_solubility_guarded
        && let Some(m) = v.mutations_applied.iter().find(|m| {
            bad(m)
                && !p
                    .suggested_substitutions
                    .iter()
                    .any(|t| parse_serp_sub(t) == Some((m.wt, m.expressed_pos, m.alt)))
        })
    {
        err = Some(format!("Chain #{cid} serp unauthorized '{m}'"));
    }
    if let Some(msg) = err {
        out.c(K::SerpVariantIgnoresTrevinoGuard, cid, msg);
    }
}

/// Rule 12: `serp_crystallography` variants must obey the two-regime Trevino–Derewenda guard.
fn check_serp_variant_ignores_trevino_guard(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(patches) = ch
            .construct_rescue
            .as_ref()
            .map(|r| r.serp_patches.as_slice())
            .filter(|p| !p.is_empty())
        else {
            continue;
        };
        for v in ch
            .recommended_variants
            .iter()
            .filter(|v| v.variant_id == SynthesizedVariantKind::SerpCrystallography)
        {
            let eff = v.mature_span.unwrap_or(v.crop_span);
            let mut active: Vec<_> = patches
                .iter()
                .filter(|p| {
                    v.mutations_applied
                        .iter()
                        .any(|m| p.span.contains(m.expressed_pos))
                })
                .collect();
            if active.is_empty() {
                active = patches
                    .iter()
                    .filter(|p| {
                        p.span.start_1based() >= eff.start_1based()
                            && p.span.end_1based() <= eff.end_1based()
                    })
                    .collect();
            }
            if active.is_empty() {
                for p in patches {
                    check_serp_patch(ch.chain_id, v, p, out);
                }
            } else {
                for p in active {
                    check_serp_patch(ch.chain_id, v, p, out);
                }
            }
        }
    }
}

/// Rule 14 (`COH-CROP-FRAME-2`): Exact crop frame accounting and `wt_cropped_core.mature_span`.
fn check_crop_span_frame_accounting(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some() || ch.seq_len == 0 {
            continue;
        }
        let Some(crop) = ch.soluble_core_crop.as_ref() else {
            continue;
        };
        let Some(rec) = crop.recommended_span else {
            continue;
        };
        let exp = max_pos(ch.seq_len);
        let acc = usize::from(rec.len_u16())
            + usize::from(crop.trimmed_n_term_residues)
            + usize::from(crop.trimmed_c_term_residues);
        if acc != usize::from(exp)
            || crop.trimmed_n_term_residues != rec.start_1based().saturating_sub(1)
            || crop.trimmed_c_term_residues != exp.saturating_sub(rec.end_1based())
        {
            out.c(
                K::CropSpanFrameAccountingMismatch,
                ch.chain_id,
                format!("Chain #{} crop frame mismatch", ch.chain_id),
            );
        }
        if let Some(wt) = ch
            .recommended_variants
            .iter()
            .find(|v| v.variant_id == SynthesizedVariantKind::WtCroppedCore)
            && let Some(mat) = wt.mature_span
            && (mat.start_1based() < wt.crop_span.start_1based()
                || mat.end_1based() > wt.crop_span.end_1based())
        {
            out.c(
                K::CropSpanFrameAccountingMismatch,
                ch.chain_id,
                format!("Chain #{} mature_span escapes crop_span", ch.chain_id),
            );
        }
    }
}

fn parse_cys_brackets(text: &str, anchor: &str) -> Vec<ConstructPos1> {
    let Some(idx) = text.to_ascii_lowercase().find(anchor) else {
        return Vec::new();
    };
    let Some(open) = text[idx..].find('[') else {
        return Vec::new();
    };
    let rest = &text[idx + open + 1..];
    let Some(close) = rest.find(']') else {
        return Vec::new();
    };
    rest[..close]
        .split(',')
        .filter_map(|t| {
            t.trim()
                .strip_prefix("Cys")?
                .parse::<u16>()
                .ok()
                .and_then(ConstructPos1::new)
        })
        .collect()
}

fn reconstruct_wt_residues(v: &SynthesizedConstructVariantDto) -> Option<Vec<Residue>> {
    let mut res: Vec<Residue> = v
        .sequence
        .as_deref()?
        .bytes()
        .map(Residue::from_ascii)
        .collect::<Option<_>>()?;
    let s1 = v.crop_span.start_1based();
    for m in &v.mutations_applied {
        if let Some(slot) = m
            .expressed_pos
            .get()
            .checked_sub(s1)
            .and_then(|r| res.get_mut(usize::from(r)))
        {
            *slot = m.wt;
        }
    }
    Some(res)
}

fn is_monomeric_secreted_pos(
    report: &ConstructAuditReportDto,
    ch: &ChainViabilityDto,
    pos: ConstructPos1,
) -> bool {
    report.intent == ConstructCompartmentIntent::Secreted
        && ch.surface_audit.as_ref().is_some_and(|s| {
            report.chains.len() == 1
                || if s.projected_domains.is_empty() {
                    s.template_source.is_none_or(|t| !t.is_experimental())
                } else {
                    s.projected_domains
                        .iter()
                        .find(|seg| seg.query_span.contains(pos))
                        .is_none_or(|seg| seg.template_source.is_none_or(|t| !t.is_experimental()))
                }
        })
}

/// Rule 32 (`COH-HINGE-CYS-SCRUB-1`): `cys_scrubbed` must not mutate protected monomeric/Ig Cys.
fn check_cys_scrubbed_mutates_protected_hinge_cys(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        let Some(cys_var) = ch
            .recommended_variants
            .iter()
            .find(|v| v.variant_id == SynthesizedVariantKind::CysScrubbed)
        else {
            continue;
        };
        let (mut protected, mut hinge_prot) = (Vec::new(), false);
        for i in &report.issues {
            if i.chain_id != Some(ch.chain_id) || i.code != AuditIssueCode::ExposedFreeCysteine3d {
                continue;
            }
            let rem = i.remediation.as_deref().unwrap_or("");
            let no_mut = has_ci(rem, "rather than mutating") || has_ci(rem, "do not mutate");
            hinge_prot |= no_mut && has_ci(rem, "hinge");
            if no_mut
                && ["hinge", "ig-constant", "low-plddt", "protected monomeric"]
                    .iter()
                    .any(|k| has_ci(rem, k))
            {
                for a in ["hinge", "ig-constant", "low-plddt", "monomeric"] {
                    protected.extend(parse_cys_brackets(&i.message, a));
                    protected.extend(parse_cys_brackets(rem, a));
                }
            }
        }
        let ig_c1: Vec<_> = ch
            .domains
            .iter()
            .filter(|d| crate::chain_eval::is_ig_c1_set_domain_label(&d.label))
            .map(|d| d.span)
            .collect();
        let wt_full = (cys_var.crop_span.start_1based() == 1)
            .then(|| reconstruct_wt_residues(cys_var))
            .flatten();
        for m in &cys_var.mutations_applied {
            let mono = is_monomeric_secreted_pos(report, ch, m.expressed_pos);
            let hinge = (hinge_prot || mono)
                && wt_full.as_deref().is_some_and(|wt| {
                    crate::chain_eval::is_cppcp_or_igg_hinge_cys(wt, m.expressed_pos)
                });
            let c1 = mono && crate::chain_eval::is_in_ig_constant_or_tail(&ig_c1, m.expressed_pos);
            if protected.contains(&m.expressed_pos) || hinge || c1 {
                out.c(
                    K::CysScrubbedMutatesProtectedHingeCys,
                    ch.chain_id,
                    format!("Chain #{} mutates Cys{}", ch.chain_id, m.expressed_pos),
                );
            }
        }
    }
}

/// Rules 35–36: Unscored-mutation zero-`ΔE` guard and `ParentAnchored` WT MPNN zero baseline.
fn check_fitness_unscored_and_batch_wt_zero(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_none()
            && let Some(fit) = ch
                .construct_fitness
                .as_ref()
                .filter(|f| !f.unscored_out_of_domain_positions.is_empty())
            && (fit.mutated_positions == 0
                || (fit.unscored_out_of_domain_positions.len()
                    >= usize::from(fit.mutated_positions)
                    && fit.delta_e_total.is_finite()
                    && fit.delta_e_total.abs() <= 1e-5
                    && matches!(
                        fit.effect_class,
                        Some(MutationalEffectClass::NearlyNeutral) | None
                    )))
        {
            out.c(
                K::AllParentMutationsUnscoredZeroDeltaE,
                ch.chain_id,
                format!("Chain #{} bogus zero ΔE", ch.chain_id),
            );
        }
    }
    if report.batch_leaderboard.is_some() != report.batch_leaderboard_meta.is_some() {
        out.r(
            K::ReportStatusCountMismatch,
            "batch_leaderboard and batch_leaderboard_meta presence mismatch".to_owned(),
        );
    }
    let is_parent_anchored = report
        .batch_leaderboard_meta
        .as_ref()
        .is_some_and(|m| m.ranking_mode == BatchRankingMode::ParentAnchored);
    for e in report.batch_leaderboard.as_deref().unwrap_or(&[]) {
        match e.status {
            BatchVariantStatus::Scored => {
                if !e.composite_score.is_some_and(f32::is_finite)
                    || (e.mutated_sites > 0
                        && e.unscored_positions.len() >= usize::from(e.mutated_sites))
                {
                    out.r(
                        K::AllParentMutationsUnscoredZeroDeltaE,
                        format!(
                            "Scored row '{}' violates coverage/score contract",
                            e.construct_label
                        ),
                    );
                }
                if is_parent_anchored
                    && e.mutated_sites == 0
                    && e.mpnn_3d_delta_e
                        .is_some_and(|val| !val.is_finite() || val.abs() > 1e-4)
                {
                    out.r(
                        K::BatchWtMpnnNotZero,
                        format!("WT '{}' mpnn_3d_delta_e != 0", e.construct_label),
                    );
                }
            }
            BatchVariantStatus::UnscoredOutsideCoverage => {
                if e.composite_score.is_some()
                    || e.mutated_sites == 0
                    || e.unscored_positions.is_empty()
                    || e.unscored_positions.len() > usize::from(e.mutated_sites)
                {
                    out.r(
                        K::AllParentMutationsUnscoredZeroDeltaE,
                        format!(
                            "UnscoredOutsideCoverage row '{}' violates score/unscored contract",
                            e.construct_label
                        ),
                    );
                }
            }
            BatchVariantStatus::Outlier(_) => {
                if e.composite_score.is_some() {
                    out.r(
                        K::AllParentMutationsUnscoredZeroDeltaE,
                        format!(
                            "Outlier row '{}' carries Some(composite_score)",
                            e.construct_label
                        ),
                    );
                }
            }
        }
    }
}

/// Rule 37: Wire-contract parity of `report.status` and header counts against `issues`/`checks`
/// (`INV-KI13-HONEST-4STATE-STATUS-1`).
fn check_report_status_and_counts(report: &ConstructAuditReportDto, out: &mut Out) {
    let (mut err, mut warn, mut info) = (0usize, 0usize, 0usize);
    for i in &report.issues {
        match i.severity {
            AuditIssueSeverity::Error => err += 1,
            AuditIssueSeverity::Warning => warn += 1,
            AuditIssueSeverity::Info => info += 1,
        }
    }
    let chain_is_verified = |ch: &ChainViabilityDto| -> bool {
        crate::fasta_input::report_chain_has_verification_coverage(report, ch.chain_id)
    };
    let all_chains_verified =
        !report.chains.is_empty() && report.chains.iter().all(chain_is_verified);
    let exp_status =
        ConstructPreFlightStatus::from_counts_and_verification(err, warn, all_chains_verified);
    let (exp_pass, exp_skip) = (report.checks.pass_count(), report.checks.skipped.len());
    if (
        report.error_count,
        report.warning_count,
        report.info_count,
        report.pass_count,
        report.skipped_count,
    ) != (err, warn, info, exp_pass, exp_skip)
        || report.status != exp_status
    {
        let msg = format!(
            "Header drift: {:?}/{exp_status:?} e={}/{err} w={}/{warn} i={}/{info}",
            report.status, report.error_count, report.warning_count, report.info_count
        );
        out.r(K::ReportStatusCountMismatch, msg);
    }
    if err == 0 && warn == 0 {
        for ch in &report.chains {
            let exp_ch = if chain_is_verified(ch) {
                ConstructPreFlightStatus::NoIssuesFound
            } else {
                ConstructPreFlightStatus::Unverified
            };
            if ch.status != exp_ch {
                out.c(
                    K::ReportStatusCountMismatch,
                    ch.chain_id,
                    format!(
                        "Chain #{} status drift: {:?} != expected {exp_ch:?}",
                        ch.chain_id, ch.status
                    ),
                );
            }
        }
    }
}

fn check_chain_coordinate_spans(ch: &ChainViabilityDto, out: &mut Out) {
    if ch.seq_len == 0 {
        return;
    }
    let (lim, cid) = (max_pos(ch.seq_len), ch.chain_id);
    let oob = |out: &mut Out, lbl: &str, hi: u16| {
        if hi > lim {
            out.c(
                K::InvalidCoordinateSpan,
                cid,
                format!("Chain #{cid} {lbl} {hi} > {lim}"),
            );
        }
    };
    for d in &ch.domains {
        oob(out, "domain", d.span.end_1based());
    }
    for p in ch.violations.iter().filter_map(|v| v.query_pos_1based) {
        oob(out, "violation", p.get());
    }
    let cp = ch.cleavage_profile.as_ref();
    let fit_hi = ch
        .construct_fitness
        .as_ref()
        .and_then(|f| match f.fitness_scope {
            Some(FitnessScope::DomainScoped { scored_span, .. }) => Some(scored_span.end_1based()),
            _ => None,
        });
    for (lbl, opt) in [
        (
            "mature",
            cp.and_then(|c| c.mature_span).map(|s| s.end_1based()),
        ),
        (
            "core",
            cp.and_then(|c| c.target_core_span).map(|s| s.end_1based()),
        ),
        (
            "cleave_n",
            cp.and_then(|c| c.cleavage_pos).map(ConstructPos1::get),
        ),
        (
            "cleave_c",
            cp.and_then(|c| c.c_cleavage_pos).map(ConstructPos1::get),
        ),
        (
            "crop",
            ch.soluble_core_crop
                .as_ref()
                .and_then(|c| c.recommended_span)
                .map(|s| s.end_1based()),
        ),
        ("fitness", fit_hi),
    ] {
        if let Some(hi) = opt {
            oob(out, lbl, hi);
        }
    }
    if let Some(surf) = ch.surface_audit.as_ref() {
        let mut prev_end = 0u16;
        for seg in &surf.projected_domains {
            oob(out, "projected_domain", seg.query_span.end_1based());
            if seg.query_span.start_1based() <= prev_end {
                out.c(
                    K::InvalidCoordinateSpan,
                    cid,
                    format!("Chain #{cid} projected_domains overlap"),
                );
            }
            prev_end = seg.query_span.end_1based();
        }
        for c in &surf.exposed_free_cysteines {
            oob(out, "exposed_cys", c.residue_1based.get());
        }
        for p in &surf.disulfide_pairs {
            if p.res_i_1based >= p.res_j_1based || p.res_j_1based.get() > lim {
                out.c(
                    K::InvalidCoordinateSpan,
                    cid,
                    format!("Chain #{cid} invalid disulfide"),
                );
            }
        }
    }
}

/// Rule 38: Valid 1-based coordinate spans across chains, issues, `post_crop.issues`, and `dms_window`.
fn check_valid_coordinate_spans(report: &ConstructAuditReportDto, out: &mut Out) {
    for ch in &report.chains {
        check_chain_coordinate_spans(ch, out);
    }
    let post = report.post_crop.as_ref().map_or(&[][..], |pc| &pc.issues);
    for i in report.issues.iter().chain(post.iter()) {
        if let (Some(cid), Some(sp)) = (i.chain_id, i.span)
            && let Some(ch) = report.resolve_chain(cid).filter(|c| c.seq_len > 0)
            && sp.end_1based() > max_pos(ch.seq_len)
        {
            out.c(
                K::InvalidCoordinateSpan,
                cid,
                format!("Chain #{cid} {} span OOB", i.code.as_str()),
            );
        }
    }
    if let (Some(dms), Some(p)) = (report.dms_window.as_ref(), report.chains.first())
        && p.seq_len > 0
        && let Some(cp) = p.cleavage_profile.as_ref()
        && (cp.cleavage_pos.is_some() || cp.c_cleavage_pos.is_some())
        && let Some(mat) = cp.mature_span
    {
        for s in &dms.top_single_mutants {
            if s.construct_pos.is_some_and(|pos| !mat.contains(pos)) {
                out.c(
                    K::InvalidCoordinateSpan,
                    p.chain_id,
                    format!("Chain #{} dms single OOB", p.chain_id),
                );
            }
        }
        for d in &dms.top_double_mutants {
            if d.construct_pos_i.is_some_and(|x| !mat.contains(x))
                || d.construct_pos_j.is_some_and(|x| !mat.contains(x))
            {
                out.c(
                    K::InvalidCoordinateSpan,
                    p.chain_id,
                    format!("Chain #{} dms double OOB", p.chain_id),
                );
            }
        }
    }
}

/// Rule 39: Validates 1-based unique `chain_id` ordering, `identical_to_chain_id` stub topology,
/// `compartment_conflict` flag, and complex buffer mutual exclusion.
fn check_multimer_stoichiometry_and_buffer(report: &ConstructAuditReportDto, out: &mut Out) {
    let mut prev_id = 0u32;
    for ch in &report.chains {
        if ch.chain_id == 0 || ch.chain_id <= prev_id {
            out.c(
                K::MultimerStoichiometryOrBufferInconsistent,
                ch.chain_id,
                format!("Chain ID {} not increasing", ch.chain_id),
            );
        }
        prev_id = ch.chain_id;
        if let Some(rep_id) = ch.identical_to_chain_id
            && !report.chains.iter().any(|r| {
                r.chain_id == rep_id
                    && r.chain_id < ch.chain_id
                    && r.identical_to_chain_id.is_none()
                    && r.seq_len == ch.seq_len
            })
        {
            out.c(
                K::MultimerStoichiometryOrBufferInconsistent,
                ch.chain_id,
                format!("Chain #{} bad identical_to={rep_id}", ch.chain_id),
            );
        }
    }
    if report.compartment_conflict
        && (report.chains.len() < 2
            || !report.issues.iter().any(|d| {
                d.code == AuditIssueCode::MultimerCompartmentConflict
                    && d.severity == AuditIssueSeverity::Error
            }))
    {
        out.r(
            K::MultimerStoichiometryOrBufferInconsistent,
            "compartment_conflict=true requires >=2 chains & Error".to_owned(),
        );
    }
    if report
        .checks
        .passed
        .contains(&AuditPassCode::ComplexBufferPhPass)
        && report
            .issues
            .iter()
            .any(|d| d.code == AuditIssueCode::ComplexBufferPhConflict)
    {
        out.r(
            K::MultimerStoichiometryOrBufferInconsistent,
            "Simultaneous ComplexBufferPhPass & Conflict".to_owned(),
        );
    }
}

type WireIssueKey<'a> = (
    AuditIssueSeverity,
    u8,
    Option<ConstructSpan1>,
    &'a str,
    Option<&'a str>,
    Option<&'static str>,
    Option<&'a str>,
    Option<u32>,
    [Option<(&'a str, u32, &'a str)>; pvault_core::biophysics::MAX_DIAGNOSTIC_EVIDENCE_TERMS],
);

fn wire_issue_key(d: &AuditIssueDto) -> WireIssueKey<'_> {
    let mut terms = [None; pvault_core::biophysics::MAX_DIAGNOSTIC_EVIDENCE_TERMS];
    for (slot, t) in terms.iter_mut().zip(d.evidence_terms.iter()) {
        *slot = Some((
            t.source.as_str(),
            canonical_f32_bits(t.delta_log_odds),
            t.detail.as_str(),
        ));
    }
    (
        d.severity,
        d.category as u8,
        d.span,
        d.message.as_str(),
        d.remediation.as_deref(),
        d.action_kind.map(DiagnosticActionKind::as_str),
        d.action_payload.as_deref(),
        d.posterior_probability.map(canonical_f32_bits),
        terms,
    )
}

fn wire_issue_multisets_equal(raw_rows: &[&AuditIssueDto], post_rows: &[&AuditIssueDto]) -> bool {
    if raw_rows.len() != post_rows.len() {
        return false;
    }
    if raw_rows.len() == 1 {
        return wire_issue_key(raw_rows[0]) == wire_issue_key(post_rows[0]);
    }
    let mut r: Vec<_> = raw_rows.iter().map(|d| wire_issue_key(d)).collect();
    let mut p: Vec<_> = post_rows.iter().map(|d| wire_issue_key(d)).collect();
    r.sort_unstable();
    p.sort_unstable();
    r == p
}

fn check_post_crop_headers(
    report: &ConstructAuditReportDto,
    pc: &crate::dto::PostCropDeltaDto,
    out: &mut Out,
) {
    if !is_inc(&pc.evaluated_chain_ids) {
        out.r(
            K::PostCropParityViolation,
            "evaluated_chain_ids unsorted".to_owned(),
        );
    }
    for &cid in &pc.evaluated_chain_ids {
        if report.resolve_chain(cid).is_none() {
            out.c(
                K::PostCropParityViolation,
                cid,
                format!("unknown chain #{cid}"),
            );
        }
    }
    if !pc
        .resolved_codes
        .windows(2)
        .all(|w| w[0].chain_id < w[1].chain_id)
    {
        out.r(
            K::PostCropParityViolation,
            "resolved_codes unsorted".to_owned(),
        );
    }
    for entry in &pc.resolved_codes {
        if !is_inc(&entry.codes) {
            match entry.chain_id {
                Some(cid) => out.c(
                    K::PostCropParityViolation,
                    cid,
                    format!("Chain #{cid} resolved unsorted"),
                ),
                None => out.r(
                    K::PostCropParityViolation,
                    "Complex resolved unsorted".to_owned(),
                ),
            }
        }
        for &code in &entry.codes {
            if !report
                .issues
                .iter()
                .any(|d| d.chain_id == entry.chain_id && d.code == code)
            {
                match entry.chain_id {
                    Some(cid) => out.c(
                        K::PostCropParityViolation,
                        cid,
                        format!("Chain #{cid} resolved {} absent", code.as_str()),
                    ),
                    None => out.r(
                        K::PostCropParityViolation,
                        format!("Complex resolved {} absent", code.as_str()),
                    ),
                }
            }
        }
    }
}

/// Rule 40 (`INV-W1C-2`, `INV-PR3-RW19-POST-CROP-DELTA-10`): Per-`(chain_id, code)` multiset
/// parity honoring whole-code completeness and Mandatory Non-Empty Resolution Anchor fallback.
fn check_post_crop_parity(report: &ConstructAuditReportDto, out: &mut Out) {
    let Some(pc) = report.post_crop.as_ref() else {
        return;
    };
    check_post_crop_headers(report, pc, out);
    let mut pairs: Vec<_> = pc
        .issues
        .iter()
        .filter_map(|d| d.chain_id.map(|c| (c, d.code)))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    for (cid, code) in pairs {
        let raw_rows: Vec<_> = report
            .issues
            .iter()
            .filter(|d| d.chain_id == Some(cid) && d.code == code)
            .collect();
        let post_rows: Vec<_> = pc
            .issues
            .iter()
            .filter(|d| d.chain_id == Some(cid) && d.code == code)
            .collect();
        if raw_rows.is_empty() || !wire_issue_multisets_equal(&raw_rows, &post_rows) {
            continue;
        }
        let raw_has_ew = report.issues.iter().any(|d| {
            d.chain_id == Some(cid)
                && matches!(
                    d.severity,
                    AuditIssueSeverity::Error | AuditIssueSeverity::Warning
                )
        });
        let zero_pc_checks = !pc.checks.chain_passed.iter().any(|e| e.chain_id == cid)
            && !pc.checks.skipped.iter().any(|s| s.chain_id == Some(cid));
        let distinct_pc_codes = pc
            .issues
            .iter()
            .filter(|d| d.chain_id == Some(cid))
            .map(|d| d.code)
            .collect::<HashSet<_>>()
            .len();
        if !(raw_has_ew && zero_pc_checks && distinct_pc_codes == 1) {
            out.c(
                K::PostCropParityViolation,
                cid,
                format!("Chain #{cid} post_crop duplicates {}", code.as_str()),
            );
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OrphanSurfaceSkipKind {
    None,
    InterchainOnly,
    NoLinked3d,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OrphanCladeSkipKind {
    None,
    CladeSkipped,
    ShortPeptide,
}

fn scan_orphan_skip_kinds(
    report: &ConstructAuditReportDto,
    cid: u32,
) -> (OrphanSurfaceSkipKind, OrphanCladeSkipKind) {
    let mut surface = OrphanSurfaceSkipKind::None;
    let mut clade = OrphanCladeSkipKind::None;
    for skip in &report.checks.skipped {
        if skip.chain_id != Some(cid) {
            continue;
        }
        match skip.code {
            AuditSkippedCode::Surface3dSkipped => {
                if skip
                    .reason
                    .starts_with("Inter-chain 3D disulfide check skipped")
                {
                    if surface == OrphanSurfaceSkipKind::None {
                        surface = OrphanSurfaceSkipKind::InterchainOnly;
                    }
                } else {
                    surface = OrphanSurfaceSkipKind::NoLinked3d;
                }
            }
            AuditSkippedCode::ShortPeptideHomologySkipped => {
                clade = OrphanCladeSkipKind::ShortPeptide;
            }
            AuditSkippedCode::CladeConservationSkipped if clade == OrphanCladeSkipKind::None => {
                clade = OrphanCladeSkipKind::CladeSkipped;
            }
            _ => {}
        }
    }
    (surface, clade)
}

/// Rule 41 (`INV-COH-41-ORPHAN-CLUSTER-DMS-EXCLUSIVITY-1`): `AuditDetailLevel::Summary`-safe
/// orphan/cluster/DMS/epistasis exclusivity and `ORPHAN_UNVERIFIED_NOVEL_FOLD` completeness.
fn check_orphan_cluster_and_dms_exclusivity(report: &ConstructAuditReportDto, out: &mut Out) {
    let single_chain = report.chains.len() == 1;
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some() || ch.cluster_id.is_some() {
            continue;
        }
        let cid = ch.chain_id;
        if ch.epistasis_gating_mode.is_some() || ch.epistasis.is_some() {
            out.c(
                K::OrphanClusterDmsExclusivity,
                cid,
                format!("Chain #{cid} has cluster_id=None but leaked epistasis/gating_mode"),
            );
        }
        let is_dms_owner = single_chain || cid == 1;
        if is_dms_owner
            && let Some(dms) = report.dms_window.as_ref()
            && dms.fitness_source != Some(FitnessSource::Mpnn3dOnly)
        {
            out.c(
                K::OrphanClusterDmsExclusivity,
                cid,
                format!("Chain #{cid} has cluster_id=None but emitted non-Mpnn3dOnly dms_window"),
            );
        }

        let has_surface_pass =
            report.checks.chain_passed.iter().any(|cp| {
                cp.chain_id == cid && cp.codes.contains(&AuditPassCode::Surface3dAndCysPass)
            });
        let (surface_skip, clade_skip) = scan_orphan_skip_kinds(report, cid);
        let genuinely_lacks_3d = ch.surface_audit.is_none()
            && ch.primary_template.is_none()
            && !has_surface_pass
            && surface_skip != OrphanSurfaceSkipKind::InterchainOnly;
        if !genuinely_lacks_3d {
            continue;
        }
        if is_dms_owner && report.dms_window.is_some() {
            out.c(
                K::OrphanClusterDmsExclusivity,
                cid,
                format!("Chain #{cid} lacks both cluster and 3D template but emitted dms_window"),
            );
        }
        let has_pin_mismatch_or_empty_where = report.issues.iter().any(|i| {
            i.chain_id == Some(cid)
                && matches!(
                    i.code,
                    AuditIssueCode::ClusterHomologyMismatch | AuditIssueCode::WhereFilterEmpty
                )
        });
        if clade_skip == OrphanCladeSkipKind::CladeSkipped
            && surface_skip == OrphanSurfaceSkipKind::NoLinked3d
            && !has_pin_mismatch_or_empty_where
            && !report.issues.iter().any(|i| {
                i.chain_id == Some(cid) && i.code == AuditIssueCode::OrphanUnverifiedNovelFold
            })
        {
            out.c(
                K::OrphanClusterDmsExclusivity,
                cid,
                format!(
                    "Chain #{cid} lacks cluster & 3D template but omitted ORPHAN_UNVERIFIED_NOVEL_FOLD"
                ),
            );
        }
    }
}

#[inline]
fn raw_chain_buffer_diag_flags(report: &ConstructAuditReportDto, cid: u32) -> (bool, bool) {
    let has_crash = report
        .issues
        .iter()
        .any(|d| d.chain_id == Some(cid) && d.code == AuditIssueCode::IsoelectricCrashPh74);
    let has_pass =
        report.checks.chain_passed.iter().any(|e| {
            e.chain_id == cid && e.codes.contains(&AuditPassCode::BufferSolubilityPh74Pass)
        });
    (has_crash, has_pass)
}

#[inline]
fn effective_post_crop_chain_buffer_flags(
    report: &ConstructAuditReportDto,
    pc: &crate::dto::PostCropDeltaDto,
    cid: u32,
) -> (bool, bool) {
    let (raw_crash, raw_pass) = raw_chain_buffer_diag_flags(report, cid);
    if !pc.evaluated_chain_ids.contains(&cid) {
        return (raw_crash, raw_pass);
    }
    let post_crash = pc
        .issues
        .iter()
        .any(|d| d.chain_id == Some(cid) && d.code == AuditIssueCode::IsoelectricCrashPh74);
    let post_pass =
        pc.checks.chain_passed.iter().any(|e| {
            e.chain_id == cid && e.codes.contains(&AuditPassCode::BufferSolubilityPh74Pass)
        });
    let resolved_crash = pc.resolved_codes.iter().any(|e| {
        e.chain_id == Some(cid) && e.codes.contains(&AuditIssueCode::IsoelectricCrashPh74)
    });
    let eff_crash = post_crash || (raw_crash && !resolved_crash && !post_pass);
    let eff_pass = post_pass || (raw_pass && !post_crash);
    (eff_crash, eff_pass)
}

fn check_single_slice_buffer_flag_parity(
    cid: u32,
    slice_label: &str,
    buf: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    chain_is_verified: bool,
    (has_crash, has_pass): (bool, bool),
    out: &mut Out,
) {
    if has_crash && has_pass {
        out.c(
            K::BufferAuditDiagnosticParity,
            cid,
            format!("Chain #{cid} {slice_label} emitted both ISOELECTRIC_CRASH_PH74 and BUFFER_SOLUBILITY_PH74_PASS"),
        );
        return;
    }
    if buf.in_precipitation_zone != has_crash
        || (chain_is_verified && buf.in_precipitation_zone == has_pass)
        || (!chain_is_verified && has_pass)
    {
        out.c(
            K::BufferAuditDiagnosticParity,
            cid,
            format!(
                "Chain #{cid} {slice_label} in_precipitation_zone={} (verified={chain_is_verified}) disagrees with crash={has_crash}/pass={has_pass}",
                buf.in_precipitation_zone
            ),
        );
    }
}

/// Rule 42 (`INV-W3B-BUFFER-SSOT-1`): `AuditDetailLevel::Summary`-safe 1:1 parity between
/// `buffer_audit.in_precipitation_zone` (and `cropped_buffer_audit.in_precipitation_zone`),
/// canonical `crashes_1d_at_ph74()`, and `Cytosolic` `ISOELECTRIC_CRASH_PH74` vs.
/// `BUFFER_SOLUBILITY_PH74_PASS` across both raw and reconstructed effective `post_crop` slices.
fn check_buffer_audit_diagnostic_parity(report: &ConstructAuditReportDto, out: &mut Out) {
    let is_cytosolic = report.intent == ConstructCompartmentIntent::Cytosolic;
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some() {
            continue;
        }
        let cid = ch.chain_id;
        let chain_is_verified =
            crate::fasta_input::report_chain_has_verification_coverage(report, cid);
        if let Some(buf) = ch.buffer_audit.as_ref() {
            let expected = buf.crashes_1d_at_ph74();
            if buf.in_precipitation_zone != expected {
                out.c(
                    K::BufferAuditDiagnosticParity,
                    cid,
                    format!(
                        "Chain #{cid} raw in_precipitation_zone={} != crashes_1d_at_ph74()={expected}",
                        buf.in_precipitation_zone
                    ),
                );
            }
            if is_cytosolic && !buf.is_empty_slice() {
                let flags = raw_chain_buffer_diag_flags(report, cid);
                check_single_slice_buffer_flag_parity(
                    cid,
                    "raw",
                    buf,
                    chain_is_verified,
                    flags,
                    out,
                );
            }
        }
        if let Some(cbuf) = ch.cropped_buffer_audit.as_ref() {
            let expected = cbuf.crashes_1d_at_ph74();
            if cbuf.in_precipitation_zone != expected {
                out.c(
                    K::BufferAuditDiagnosticParity,
                    cid,
                    format!(
                        "Chain #{cid} cropped in_precipitation_zone={} != crashes_1d_at_ph74()={expected}",
                        cbuf.in_precipitation_zone
                    ),
                );
            }
            if is_cytosolic
                && !cbuf.is_empty_slice()
                && let Some(pc) = report.post_crop.as_ref()
                && pc.evaluated_chain_ids.contains(&cid)
            {
                let eff_flags = effective_post_crop_chain_buffer_flags(report, pc, cid);
                check_single_slice_buffer_flag_parity(
                    cid,
                    "post_crop",
                    cbuf,
                    chain_is_verified,
                    eff_flags,
                    out,
                );
            }
        }
    }
}

/// Rule 43 (`INV-W3B-COMPLEX-BUFFER-BANDS-2`): `AuditDetailLevel::Summary`-safe invariant
/// forbidding `COMPLEX_BUFFER_PH_PASS` from co-existing with any cytosolic non-duplicate subunit
/// having `in_precipitation_zone == true` (or non-finite `active_pi`) or `ISOELECTRIC_CRASH_PH74`
/// on either the raw or reconstructed effective `post_crop` slice.
fn check_complex_buffer_pass_non_contradiction(report: &ConstructAuditReportDto, out: &mut Out) {
    if report.intent != ConstructCompartmentIntent::Cytosolic {
        return;
    }
    let raw_complex_pass = report
        .checks
        .passed
        .contains(&AuditPassCode::ComplexBufferPhPass);
    if raw_complex_pass {
        for ch in &report.chains {
            if ch.identical_to_chain_id.is_some() {
                continue;
            }
            let cid = ch.chain_id;
            let buf_crashes = ch.buffer_audit.as_ref().is_some_and(|b| {
                !b.is_empty_slice() && (b.in_precipitation_zone || !b.active_pi.is_finite())
            });
            let (raw_crash, _) = raw_chain_buffer_diag_flags(report, cid);
            if buf_crashes || raw_crash {
                out.c(
                    K::ComplexBufferPassContradictsPh74Crash,
                    cid,
                    format!("Chain #{cid} crashes at pH 7.40 while raw COMPLEX_BUFFER_PH_PASS is emitted"),
                );
            }
        }
    }
    let Some(pc) = report.post_crop.as_ref() else {
        return;
    };
    let post_complex_pass = pc
        .checks
        .passed
        .contains(&AuditPassCode::ComplexBufferPhPass);
    let post_complex_conflict = pc
        .issues
        .iter()
        .any(|d| d.chain_id.is_none() && d.code == AuditIssueCode::ComplexBufferPhConflict);
    let eff_complex_pass = post_complex_pass || (raw_complex_pass && !post_complex_conflict);
    if !eff_complex_pass {
        return;
    }
    for ch in &report.chains {
        if ch.identical_to_chain_id.is_some() {
            continue;
        }
        let cid = ch.chain_id;
        let eff_buf = ch.cropped_buffer_audit.or(ch.buffer_audit);
        let buf_crashes = eff_buf.as_ref().is_some_and(|b| {
            !b.is_empty_slice() && (b.in_precipitation_zone || !b.active_pi.is_finite())
        });
        let (eff_crash, _) = effective_post_crop_chain_buffer_flags(report, pc, cid);
        if buf_crashes || eff_crash {
            out.c(
                K::ComplexBufferPassContradictsPh74Crash,
                cid,
                format!("Chain #{cid} crashes at pH 7.40 while effective post_crop COMPLEX_BUFFER_PH_PASS holds"),
            );
        }
    }
}
