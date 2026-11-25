//! Pure, Zero-I/O Cross-Diagnostic Coherence Oracle (`pvault_audit::coherence`).
//!
//! Validates that a finalized [`ConstructAuditReportDto`] obeys all 8 cross-diagnostic biological
//! and structural consistency invariants without mutating state or performing any I/O.

use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainViabilityDto, ConstructAuditReportDto,
    ConstructDiagnosticItemDto, SharedPdbAssemblyDto,
};
use crate::multimer::{ChainConflictCompartment, classify_chain_conflict_compartment};
use pvault_core::biophysics::{
    BufferZoneVerdict, ConstructDiagnosticSeverity, LinkerClass, TerminalTagKind,
    classify_buffer_zone_ph74,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use std::collections::HashSet;

/// Minimum per-subunit 1D sequence identity (`>= 80%`) required for a shared PDB assembly mapping
/// to constitute a verified experimental co-complex subunit anchor.
const VERIFIED_COCOMPLEX_MIN_PCT_ID: u8 = 80;

/// Closed 1-byte classifier of cross-diagnostic contradiction invariants audited by
/// [`check_report_coherence`] (`size_of::<Option<CoherenceViolationKind>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoherenceViolationKind {
    /// `RETAINED_AFFINITY_TAG_DETECTED` emitted on a chain whose `detected_tags` contain only
    /// biological `SignalPeptide` entries.
    RetainedAffinityTagOnlySignalPeptide = 1,
    /// `MULTIMER_COMPARTMENT_CONFLICT` emitted at `Error` severity despite a verified (`pct_id_1d >= 80`)
    /// shared PDB co-complex assembly bridging the conflicting chains.
    CompartmentConflictErrorWithVerifiedCoComplex = 2,
    /// PROSS rescue emitted `PROSS_SERP_RESCUE_NONE_NEEDED` (`Pass`), `PROSS_RESCUE_NONE_NEEDED`
    /// (`Info`/`Pass`), or active `pross_rescue_mutations` on a chain classified as an outer-membrane
    /// $\beta$-barrel (`OMP_BETA_BARREL_*`).
    ProssPassOnMembraneOmp = 3,
    /// `CLEAVABLE_TAG_DETECTED` (`TEV`, `HRV-3C`, or `Thrombin`) emitted on a chain carrying the
    /// matching internal protease liability motif without an `ENDOGENOUS_PROTEASE_CLEAVAGE_SITE`
    /// diagnostic citing that protease.
    UncaughtInternalTagProtease = 4,
    /// Mutagenic synthesized variant (`variant_id != "wt_cropped_core"`) classifies as
    /// [`BufferZoneVerdict::IsoelectricCrash`] while the chain baseline is not `IsoelectricCrash`.
    SynthesizedVariantInducesIsoelectricCrash = 5,
    /// `INTER_DOMAIN_LINKER_PASS` emitted on a span whose `inter_domain_linkers` entry has
    /// [`LinkerClass::HydrophobicCollapseRisk`].
    LinkerPassOnHydrophobicCollapse = 6,
    /// `N_DEGRON_HALF_LIFE_RISK` recommends `HRV-3C` in `message` while instructing `avoid HRV-3C`
    /// in `remediation`.
    NDegronHrv3cContradiction = 7,
    /// `dms_window` contains a single- or double-mutant `construct_pos` strictly outside
    /// `cleavage_profile.mature_span` when N- or C-terminal cleavage occurred.
    DmsScoredInsideStrippedTag = 8,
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

impl CoherenceViolation {
    #[inline]
    #[must_use]
    fn new(kind: CoherenceViolationKind, chain_id: Option<u32>, detail: String) -> Self {
        Self {
            kind,
            chain_id,
            detail,
        }
    }
}

/// Audits `report` against all 8 cross-diagnostic coherence invariants in a pure, zero-I/O pass.
#[must_use]
pub fn check_report_coherence(report: &ConstructAuditReportDto) -> Vec<CoherenceViolation> {
    let mut violations = Vec::new();
    check_retained_affinity_tag_only_signal_peptide(report, &mut violations);
    check_compartment_conflict_with_verified_co_complex(report, &mut violations);
    check_pross_pass_on_membrane_omp(report, &mut violations);
    check_uncaught_internal_tag_protease(report, &mut violations);
    check_synthesized_variant_induces_isoelectric_crash(report, &mut violations);
    check_linker_pass_on_hydrophobic_collapse(report, &mut violations);
    check_n_degron_hrv3c_contradiction(report, &mut violations);
    check_dms_scored_inside_stripped_tag(report, &mut violations);
    violations
}

#[inline]
fn find_chain(report: &ConstructAuditReportDto, chain_id: u32) -> Option<&ChainViabilityDto> {
    report.resolve_chain(chain_id)
}

/// Rule 1: `RETAINED_AFFINITY_TAG_DETECTED` must never be emitted when `detected_tags` contains
/// strictly biological `SignalPeptide` entries.
fn check_retained_affinity_tag_only_signal_peptide(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let mut candidate_cids: Vec<u32> = report
        .issues
        .iter()
        .filter(|d| d.code == AuditDiagnosticCode::RetainedAffinityTagDetected)
        .filter_map(|d| d.chain_id)
        .collect();
    for entry in &report.checks.chain_passed {
        if entry
            .codes
            .contains(&AuditDiagnosticCode::RetainedAffinityTagDetected)
        {
            candidate_cids.push(entry.chain_id);
        }
    }
    candidate_cids.sort_unstable();
    candidate_cids.dedup();
    for cid in candidate_cids {
        let Some(chain) = find_chain(report, cid) else {
            continue;
        };
        let Some(cp) = chain.cleavage_profile.as_ref() else {
            continue;
        };
        let tags = &cp.detected_tags;
        if !tags.is_empty()
            && tags
                .iter()
                .all(|t| t.kind == TerminalTagKind::SignalPeptide)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::RetainedAffinityTagOnlySignalPeptide,
                Some(cid),
                format!(
                    "Chain #{cid} emitted RETAINED_AFFINITY_TAG_DETECTED while cleavage_profile.detected_tags contains only SignalPeptide"
                ),
            ));
        }
    }
}

/// Evaluates whether a single `SharedPdbAssemblyDto` provides verified (`pct_id_1d >= 80`)
/// co-complex evidence bridging the conflicting chains of `diag`.
fn assembly_bridges_compartment_conflict(
    report: &ConstructAuditReportDto,
    diag: &AuditIssueDto,
    asm: &SharedPdbAssemblyDto,
    has_classified_conflict_pair: bool,
) -> bool {
    let mut verified_chains: HashSet<u32> = HashSet::new();
    for m in &asm.subunit_mappings {
        if m.pct_id_1d < VERIFIED_COCOMPLEX_MIN_PCT_ID {
            continue;
        }
        if !diag.chain_ids.is_empty() && !diag.chain_ids.contains(&m.query_chain_id) {
            continue;
        }
        verified_chains.insert(m.query_chain_id);
    }
    if verified_chains.len() < 2 {
        return false;
    }
    if !has_classified_conflict_pair {
        return true;
    }
    let mut has_intra = false;
    let mut has_extra = false;
    for &cid in &verified_chains {
        if let Some(chain) = find_chain(report, cid) {
            match classify_chain_conflict_compartment(chain) {
                ChainConflictCompartment::PureIntracellular => has_intra = true,
                ChainConflictCompartment::PureExtracellular => has_extra = true,
                ChainConflictCompartment::Abstain => {}
            }
        }
    }
    has_intra && has_extra
}

/// Rule 2: `MULTIMER_COMPARTMENT_CONFLICT` at `Error` severity contradicts a verified
/// (`pct_id_1d >= 80` per subunit) experimental PDB co-complex assembly bridging the conflicting
/// chains.
fn check_compartment_conflict_with_verified_co_complex(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let mut report_has_intra = false;
    let mut report_has_extra = false;
    for chain in &report.chains {
        let resolved = report.resolve_chain(chain.chain_id).unwrap_or(chain);
        match classify_chain_conflict_compartment(resolved) {
            ChainConflictCompartment::PureIntracellular => report_has_intra = true,
            ChainConflictCompartment::PureExtracellular => report_has_extra = true,
            ChainConflictCompartment::Abstain => {}
        }
    }
    let has_classified_conflict_pair = report_has_intra && report_has_extra;

    for diag in &report.issues {
        if diag.code != AuditDiagnosticCode::MultimerCompartmentConflict
            || diag.severity != AuditIssueSeverity::Error
        {
            continue;
        }
        for asm in &report.shared_pdb_assemblies {
            if assembly_bridges_compartment_conflict(
                report,
                diag,
                asm,
                has_classified_conflict_pair,
            ) {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::CompartmentConflictErrorWithVerifiedCoComplex,
                    None,
                    format!(
                        "MULTIMER_COMPARTMENT_CONFLICT emitted at Error severity despite verified co-complex PDB '{}' bridging conflicting subunits",
                        asm.pdb_id
                    ),
                ));
                break;
            }
        }
    }
}

#[inline]
const fn is_omp_beta_barrel_code(code: AuditDiagnosticCode) -> bool {
    matches!(
        code,
        AuditDiagnosticCode::OmpBetaBarrelInCytosolic
            | AuditDiagnosticCode::OmpBetaBarrelInSecreted
            | AuditDiagnosticCode::OmpBetaBarrelTopologyConfirmed
    )
}

/// Rule 3: Outer-membrane $\beta$-barrel chains must abstain from cytosolic PROSS rescue rather
/// than emitting `PROSS_SERP_RESCUE_NONE_NEEDED` (`Pass`), `PROSS_RESCUE_NONE_NEEDED`, or active
/// `pross_rescue_mutations`.
fn check_pross_pass_on_membrane_omp(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let mut omp_chains: Vec<u32> = report
        .issues
        .iter()
        .filter(|d| is_omp_beta_barrel_code(d.code))
        .filter_map(|d| d.chain_id)
        .collect();
    for entry in &report.checks.chain_passed {
        if entry.codes.iter().copied().any(is_omp_beta_barrel_code) {
            omp_chains.push(entry.chain_id);
        }
    }
    omp_chains.sort_unstable();
    omp_chains.dedup();

    for cid in omp_chains {
        if report
            .checks
            .chain_passed_has(cid, AuditDiagnosticCode::ProssSerpRescueNoneNeeded)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::ProssPassOnMembraneOmp,
                Some(cid),
                format!(
                    "Chain #{cid} emitted PROSS_SERP_RESCUE_NONE_NEEDED (pass) on an outer-membrane β-barrel"
                ),
            ));
            continue;
        }
        if report
            .checks
            .chain_passed_has(cid, AuditDiagnosticCode::ProssRescueNoneNeeded)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::ProssPassOnMembraneOmp,
                Some(cid),
                format!(
                    "Chain #{cid} emitted PROSS_RESCUE_NONE_NEEDED (pass) on an outer-membrane β-barrel"
                ),
            ));
            continue;
        }
        let offending_issue = report.issues.iter().find(|d| {
            d.chain_id == Some(cid)
                && d.code == AuditDiagnosticCode::ProssRescueNoneNeeded
                && d.severity == AuditIssueSeverity::Info
        });
        if let Some(diag) = offending_issue {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::ProssPassOnMembraneOmp,
                Some(cid),
                format!(
                    "Chain #{cid} emitted {} ({}) on an outer-membrane β-barrel",
                    diag.code.as_str(),
                    diag.severity.as_str()
                ),
            ));
            continue;
        }
        let has_pross_mutations = find_chain(report, cid)
            .and_then(|c| c.construct_rescue.as_ref())
            .is_some_and(|r| !r.pross_rescue_mutations.is_empty());
        if has_pross_mutations {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::ProssPassOnMembraneOmp,
                Some(cid),
                format!(
                    "Chain #{cid} proposed active pross_rescue_mutations on an outer-membrane β-barrel"
                ),
            ));
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CleavageTagProtease {
    Tev = 1,
    Hrv3c = 2,
    Thrombin = 3,
}

impl CleavageTagProtease {
    const ALL: [Self; 3] = [Self::Tev, Self::Hrv3c, Self::Thrombin];

    const fn label(self) -> &'static str {
        match self {
            Self::Tev => "TEV",
            Self::Hrv3c => "HRV-3C",
            Self::Thrombin => "Thrombin",
        }
    }

    fn mentioned_in_cleavage_text(self, text: &str) -> bool {
        match self {
            Self::Tev => contains_ascii_word_ci(text, "tev"),
            Self::Hrv3c => {
                contains_ascii_ci(text, "hrv-3c") || contains_ascii_word_ci(text, "hrv3c")
            }
            Self::Thrombin => contains_ascii_word_ci(text, "thrombin"),
        }
    }

    fn matches_liability_motif(self, motif: &str) -> bool {
        match self {
            Self::Tev => contains_ascii_ci(motif, "@tev_protease"),
            Self::Hrv3c => {
                contains_ascii_ci(motif, "@hrv3c_prescission")
                    || contains_ascii_ci(motif, "@hrv3c_protease")
            }
            Self::Thrombin => {
                contains_ascii_ci(motif, "@thrombin_site") || contains_ascii_ci(motif, "@thrombin")
            }
        }
    }

    fn cited_in_endogenous_diag(self, diag: &AuditIssueDto) -> bool {
        let msg = diag.message.as_str();
        self.matches_liability_motif(msg) || self.mentioned_in_cleavage_text(msg)
    }
}

fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(&hb, &nb)| hb.to_ascii_lowercase() == nb)
    })
}

fn contains_ascii_word_ci(haystack: &str, word_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = word_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    for i in 0..=(h.len() - n.len()) {
        let matches_word = h[i..i + n.len()]
            .iter()
            .zip(n.iter())
            .all(|(&hb, &nb)| hb.to_ascii_lowercase() == nb);
        if !matches_word {
            continue;
        }
        let left_ok = i == 0 || !h[i - 1].is_ascii_alphanumeric();
        let right_idx = i + n.len();
        let right_ok = right_idx == h.len() || !h[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Rule 4: `CLEAVABLE_TAG_DETECTED` (`TEV`, `HRV-3C`, or `Thrombin`) must not leave a matching
/// internal protease motif in `liability_motifs` without an `ENDOGENOUS_PROTEASE_CLEAVAGE_SITE`
/// issue citing that protease on the same chain.
fn check_uncaught_internal_tag_protease(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let mut cleavable_cids: Vec<(u32, Option<&str>)> = Vec::new();
    for entry in &report.checks.chain_passed {
        if entry
            .codes
            .contains(&AuditDiagnosticCode::CleavableTagDetected)
        {
            cleavable_cids.push((entry.chain_id, None));
        }
    }
    for diag in &report.issues {
        if diag.code == AuditDiagnosticCode::CleavableTagDetected
            && let Some(cid) = diag.chain_id
        {
            cleavable_cids.push((cid, Some(diag.message.as_str())));
        }
    }
    for (cid, fallback_msg) in cleavable_cids {
        let Some(chain) = find_chain(report, cid) else {
            continue;
        };
        let Some(cleavage_text) = chain
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.protease_site.as_deref())
            .or(fallback_msg)
        else {
            continue;
        };
        for protease in CleavageTagProtease::ALL {
            if !protease.mentioned_in_cleavage_text(cleavage_text) {
                continue;
            }
            let has_internal_motif = chain
                .liability_motifs
                .iter()
                .any(|m| protease.matches_liability_motif(m));
            if !has_internal_motif {
                continue;
            }
            let caught_by_endogenous_diag = report.issues.iter().any(|d| {
                d.chain_id == Some(cid)
                    && d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite
                    && protease.cited_in_endogenous_diag(d)
            });
            if !caught_by_endogenous_diag {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::UncaughtInternalTagProtease,
                    Some(cid),
                    format!(
                        "Chain #{cid} uses {} cleavage tag while carrying an internal {} motif in liability_motifs without a matching ENDOGENOUS_PROTEASE_CLEAVAGE_SITE diagnostic",
                        protease.label(),
                        protease.label()
                    ),
                ));
            }
        }
    }
}

fn chain_baseline_buffer_verdict(chain: &ChainViabilityDto) -> Option<BufferZoneVerdict> {
    if let Some(wt) = chain
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
    {
        Some(classify_buffer_zone_ph74(
            wt.isoelectric_point,
            wt.net_charge_ph74,
        ))
    } else if let Some(ref cropped) = chain.cropped_buffer_audit {
        Some(cropped.buffer_zone_verdict())
    } else {
        chain
            .buffer_audit
            .as_ref()
            .map(pvault_core::biophysics::IsoelectricBufferAuditDto::buffer_zone_verdict)
    }
}

/// Rule 5: Mutagenic synthesized variants (`variant_id != "wt_cropped_core"`) must not push a
/// non-crashing chain into [`BufferZoneVerdict::IsoelectricCrash`].
fn check_synthesized_variant_induces_isoelectric_crash(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.recommended_variants.is_empty() {
            continue;
        }
        let Some(baseline) = chain_baseline_buffer_verdict(chain) else {
            continue;
        };
        if baseline == BufferZoneVerdict::IsoelectricCrash {
            continue;
        }
        for variant in &chain.recommended_variants {
            if variant.variant_id == "wt_cropped_core" {
                continue;
            }
            let verdict =
                classify_buffer_zone_ph74(variant.isoelectric_point, variant.net_charge_ph74);
            if verdict == BufferZoneVerdict::IsoelectricCrash {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::SynthesizedVariantInducesIsoelectricCrash,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} mutagenic variant '{}' induces IsoelectricCrash (pI={:.2}, Z={:+.2}) from non-crashing baseline ({baseline:?})",
                        chain.chain_id,
                        variant.variant_id,
                        variant.isoelectric_point,
                        variant.net_charge_ph74
                    ),
                ));
            }
        }
    }
}

/// Span-exact pre-finalization Rule 6 check over raw engine diagnostics (`INV-AUDIT-CHECKS-ISSUES-2`):
/// `INTER_DOMAIN_LINKER_PASS` must never be emitted on a span classified as
/// [`LinkerClass::HydrophobicCollapseRisk`].
#[must_use]
pub(crate) fn check_raw_linker_pass_on_hydrophobic_collapse(
    chains: &[ChainViabilityDto],
    raw_diags: &[ConstructDiagnosticItemDto],
) -> Vec<CoherenceViolation> {
    let mut out = Vec::new();
    for diag in raw_diags {
        if diag.code != AuditDiagnosticCode::InterDomainLinkerPass
            || diag.severity != ConstructDiagnosticSeverity::Pass
        {
            continue;
        }
        let (Some(cid), Some(span)) = (diag.chain_id, diag.span) else {
            continue;
        };
        let Some(chain) = chains.iter().find(|c| c.chain_id == cid) else {
            continue;
        };
        let has_collapse = chain.inter_domain_linkers.iter().any(|lnk| {
            lnk.span == span && lnk.linker_class == LinkerClass::HydrophobicCollapseRisk
        });
        if has_collapse {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::LinkerPassOnHydrophobicCollapse,
                Some(cid),
                format!(
                    "Chain #{cid} emitted INTER_DOMAIN_LINKER_PASS on span {}..={} classified as hydrophobic_collapse_risk",
                    span.start_1based(),
                    span.end_1based()
                ),
            ));
        }
    }
    out
}

/// Rule 6 (normalized wire): Every [`LinkerClass::HydrophobicCollapseRisk`] linker must carry a
/// matching `INTER_DOMAIN_LINKER_LIABILITY` issue on that exact span, and a chain whose linkers
/// are exclusively `HydrophobicCollapseRisk` must never carry `INTER_DOMAIN_LINKER_PASS`.
fn check_linker_pass_on_hydrophobic_collapse(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.inter_domain_linkers.is_empty() {
            continue;
        }
        let mut collapse_count = 0usize;
        for lnk in &chain.inter_domain_linkers {
            if lnk.linker_class != LinkerClass::HydrophobicCollapseRisk {
                continue;
            }
            collapse_count += 1;
            let has_liability_issue = report.issues.iter().any(|d| {
                d.chain_id == Some(chain.chain_id)
                    && d.code == AuditDiagnosticCode::InterDomainLinkerLiability
                    && d.span == Some(lnk.span)
            });
            if !has_liability_issue {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::LinkerPassOnHydrophobicCollapse,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} linker span {}..={} classified as hydrophobic_collapse_risk lacks matching INTER_DOMAIN_LINKER_LIABILITY issue",
                        chain.chain_id,
                        lnk.span.start_1based(),
                        lnk.span.end_1based()
                    ),
                ));
            }
        }
        if collapse_count > 0
            && collapse_count == chain.inter_domain_linkers.len()
            && report
                .checks
                .chain_passed_has(chain.chain_id, AuditDiagnosticCode::InterDomainLinkerPass)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::LinkerPassOnHydrophobicCollapse,
                Some(chain.chain_id),
                format!(
                    "Chain #{} emitted INTER_DOMAIN_LINKER_PASS while all inter_domain_linkers are classified as hydrophobic_collapse_risk",
                    chain.chain_id
                ),
            ));
        }
    }
}

/// Rule 7: `N_DEGRON_HALF_LIFE_RISK` must not recommend `HRV-3C` in `message` while advising
/// `avoid HRV-3C` in `remediation`.
fn check_n_degron_hrv3c_contradiction(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for diag in &report.issues {
        if diag.code != AuditDiagnosticCode::NDegronHalfLifeRisk {
            continue;
        }
        let Some(ref remediation) = diag.remediation else {
            continue;
        };
        let recommends_hrv3c = contains_ascii_ci(&diag.message, "hrv-3c")
            && !contains_ascii_ci(&diag.message, "avoid hrv-3c");
        let avoids_hrv3c = contains_ascii_ci(remediation, "avoid hrv-3c");
        if recommends_hrv3c && avoids_hrv3c {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::NDegronHrv3cContradiction,
                diag.chain_id,
                "N_DEGRON_HALF_LIFE_RISK message recommends HRV-3C while remediation advises avoiding HRV-3C"
                    .to_owned(),
            ));
        }
    }
}

#[inline]
const fn is_outside_span(pos: ConstructPos1, span: ConstructSpan1) -> bool {
    pos.get() < span.start_1based() || pos.get() > span.end_1based()
}

/// Rule 8: When N- or C-terminal cleavage stripped a tag/signal peptide, `dms_window` single- and
/// double-mutant `construct_pos` entries must lie strictly within `cleavage_profile.mature_span`.
fn check_dms_scored_inside_stripped_tag(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let Some(ref dms) = report.dms_window else {
        return;
    };
    let Some(chain) = report.chains.first() else {
        return;
    };
    let Some(cp) = chain.cleavage_profile.as_ref() else {
        return;
    };
    if cp.cleavage_pos.is_none() && cp.c_cleavage_pos.is_none() {
        return;
    }
    let Some(mature_span) = cp.mature_span else {
        return;
    };
    for m in &dms.top_single_mutants {
        if let Some(pos) = m.construct_pos
            && is_outside_span(pos, mature_span)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::DmsScoredInsideStrippedTag,
                Some(chain.chain_id),
                format!(
                    "Chain #{} DMS single mutant '{}' at construct_pos {} falls outside mature_span {}..={}",
                    chain.chain_id,
                    m.mutation_code,
                    pos.get(),
                    mature_span.start_1based(),
                    mature_span.end_1based()
                ),
            ));
        }
    }
    for dm in &dms.top_double_mutants {
        for pos in [dm.construct_pos_i, dm.construct_pos_j]
            .into_iter()
            .flatten()
        {
            if is_outside_span(pos, mature_span) {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::DmsScoredInsideStrippedTag,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} DMS double mutant '{}' has construct_pos {} outside mature_span {}..={}",
                        chain.chain_id,
                        dm.mutation_code,
                        pos.get(),
                        mature_span.start_1based(),
                        mature_span.end_1based()
                    ),
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dto::{ChainPassedChecksDto, PdbSubunitMappingDto, SynthesizedConstructVariantDto};
    use pvault_core::biophysics::{
        CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
        ConstructPreFlightStatus, DetectedTerminalTagDto, InterDomainLinkerAuditDto,
        IsoelectricBufferAuditDto, TagTerminus, TerminalBoundaryCapAuditDto,
        compute_soluble_core_crop,
    };
    use pvault_core::epistasis::{
        DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget, WindowedDmsReport,
    };
    use pvault_core::types::{CentroidCol1, ConstructPos1, ConstructSpan1, PolypeptideSlice};
    use pvault_query::service::ConstructRescueReportDto;

    fn span(s: u16, e: u16) -> ConstructSpan1 {
        ConstructSpan1::from_raw_1based(s, e).expect("valid span")
    }

    fn pos(p: u16) -> ConstructPos1 {
        ConstructPos1::new(p).expect("valid pos")
    }

    fn minimal_chain(chain_id: u32) -> ChainViabilityDto {
        ChainViabilityDto {
            chain_id,
            identical_to_chain_id: None,
            header: format!("CHAIN_{chain_id}"),
            seq_len: 120,
            matched_accession: None,
            matched_seq_id: None,
            cluster_id: None,
            family_name: None,
            neff: Some(0.0),
            homolog_count: 0,
            has_signal_peptide: false,
            signal_peptide_provenance: None,
            signal_peptide_cleavage_pos: None,
            tm_helices: 0,
            coiled_coils: 0,
            longest_idr: 0,
            max_hydro_19: Some(0.0),
            gravy: Some(-0.3),
            cys_count: 0,
            aliphatic_index: Some(80.0),
            net_charge_ph74: Some(-4.0),
            protein_sol_score: Some(0.65),
            primary_template: None,
            status: ConstructPreFlightStatus::Pass,
            liability_motifs: Vec::new(),
            compartment_hints: Vec::new(),
            cofactors: Vec::new(),
            backup_orthologs: Vec::new(),
            cleavage_profile: Some(CleavageMatureProfileDto::default()),
            buffer_audit: Some(IsoelectricBufferAuditDto {
                in_precipitation_zone: false,
                active_pi: 5.5,
                net_charge_ph74: -4.0,
                ..IsoelectricBufferAuditDto::default()
            }),
            cropped_buffer_audit: None,
            boundary_cap_audit: Some(TerminalBoundaryCapAuditDto::default()),
            soluble_core_crop: Some(compute_soluble_core_crop(
                PolypeptideSlice::full_length(&[]),
            )),
            domains: Vec::new(),
            template_mutations: Vec::new(),
            putative_nglyc_positions: Vec::new(),
            inter_domain_linkers: Vec::new(),
            recommended_variants: Vec::new(),
            violations: Vec::new(),
            construct_fitness: None,
            surface_audit: None,
            construct_rescue: None,
            epistasis_gating_mode: None,
            epistasis: None,
        }
    }

    fn make_variant(
        variant_id: &str,
        isoelectric_point: f32,
        net_charge_ph74: f32,
    ) -> SynthesizedConstructVariantDto {
        SynthesizedConstructVariantDto {
            variant_id: variant_id.to_owned(),
            label: variant_id.to_owned(),
            rationale: String::new(),
            crop_span: span(1, 120),
            mature_span: None,
            mutations_applied: Vec::new(),
            mutation_count: 0,
            predicted_delta_sap_8a: 0.0,
            mw_da: 14_000.0,
            isoelectric_point,
            net_charge_ph74,
            gravy: -0.3,
            delta_gravy: 0.0,
            remaining_exposed_free_cys: 0,
            sequence: None,
            fasta_snippet: None,
        }
    }

    fn single_chain_report(chain: ChainViabilityDto) -> ConstructAuditReportDto {
        ConstructAuditReportDto {
            intent: ConstructCompartmentIntent::Cytosolic,
            chains: vec![chain],
            ..ConstructAuditReportDto::default()
        }
    }

    fn push_chain_pass(
        rep: &mut ConstructAuditReportDto,
        chain_id: u32,
        code: AuditDiagnosticCode,
    ) {
        if let Some(entry) = rep
            .checks
            .chain_passed
            .iter_mut()
            .find(|e| e.chain_id == chain_id)
        {
            entry.codes.push(code);
        } else {
            rep.checks.chain_passed.push(ChainPassedChecksDto {
                chain_id,
                codes: vec![code],
            });
        }
    }

    #[test]
    fn empty_and_clean_reports_produce_zero_violations() {
        assert!(check_report_coherence(&ConstructAuditReportDto::default()).is_empty());

        let mut chain = minimal_chain(1);
        chain.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
            kind: TerminalTagKind::HisTag,
            terminus: TagTerminus::NTerm,
            span: span(1, 8),
        }];
        chain.inter_domain_linkers.push(InterDomainLinkerAuditDto {
            span: span(45, 54),
            sequence: "GGGGSGGGGS".to_owned(),
            linker_class: LinkerClass::FlexibleGs,
            protease_liability: None,
            end_to_end_distance_a: None,
            is_geometrically_strained: false,
        });
        chain
            .recommended_variants
            .push(make_variant("wt_cropped_core", 5.5, -4.0));
        chain
            .recommended_variants
            .push(make_variant("pross_conservative", 5.2, -5.0));

        let mut rep = single_chain_report(chain);
        push_chain_pass(
            &mut rep,
            1,
            AuditDiagnosticCode::RetainedAffinityTagDetected,
        );
        push_chain_pass(&mut rep, 1, AuditDiagnosticCode::InterDomainLinkerPass);
        assert!(check_report_coherence(&rep).is_empty());
    }

    #[test]
    fn rule1_retained_affinity_tag_only_signal_peptide() {
        let mut chain = minimal_chain(1);
        chain.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
            kind: TerminalTagKind::SignalPeptide,
            terminus: TagTerminus::NTerm,
            span: span(1, 20),
        }];
        let mut rep = single_chain_report(chain);
        push_chain_pass(
            &mut rep,
            1,
            AuditDiagnosticCode::RetainedAffinityTagDetected,
        );
        let v = check_report_coherence(&rep);
        assert_eq!(v.len(), 1);
        assert_eq!(
            v[0].kind,
            CoherenceViolationKind::RetainedAffinityTagOnlySignalPeptide
        );
        assert_eq!(v[0].chain_id, Some(1));
    }

    #[test]
    fn rule2_compartment_conflict_error_with_verified_co_complex_positive_and_negative() {
        let mut c1 = minimal_chain(1);
        c1.compartment_hints = vec!["Cytoplasm".to_owned()];
        let mut c2 = minimal_chain(2);
        c2.compartment_hints = vec!["Secreted".to_owned()];
        let mut c3 = minimal_chain(3);
        c3.compartment_hints = vec!["Cytoplasm".to_owned()];

        let conflict_diag = AuditIssueDto::for_complex(
            AuditIssueSeverity::Error,
            ConstructDiagnosticCategory::MultimerCoEvolution,
            AuditDiagnosticCode::MultimerCompartmentConflict,
            "Compartment mismatch".to_owned(),
        )
        .with_chain_ids(vec![1, 2, 3]);

        // Positive: both conflicting sides (1 intra + 2 extra) verified at >= 80% id in same PDB
        let mut rep_pos = ConstructAuditReportDto {
            chains: vec![c1.clone(), c2.clone()],
            issues: vec![conflict_diag.clone()],
            shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
                pdb_id: "7XYZ".to_owned(),
                subunit_mappings: vec![
                    PdbSubunitMappingDto {
                        query_chain_id: 1,
                        pdb_chain: "A".to_owned(),
                        template_accession: "7XYZ_A".to_owned(),
                        pct_id_1d: 92,
                        cov_query: 95,
                        tm_score: 0.91,
                    },
                    PdbSubunitMappingDto {
                        query_chain_id: 2,
                        pdb_chain: "B".to_owned(),
                        template_accession: "7XYZ_B".to_owned(),
                        pct_id_1d: 85,
                        cov_query: 90,
                        tm_score: 0.88,
                    },
                ],
                max_pct_id_1d: 92,
                max_cov_query: 95,
                max_tm_score: 0.91,
            }],
            ..ConstructAuditReportDto::default()
        };
        let v_pos = check_report_coherence(&rep_pos);
        assert_eq!(v_pos.len(), 1);
        assert_eq!(
            v_pos[0].kind,
            CoherenceViolationKind::CompartmentConflictErrorWithVerifiedCoComplex
        );

        // Negative (a): 2-chain asymmetric identity (95% + 25%) -> NOT verified co-complex
        rep_pos.shared_pdb_assemblies[0].subunit_mappings[1].pct_id_1d = 25;
        assert!(
            check_report_coherence(&rep_pos).is_empty(),
            "asymmetric 95% + 25% PDB assembly must not flag verified co-complex"
        );

        // Negative (b): 3-chain partial same-compartment sub-assembly (1 intra + 3 intra in PDB, 2 extra excluded)
        let rep_partial_same = ConstructAuditReportDto {
            chains: vec![c1, c2, c3],
            issues: vec![conflict_diag],
            shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
                pdb_id: "1A3N".to_owned(),
                subunit_mappings: vec![
                    PdbSubunitMappingDto {
                        query_chain_id: 1,
                        pdb_chain: "A".to_owned(),
                        template_accession: "1A3N_A".to_owned(),
                        pct_id_1d: 98,
                        cov_query: 99,
                        tm_score: 0.95,
                    },
                    PdbSubunitMappingDto {
                        query_chain_id: 3,
                        pdb_chain: "B".to_owned(),
                        template_accession: "1A3N_B".to_owned(),
                        pct_id_1d: 96,
                        cov_query: 98,
                        tm_score: 0.94,
                    },
                ],
                max_pct_id_1d: 98,
                max_cov_query: 99,
                max_tm_score: 0.95,
            }],
            ..ConstructAuditReportDto::default()
        };
        assert!(
            check_report_coherence(&rep_partial_same).is_empty(),
            "same-compartment intra+intra PDB sub-assembly must not falsely flag conflict with secreted chain #2"
        );
    }

    #[test]
    fn rule3_pross_pass_on_membrane_omp_covers_pass_info_and_active_mutations() {
        // Case A: Cytosolic OMP + PROSS_SERP_RESCUE_NONE_NEEDED (Pass)
        let chain = minimal_chain(1);
        let mut rep_a = single_chain_report(chain.clone());
        rep_a.issues.push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            AuditDiagnosticCode::OmpBetaBarrelInCytosolic,
            "OMP in cytosolic".to_owned(),
        ));
        push_chain_pass(
            &mut rep_a,
            1,
            AuditDiagnosticCode::ProssSerpRescueNoneNeeded,
        );
        let v_a = check_report_coherence(&rep_a);
        assert_eq!(v_a.len(), 1);
        assert_eq!(v_a[0].kind, CoherenceViolationKind::ProssPassOnMembraneOmp);

        // Case B: Membrane OMP_BETA_BARREL_TOPOLOGY_CONFIRMED + PROSS_RESCUE_NONE_NEEDED (Info)
        let mut rep_b = single_chain_report(chain);
        rep_b.intent = ConstructCompartmentIntent::Membrane;
        push_chain_pass(
            &mut rep_b,
            1,
            AuditDiagnosticCode::OmpBetaBarrelTopologyConfirmed,
        );
        rep_b.issues.push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            AuditDiagnosticCode::ProssRescueNoneNeeded,
            "PROSS none needed".to_owned(),
        ));
        let v_b = check_report_coherence(&rep_b);
        assert_eq!(v_b.len(), 1);
        assert_eq!(v_b[0].kind, CoherenceViolationKind::ProssPassOnMembraneOmp);

        // Case C: Secreted OMP + active pross_rescue_mutations
        let mut chain_c = minimal_chain(1);
        chain_c.construct_rescue = Some(ConstructRescueReportDto {
            pross_rescue_mutations: vec![pvault_3d::ProssRescueMutationDto {
                position_1based: pos(40),
                wt_aa: 'L',
                target_aa: 'E',
                wt_sap_8a: 0.42,
                predicted_delta_sap_8a: -0.35,
                pssm_log2_odds: Some(1.2),
                homolog_freq_pct: Some(35),
                shannon_entropy_bits: Some(1.8),
                mpnn_ddg_log_odds: None,
            }],
            serp_patches: Vec::new(),
            pross_rescue_source: None,
            rescue_note: None,
        });
        let mut rep_c = single_chain_report(chain_c);
        rep_c.issues.push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            AuditDiagnosticCode::OmpBetaBarrelInSecreted,
            "OMP in secreted".to_owned(),
        ));
        let v_c = check_report_coherence(&rep_c);
        assert_eq!(v_c.len(), 1);
        assert_eq!(v_c[0].kind, CoherenceViolationKind::ProssPassOnMembraneOmp);
    }

    #[test]
    fn rule4_uncaught_internal_tag_protease_ignores_unrelated_endogenous_furin() {
        let mut chain = minimal_chain(1);
        chain.cleavage_profile.as_mut().expect("cp").protease_site =
            Some("TEV (ENLYFQ↓X)".to_owned());
        chain.liability_motifs = vec![
            "@tev_protease (TEV Protease Cleavage Site [62..=68])".to_owned(),
            "@furin_dibasic (Furin Dibasic Cleavage Site [88..=91])".to_owned(),
        ];
        let mut rep = single_chain_report(chain);
        push_chain_pass(&mut rep, 1, AuditDiagnosticCode::CleavableTagDetected);
        // Unrelated Furin endogenous protease warning must NOT mask uncaught internal TEV site!
        rep.issues.push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            Some(span(88, 91)),
            AuditDiagnosticCode::EndogenousProteaseCleavageSite,
            "1 internal protease/autoproteolytic processing motif(s) detected: @furin_dibasic (Furin Dibasic [88..=91])."
                .to_owned(),
        ));
        let v = check_report_coherence(&rep);
        assert_eq!(v.len(), 1);
        assert_eq!(
            v[0].kind,
            CoherenceViolationKind::UncaughtInternalTagProtease
        );

        // Once ENDOGENOUS_PROTEASE_CLEAVAGE_SITE cites @tev_protease, violation clears.
        rep.issues[0].message =
            "1 internal protease motif detected: @tev_protease (TEV [62..=68]).".to_owned();
        assert!(check_report_coherence(&rep).is_empty());

        // Also verifies HRV-3C (@hrv3c_prescission) and Thrombin (@thrombin_site).
        for (prot_site, motif) in [
            (
                "HRV-3C (LEVLFQ↓GP)",
                "@hrv3c_prescission (HRV-3C [45..=52])",
            ),
            ("Thrombin (LVPR↓GS)", "@thrombin_site (Thrombin [50..=55])"),
        ] {
            let mut ch = minimal_chain(1);
            ch.cleavage_profile.as_mut().expect("cp").protease_site = Some(prot_site.to_owned());
            ch.liability_motifs = vec![motif.to_owned()];
            let mut r = single_chain_report(ch);
            push_chain_pass(&mut r, 1, AuditDiagnosticCode::CleavableTagDetected);
            let res = check_report_coherence(&r);
            assert_eq!(res.len(), 1, "expected violation for {prot_site} / {motif}");
            assert_eq!(
                res[0].kind,
                CoherenceViolationKind::UncaughtInternalTagProtease
            );
        }
    }

    #[test]
    fn rule5_synthesized_variant_induces_isoelectric_crash_positive_and_already_crashing_baseline()
    {
        // Positive: safe wt_cropped_core -> mutagenic variant pushes pI into [6.90, 7.90]
        let mut chain = minimal_chain(1);
        chain.recommended_variants = vec![
            make_variant("wt_cropped_core", 8.75, 2.5),
            make_variant("pross_aggressive", 7.40, 0.2),
        ];
        let v = check_report_coherence(&single_chain_report(chain));
        assert_eq!(v.len(), 1);
        assert_eq!(
            v[0].kind,
            CoherenceViolationKind::SynthesizedVariantInducesIsoelectricCrash
        );

        // Positive: steep-titration crash (pI = 7.10, Z = -2.0) also caught via BufferZoneVerdict!
        let mut chain_steep = minimal_chain(1);
        chain_steep.recommended_variants = vec![
            make_variant("wt_cropped_core", 5.80, -6.0),
            make_variant("serp_crystallography", 7.10, -2.0),
        ];
        let v_steep = check_report_coherence(&single_chain_report(chain_steep));
        assert_eq!(v_steep.len(), 1);
        assert_eq!(
            v_steep[0].kind,
            CoherenceViolationKind::SynthesizedVariantInducesIsoelectricCrash
        );

        // Negative: baseline is already IsoelectricCrash -> variant in crash zone is not newly induced
        let mut chain_already = minimal_chain(1);
        chain_already.buffer_audit = Some(IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi: 7.35,
            net_charge_ph74: -0.2,
            ..IsoelectricBufferAuditDto::default()
        });
        chain_already.recommended_variants = vec![make_variant("cys_scrubbed", 7.35, -0.2)];
        assert!(check_report_coherence(&single_chain_report(chain_already)).is_empty());
    }

    #[test]
    fn rule6_linker_pass_on_hydrophobic_collapse() {
        let mut chain = minimal_chain(1);
        chain.inter_domain_linkers.push(InterDomainLinkerAuditDto {
            span: span(40, 49),
            sequence: "VLVLGSLVLI".to_owned(),
            linker_class: LinkerClass::HydrophobicCollapseRisk,
            protease_liability: None,
            end_to_end_distance_a: None,
            is_geometrically_strained: false,
        });
        // Span-exact raw pre-finalization check
        let raw_pass = ConstructDiagnosticItemDto::for_chain(
            &chain,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::CleavageAndTermini,
            Some(span(40, 49)),
            AuditDiagnosticCode::InterDomainLinkerPass,
            "Inter-domain linker pass".to_owned(),
        );
        let raw_v = check_raw_linker_pass_on_hydrophobic_collapse(&[chain.clone()], &[raw_pass]);
        assert_eq!(raw_v.len(), 1);
        assert_eq!(
            raw_v[0].kind,
            CoherenceViolationKind::LinkerPassOnHydrophobicCollapse
        );

        // Normalized wire check: catches both missing liability issue and spurious chain pass
        let mut rep = single_chain_report(chain);
        push_chain_pass(&mut rep, 1, AuditDiagnosticCode::InterDomainLinkerPass);
        let v = check_report_coherence(&rep);
        assert!(!v.is_empty());
        assert!(
            v.iter()
                .all(|x| x.kind == CoherenceViolationKind::LinkerPassOnHydrophobicCollapse)
        );
    }

    #[test]
    fn rule7_n_degron_hrv3c_contradiction() {
        let chain = minimal_chain(1);
        let mut rep = single_chain_report(chain);
        rep.issues.push(
            AuditIssueDto::for_chain(
                1,
                AuditIssueSeverity::Info,
                ConstructDiagnosticCategory::CleavageAndTermini,
                Some(span(1, 2)),
                AuditDiagnosticCode::NDegronHalfLifeRisk,
                "Uninitiated cropped insert begins with destabilizing residue; prepend Met-Gly or use TEV/HRV-3C."
                    .to_owned(),
            )
            .with_remediation(
                "Use TEV (ENLYFQ|G) leaving a stabilizing Gly scar (avoid HRV-3C, which leaves a Gly-Pro GID4 Pro/N-degron).",
            ),
        );
        let v = check_report_coherence(&rep);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].kind, CoherenceViolationKind::NDegronHrv3cContradiction);
    }

    #[test]
    fn rule8_dms_scored_inside_stripped_tag_covers_singles_and_doubles() {
        let mut chain = minimal_chain(1);
        let cp = chain.cleavage_profile.as_mut().expect("cp");
        cp.cleavage_pos = Some(pos(14));
        cp.mature_span = Some(span(15, 120));
        let mut rep = single_chain_report(chain);
        rep.dms_window = Some(WindowedDmsReport {
            target: DmsWindowTarget::Construct { span: span(1, 25) },
            centroid_span: None,
            window_cols: 10,
            evaluated_single_mutants: 1,
            evaluated_double_mutants: 1,
            mutable_columns_count: 10,
            locked_columns_count: 0,
            locked_columns_hex: Some(String::new()),
            fitness_source: None,
            top_single_mutants: vec![DmsSingleMutantEntry {
                rank: 1,
                centroid_col: Some(CentroidCol1::new(5).expect("col")),
                construct_pos: Some(pos(10)),
                wt_aa: 'H',
                mut_aa: 'A',
                mutation_code: "H10A".to_owned(),
                composite_score: 0.5,
                delta_log_odds: 0.5,
                epistatic_penalty: 0.0,
                ultraconserved: false,
            }],
            top_double_mutants: vec![DmsDoubleMutantEntry {
                rank: 1,
                centroid_col_i: CentroidCol1::new(5).expect("col"),
                construct_pos_i: Some(pos(12)),
                wt_i: 'Q',
                mut_i: 'G',
                centroid_col_j: CentroidCol1::new(18).expect("col"),
                construct_pos_j: Some(pos(20)),
                wt_j: 'A',
                mut_j: 'V',
                mutation_code: "Q12G+A20V".to_owned(),
                composite_score: 0.7,
                delta_log_odds: 0.6,
                epistatic_synergy: 0.1,
                mutual_info_apc_bits: 0.25,
            }],
        });

        let v = check_report_coherence(&rep);
        assert_eq!(
            v.len(),
            2,
            "must flag both offending single and double mutants: {v:?}"
        );
        assert!(
            v.iter()
                .all(|x| x.kind == CoherenceViolationKind::DmsScoredInsideStrippedTag)
        );

        // Moving all positions inside mature_span (15..=120) clears violations.
        let dms = rep.dms_window.as_mut().expect("dms");
        dms.top_single_mutants[0].construct_pos = Some(pos(15));
        dms.top_double_mutants[0].construct_pos_i = Some(pos(16));
        assert!(check_report_coherence(&rep).is_empty());
    }
}
