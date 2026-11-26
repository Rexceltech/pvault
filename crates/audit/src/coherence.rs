//! Pure, Zero-I/O Cross-Diagnostic Coherence Oracle (`pvault_audit::coherence`).
//!
//! Validates that a finalized [`ConstructAuditReportDto`] obeys all 17 cross-diagnostic biological
//! and structural consistency invariants without mutating state or performing any I/O.

use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainViabilityDto, ConstructAuditReportDto,
    ConstructDiagnosticItemDto, ConstructDomainSource, DiagnosticActionKind, SharedPdbAssemblyDto,
    SynthesizedConstructVariantDto,
};
use crate::multimer::{ChainConflictCompartment, classify_chain_conflict_compartment};
use pvault_core::biophysics::{
    BufferZoneVerdict, ConstructDiagnosticSeverity, LinkerClass, TerminalTagKind,
    classify_buffer_zone_ph74,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};
use std::collections::HashSet;

/// Minimum per-subunit 1D sequence identity (`>= 80%`) required for a shared PDB assembly mapping
/// to constitute a verified experimental co-complex subunit anchor.
const VERIFIED_COCOMPLEX_MIN_PCT_ID: u8 = 80;

/// Minimum excised domain residues (`>= 20 aa`) on a trimmed terminus for a soluble-core crop to
/// constitute an illegal domain bisection (`CoherenceViolationKind::CropBisectsIntactDomain`).
const CROP_DOMAIN_BISECTION_MIN_EXCISED_AA: u16 = 20;

/// Window-level Trevino–Derewenda (2007) mean `SAP-8Å` hydrophobicity threshold matching
/// `pvault_3d::hse::rescue::evaluate_serp_window` (`mean_sap >= 0.65`).
const TREVINO_GUARD_MEAN_SAP_THRESHOLD: f32 = 0.65;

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
    /// `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE` or `SIGNAL_PEPTIDE_IN_CYTOSOLIC` emits a
    /// `strip_signal` `action_payload` whose 1-based start exceeds `signal_peptide_cleavage_pos + 1`.
    StripSignalExceedsCleavagePos = 9,
    /// `soluble_core_crop.crop_applied == true` recommends a span cutting strictly inside an intact
    /// domain entry by `>= 20 aa` on a trimmed terminus (honoring `INV-W1B-SP-CLAMP-1` for
    /// whole-precursor `[1..=seq_len]` `PfamPdom` envelopes).
    CropBisectsIntactDomain = 10,
    /// `soluble_core_crop.crop_applied == true` on a 100%-disordered chain (`longest_idr >= seq_len`)
    /// whose post-crop `recommended_span` still contains zero non-IDR folded core.
    CropLeavesAllIdr = 11,
    /// `serp_crystallography` synthesized variant breaches the two-regime Trevino–Derewenda (2007)
    /// solubility guard (`mean_sap_8a >= 0.65` window guard or `trevino_solubility_guarded`
    /// per-residue guard).
    SerpVariantIgnoresTrevinoGuard = 12,
    /// `COH-TAG-SOL-1`: `CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW` emitted at `Warning`/`Error`
    /// severity (or advising fusing an enhancer) on a chain carrying an attached solubility-enhancing
    /// fusion partner (scoped on `post_crop` strictly to enhancers retained inside `recommended_span`).
    SolubilityLowWarningWithEnhancerTag = 13,
    /// `COH-CROP-FRAME-2`: `soluble_core_crop` frame accounting mismatch
    /// (`recommended_span.len() + trimmed_n + trimmed_c != seq_len`) or `wt_cropped_core.mature_span`
    /// escaping `wt_cropped_core.crop_span`.
    CropSpanFrameAccountingMismatch = 14,
    /// `COH-COF-REDOX-3`: `@free_dithiol_cx2c` emitted in `liability_motifs` while both endpoints
    /// (`start` and `end`) are proven 3D redox-occupied (disulfide-bridged or metal-coordinated)
    /// in `surface_audit`.
    FreeDithiolOnOccupied3dCys = 15,
    /// `COH-DMS-LOCK-4`: `dms_window.top_single_mutants` or `top_double_mutants` contains a mutant
    /// on a locked (`ultraconserved` or `locked_columns_hex`) column.
    DmsMutantOnLockedColumn = 16,
    /// `COH-COF-CONTACT-5`: `violations[]` marks `in_cofactor_contact == true` on a chain whose
    /// `cofactors` list is empty or whose cofactor check was skipped (`COFACTOR_CHECK_SKIPPED`).
    ViolationCofactorContactWithoutCofactor = 17,
    /// `COH-SECRETED-NDEGRON`: `cleavage_profile.{mature_n_degron, n_degron_summary}` leaked on a
    /// chain where cytosolic N-degron auditing was skipped (`N_DEGRON_SKIPPED` or `Secreted` intent).
    SecretedOrMembraneNDegronLeaked = 18,
    /// `COH-NO-DANGLING-PASS-REF`: `issues[]` or `post_crop.issues[]` prose (`message` or
    /// `remediation`) references a stripped `*_PASS` [`AuditDiagnosticCode`] wire token.
    DanglingPassCodeReference = 19,
    /// `COH-HOST-ECOLI-NGLYC`: Under `effective_host == EColi`, non-Cytosolic reports emitted
    /// eukaryotic `SECRETED_N_GLYCOSYLATION`/`SECRETED_NGLYC_PASS` or active remediation advised
    /// mammalian-only leaders/carriers/cell lines (`IgK`, `human serum albumin`, `HEK293`, `CHO`, `GnTI-`).
    EcoliSecretedEukaryoticNglyc = 20,
    /// `COH-HOST-NON-ECOLI-PROTSOL`: Under `!effective_host.runs_ecoli_protein_sol(intent)`,
    /// report emitted `CYTOSOLIC_EXPRESSION_SOLUBILITY_{LOW,MODERATE,PASS}` or non-`None`
    /// `protein_sol_score`, or under `!effective_host.is_ecoli()` active remediation advised
    /// *E. coli*-only tags/temperatures/operons/strains (`His6-MBP`, `His6-SUMO`, `His6-Trx`,
    /// `16–18 °C`, `16-18 °C`, `SHuffle`, `Origami`, `isc/suf`).
    HostMismatchedProteinSolOrProkaryoticAdvice = 21,
    /// `COH-HOST-NDEGRON-MISMATCH`: Under `effective_host == EColi`, `N_DEGRON_HALF_LIFE_RISK`
    /// leaked eukaryotic `GID4`/`Pro/N-degron`/`Eukaryotic t1/2`/`Euk:` or `n_degron_summary`
    /// leaked `:destabilizing_euk`; under eukaryotic hosts, `N_DEGRON_HALF_LIFE_RISK` leaked
    /// `E. coli t1/2`/`E. coli:`/`ClpS` or `n_degron_summary` leaked `:destabilizing_ecoli`.
    HostMismatchedNDegron = 22,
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

/// Audits `report` against all 22 cross-diagnostic coherence invariants in a pure, zero-I/O pass.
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
    check_strip_signal_exceeds_cleavage_pos(report, &mut violations);
    check_crop_bisects_intact_domain(report, &mut violations);
    check_crop_leaves_all_idr(report, &mut violations);
    check_serp_variant_ignores_trevino_guard(report, &mut violations);
    check_solubility_low_warning_with_enhancer_tag(report, &mut violations);
    check_crop_span_frame_accounting(report, &mut violations);
    check_free_dithiol_on_occupied_3d_cys(report, &mut violations);
    check_dms_mutant_on_locked_column(report, &mut violations);
    check_violation_cofactor_contact_without_cofactor(report, &mut violations);
    check_secreted_or_membrane_n_degron_leaked(report, &mut violations);
    check_dangling_pass_code_references(report, &mut violations);
    check_ecoli_secreted_nglyc_and_mammalian_leaks(report, &mut violations);
    check_host_protein_sol_and_prokaryotic_remediation(report, &mut violations);
    check_host_mismatched_n_degron(report, &mut violations);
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

/// Parses a one-click `"<start>:<end>"` 1-based coordinate payload, returning `None` on malformed
/// or inverted payloads.
#[inline]
fn parse_action_span_payload(payload: &str) -> Option<(u16, u16)> {
    let (s_raw, e_raw) = payload.trim().split_once(':')?;
    let start: u16 = s_raw.trim().parse().ok()?;
    let end: u16 = e_raw.trim().parse().ok()?;
    if start == 0 || start > end {
        return None;
    }
    Some((start, end))
}

#[inline]
fn resolve_chain_sp_cleavage_pos(chain: &ChainViabilityDto) -> Option<ConstructPos1> {
    chain.signal_peptide_cleavage_pos.or_else(|| {
        chain
            .soluble_core_crop
            .as_ref()
            .and_then(|crop| crop.signal_peptide_cleavage_pos)
    })
}

/// Rule 9: `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE` or `SIGNAL_PEPTIDE_IN_CYTOSOLIC` must not emit a
/// `strip_signal` `action_payload` whose 1-based start exceeds `signal_peptide_cleavage_pos + 1`.
fn check_strip_signal_exceeds_cleavage_pos(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for diag in &report.issues {
        if !matches!(
            diag.code,
            AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide
                | AuditDiagnosticCode::SignalPeptideInCytosolic
        ) || diag.action_kind != Some(DiagnosticActionKind::StripSignal)
        {
            continue;
        }
        let Some(payload) = diag.action_payload.as_deref() else {
            continue;
        };
        let Some((payload_start, payload_end)) = parse_action_span_payload(payload) else {
            continue;
        };
        let Some(cid) = diag.chain_id else {
            continue;
        };
        let Some(chain) = find_chain(report, cid) else {
            continue;
        };
        let Some(sp_pos) = resolve_chain_sp_cleavage_pos(chain) else {
            continue;
        };
        let max_allowed_start = sp_pos.get().saturating_add(1);
        if payload_start > max_allowed_start {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::StripSignalExceedsCleavagePos,
                Some(cid),
                format!(
                    "Chain #{cid} {} strip_signal payload '{payload_start}:{payload_end}' starts at {payload_start}, exceeding signal_peptide_cleavage_pos + 1 ({max_allowed_start})",
                    diag.code.as_str()
                ),
            ));
        }
    }
}

/// Rule 10: `soluble_core_crop.crop_applied == true` must not recommend a span that cuts strictly
/// inside an intact `domains` entry by `>= 20 aa` on a cleaved/trimmed terminus.
///
/// Honors `INV-W1B-SP-CLAMP-1`: whole-precursor `[1..=seq_len]` `PfamPdom` envelopes with a
/// resolved signal peptide measure N-side excision past `signal_peptide_cleavage_pos + 1`.
fn check_crop_bisects_intact_domain(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(crop) = chain.soluble_core_crop.as_ref() else {
            continue;
        };
        if !crop.crop_applied {
            continue;
        }
        let Some(rec) = crop.recommended_span else {
            continue;
        };
        let sp_pos = resolve_chain_sp_cleavage_pos(chain);
        let rec_start = rec.start_1based();
        let rec_end = rec.end_1based();

        for dom in &chain.domains {
            let dom_start = dom.span.start_1based();
            let dom_end = dom.span.end_1based();
            let is_whole_precursor_pdom = dom.source == ConstructDomainSource::PfamPdom
                && dom_start == 1
                && usize::from(dom_end) >= chain.seq_len;
            let effective_dom_start = if is_whole_precursor_pdom {
                sp_pos.map_or(dom_start, |p| p.get().saturating_add(1))
            } else {
                dom_start
            };
            if effective_dom_start > dom_end {
                continue;
            }
            // Disjoint excluded domains are removed intact rather than bisected.
            if rec_end < effective_dom_start || rec_start > dom_end {
                continue;
            }
            let excised_n = rec_start.saturating_sub(effective_dom_start);
            let excised_c = dom_end.saturating_sub(rec_end);
            if excised_n >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
                || excised_c >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::CropBisectsIntactDomain,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} soluble_core_crop ({rec_start}..={rec_end}) bisects domain '{}' ({dom_start}..={dom_end}, effective_start={effective_dom_start}) excising N={excised_n} aa / C={excised_c} aa",
                        chain.chain_id, dom.label
                    ),
                ));
            }
        }
    }
}

/// Computes exact residue overlap count between `target` and a slice of sorted non-overlapping spans.
fn covered_residues_in_disjoint_spans(target: ConstructSpan1, spans: &[ConstructSpan1]) -> u16 {
    let t_start = target.start_1based();
    let t_end = target.end_1based();
    let mut covered = 0u16;
    for sp in spans {
        let ov_start = t_start.max(sp.start_1based());
        let ov_end = t_end.min(sp.end_1based());
        if ov_start <= ov_end {
            let ov_len = ov_end.saturating_sub(ov_start).saturating_add(1);
            covered = covered.saturating_add(ov_len);
        }
    }
    covered
}

/// Rule 11: `soluble_core_crop.crop_applied == true` must not emit a crop on a 100%-disordered
/// chain (`longest_idr >= seq_len`) whose post-crop span still has zero non-IDR folded core.
fn check_crop_leaves_all_idr(report: &ConstructAuditReportDto, out: &mut Vec<CoherenceViolation>) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() || chain.seq_len == 0 {
            continue;
        }
        if usize::from(chain.longest_idr) < chain.seq_len {
            continue;
        }
        let Some(crop) = chain.soluble_core_crop.as_ref() else {
            continue;
        };
        if !crop.crop_applied {
            continue;
        }
        let Some(rec) = crop.recommended_span else {
            continue;
        };
        let idr_spans = crop.contiguous_idr_union_spans();
        let rec_all_idr = idr_spans.is_empty()
            || covered_residues_in_disjoint_spans(rec, &idr_spans) >= rec.len_u16();
        if rec_all_idr {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::CropLeavesAllIdr,
                Some(chain.chain_id),
                format!(
                    "Chain #{} soluble_core_crop ({}..={}) applied on 100%-IDR chain (longest_idr={}, seq_len={}) leaving zero folded core",
                    chain.chain_id,
                    rec.start_1based(),
                    rec.end_1based(),
                    chain.longest_idr,
                    chain.seq_len
                ),
            ));
        }
    }
}

/// Parses a compact `SERp` substitution token (e.g., `"K10A"`, `"E44A"`, `"Q12T"`).
fn parse_serp_sub_token_short(token: &str) -> Option<(Residue, ConstructPos1, Residue)> {
    let bytes = token.trim().as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    let wt = Residue::from_ascii(*bytes.first()?)?;
    let alt = Residue::from_ascii(*bytes.last()?)?;
    let pos_str = core::str::from_utf8(&bytes[1..bytes.len() - 1]).ok()?;
    let pos_raw: u16 = pos_str.parse().ok()?;
    let pos = ConstructPos1::new(pos_raw)?;
    Some((wt, pos, alt))
}

#[inline]
const fn is_trevino_forbidden_mutation(wt: Residue, alt: Residue) -> bool {
    matches!(wt, Residue::E) || (matches!(wt, Residue::K | Residue::Q) && matches!(alt, Residue::A))
}

fn matching_serp_patches<'a>(
    variant: &SynthesizedConstructVariantDto,
    patches: &'a [pvault_3d::SerpPatchDto],
) -> Vec<&'a pvault_3d::SerpPatchDto> {
    if !variant.mutations_applied.is_empty() {
        let by_muts: Vec<&pvault_3d::SerpPatchDto> = patches
            .iter()
            .filter(|patch| {
                variant
                    .mutations_applied
                    .iter()
                    .any(|m| patch.span.contains(m.expressed_pos))
            })
            .collect();
        if !by_muts.is_empty() {
            return by_muts;
        }
    }
    let eff_span = variant.mature_span.unwrap_or(variant.crop_span);
    let in_span: Vec<&pvault_3d::SerpPatchDto> = patches
        .iter()
        .filter(|patch| {
            patch.span.start_1based() >= eff_span.start_1based()
                && patch.span.end_1based() <= eff_span.end_1based()
        })
        .collect();
    if !in_span.is_empty() {
        return in_span;
    }
    patches.iter().collect()
}

fn check_serp_patch_trevino_regime(
    chain_id: u32,
    variant: &SynthesizedConstructVariantDto,
    patch: &pvault_3d::SerpPatchDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let window_hydrophobic =
        patch.mean_sap_8a.is_finite() && patch.mean_sap_8a >= TREVINO_GUARD_MEAN_SAP_THRESHOLD;

    if window_hydrophobic {
        if !patch.trevino_solubility_guarded {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard,
                Some(chain_id),
                format!(
                    "Chain #{chain_id} serp_crystallography patch {}..={} has mean_sap_8a={:.3} (>= {:.2}) with trevino_solubility_guarded=false",
                    patch.span.start_1based(),
                    patch.span.end_1based(),
                    patch.mean_sap_8a,
                    TREVINO_GUARD_MEAN_SAP_THRESHOLD
                ),
            ));
            return;
        }
        let applied_breach = variant.mutations_applied.iter().find(|m| {
            patch.span.contains(m.expressed_pos) && is_trevino_forbidden_mutation(m.wt, m.alt)
        });
        if let Some(m) = applied_breach {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard,
                Some(chain_id),
                format!(
                    "Chain #{chain_id} serp_crystallography applied forbidden mutation '{m}' inside hydrophobic Trevino-guarded patch {}..={} (mean_sap_8a={:.3})",
                    patch.span.start_1based(),
                    patch.span.end_1based(),
                    patch.mean_sap_8a
                ),
            ));
            return;
        }
        let suggested_breach = patch.suggested_substitutions.iter().find(|tok| {
            parse_serp_sub_token_short(tok).is_some_and(|(wt, pos, alt)| {
                patch.span.contains(pos) && is_trevino_forbidden_mutation(wt, alt)
            })
        });
        if let Some(tok) = suggested_breach {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard,
                Some(chain_id),
                format!(
                    "Chain #{chain_id} serp_crystallography hydrophobic patch {}..={} (mean_sap_8a={:.3}) suggests forbidden Trevino substitution '{tok}'",
                    patch.span.start_1based(),
                    patch.span.end_1based(),
                    patch.mean_sap_8a
                ),
            ));
        }
        return;
    }

    if !patch.trevino_solubility_guarded {
        return;
    }

    // Per-residue / max_sap guarded regime (`mean_sap_8a < 0.65 && trevino_solubility_guarded`):
    // `patch.suggested_substitutions` is the authoritative residue-level guard record.
    for m in &variant.mutations_applied {
        if !patch.span.contains(m.expressed_pos) || !is_trevino_forbidden_mutation(m.wt, m.alt) {
            continue;
        }
        let explicitly_authorized = patch
            .suggested_substitutions
            .iter()
            .any(|tok| parse_serp_sub_token_short(tok) == Some((m.wt, m.expressed_pos, m.alt)));
        if !explicitly_authorized {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard,
                Some(chain_id),
                format!(
                    "Chain #{chain_id} serp_crystallography applied '{m}' inside per-residue Trevino-guarded patch {}..={} without matching patch.suggested_substitutions",
                    patch.span.start_1based(),
                    patch.span.end_1based()
                ),
            ));
            return;
        }
    }
}

/// Rule 12: `serp_crystallography` synthesized variants must obey the two-regime Trevino–Derewenda
/// (2007) solubility guard (`mean_sap_8a >= 0.65` window guard and `trevino_solubility_guarded`
/// per-residue guard).
fn check_serp_variant_ignores_trevino_guard(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(rescue) = chain.construct_rescue.as_ref() else {
            continue;
        };
        if rescue.serp_patches.is_empty() {
            continue;
        }
        for variant in &chain.recommended_variants {
            if variant.variant_id != "serp_crystallography" {
                continue;
            }
            for patch in matching_serp_patches(variant, &rescue.serp_patches) {
                check_serp_patch_trevino_regime(chain.chain_id, variant, patch, out);
            }
        }
    }
}

/// Rule 13 (`COH-TAG-SOL-1`): `CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW` must never be emitted at
/// `Warning`/`Error` severity (or advise fusing a solubility enhancer) on a chain carrying an
/// attached solubility-enhancing fusion tag; on `post_crop`, applies strictly when the enhancer
/// tag's span is contained within `soluble_core_crop.recommended_span`.
fn check_solubility_low_warning_with_enhancer_tag(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let check_slice = |issues: &[AuditIssueDto],
                       is_post_crop: bool,
                       out: &mut Vec<CoherenceViolation>| {
        for diag in issues {
            if !matches!(
                diag.code,
                AuditDiagnosticCode::CytosolicExpressionSolubilityLow
                    | AuditDiagnosticCode::CytosolicExpressionSolubilityModerate
            ) {
                continue;
            }
            let Some(cid) = diag.chain_id else {
                continue;
            };
            let Some(chain) = find_chain(report, cid) else {
                continue;
            };
            let Some(cp) = chain.cleavage_profile.as_ref() else {
                continue;
            };
            let enhancer = if is_post_crop {
                let Some(rec) = chain
                    .soluble_core_crop
                    .as_ref()
                    .and_then(|c| c.recommended_span)
                else {
                    continue;
                };
                cp.detected_tags
                    .iter()
                    .find(|t| {
                        t.kind.is_solubility_enhancer()
                            && t.span.start_1based() >= rec.start_1based()
                            && t.span.end_1based() <= rec.end_1based()
                    })
                    .map(|t| t.kind.display_label())
            } else {
                cp.attached_solubility_enhancer()
            };
            let Some(enhancer_label) = enhancer else {
                continue;
            };
            let bad_severity = diag.code == AuditDiagnosticCode::CytosolicExpressionSolubilityLow
                && matches!(
                    diag.severity,
                    AuditIssueSeverity::Warning | AuditIssueSeverity::Error
                );
            let bad_remediation = diag.remediation.as_deref().is_some_and(|r| {
                contains_ascii_ci(r, "fuse to an n-terminal solubility enhancer")
                    || contains_ascii_ci(r, "consider 18 °c induction or a cleavable his6-sumo")
            });
            if bad_severity || bad_remediation {
                let slice_label = if is_post_crop { "post_crop" } else { "raw" };
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag,
                    Some(cid),
                    format!(
                        "Chain #{cid} ({slice_label}) carries solubility enhancer {enhancer_label} yet emitted {} at severity '{}'",
                        diag.code.as_str(),
                        diag.severity.as_str()
                    ),
                ));
            }
        }
    };
    check_slice(&report.issues, false, out);
    if let Some(ref pc) = report.post_crop {
        check_slice(&pc.issues, true, out);
    }
}

/// Rule 14 (`COH-CROP-FRAME-2`): Every non-stub chain with `soluble_core_crop.recommended_span`
/// must satisfy exact frame accounting (`rec.len() + trimmed_n + trimmed_c == expected_len`,
/// `rec.start - 1 == trimmed_n`, `expected_len - rec.end == trimmed_c`) and keep
/// `wt_cropped_core.mature_span` contained inside `wt_cropped_core.crop_span`.
fn check_crop_span_frame_accounting(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() || chain.seq_len == 0 {
            continue;
        }
        let Some(crop) = chain.soluble_core_crop.as_ref() else {
            continue;
        };
        let Some(rec) = crop.recommended_span else {
            continue;
        };
        let expected_len =
            u16::try_from(chain.seq_len.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let expected_n = rec.start_1based().saturating_sub(1);
        let expected_c = expected_len.saturating_sub(rec.end_1based());
        let accounted_len = usize::from(rec.len_u16())
            .saturating_add(usize::from(crop.trimmed_n_term_residues))
            .saturating_add(usize::from(crop.trimmed_c_term_residues));
        if accounted_len != usize::from(expected_len)
            || crop.trimmed_n_term_residues != expected_n
            || crop.trimmed_c_term_residues != expected_c
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::CropSpanFrameAccountingMismatch,
                Some(chain.chain_id),
                format!(
                    "Chain #{} soluble_core_crop frame mismatch: recommended_span {}..={} (len {}) + trimmed_n ({}) + trimmed_c ({}) != seq_len ({expected_len})",
                    chain.chain_id,
                    rec.start_1based(),
                    rec.end_1based(),
                    rec.len_u16(),
                    crop.trimmed_n_term_residues,
                    crop.trimmed_c_term_residues
                ),
            ));
        }
        if let Some(wt) = chain
            .recommended_variants
            .iter()
            .find(|v| v.variant_id == "wt_cropped_core")
            && let Some(mat) = wt.mature_span
            && (mat.start_1based() < wt.crop_span.start_1based()
                || mat.end_1based() > wt.crop_span.end_1based())
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::CropSpanFrameAccountingMismatch,
                Some(chain.chain_id),
                format!(
                    "Chain #{} wt_cropped_core mature_span {}..={} escapes crop_span {}..={}",
                    chain.chain_id,
                    mat.start_1based(),
                    mat.end_1based(),
                    wt.crop_span.start_1based(),
                    wt.crop_span.end_1based()
                ),
            ));
        }
    }
}

/// Parses a trailing `[start..=end]` 1-based coordinate span from a formatted liability motif
/// display string such as `"@free_dithiol_cx2c (Free Dithiol CxxC [187..=190])"`.
fn parse_liability_motif_span(motif: &str) -> Option<(u16, u16)> {
    let open = motif.rfind('[')?;
    let rest = &motif[open + 1..];
    let close = rest.find(']')?;
    let inner = &rest[..close];
    let (s_raw, e_raw) = inner.split_once("..=")?;
    let start: u16 = s_raw.trim().parse().ok()?;
    let end: u16 = e_raw.trim().parse().ok()?;
    (start > 0 && start <= end).then_some((start, end))
}

/// Rule 15 (`COH-COF-REDOX-3`): `@free_dithiol_cx2c` must never remain in `liability_motifs`
/// when both thiol endpoints (`start` and `end`) are proven 3D redox-occupied (disulfide-bridged
/// or metal-coordinated) in `surface_audit`.
fn check_free_dithiol_on_occupied_3d_cys(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(sa) = chain.surface_audit.as_ref() else {
            continue;
        };
        let mut occupied: Vec<u16> = Vec::with_capacity(
            sa.disulfide_pairs
                .len()
                .saturating_mul(2)
                .saturating_add(sa.metal_coordinated_residues.len()),
        );
        for p in &sa.disulfide_pairs {
            occupied.push(p.res_i_1based.get());
            occupied.push(p.res_j_1based.get());
        }
        for &m in &sa.metal_coordinated_residues {
            occupied.push(m.get());
        }
        if occupied.is_empty() {
            continue;
        }
        occupied.sort_unstable();
        occupied.dedup();
        for motif in &chain.liability_motifs {
            if !contains_ascii_ci(motif, "@free_dithiol_cx2c") {
                continue;
            }
            let Some((start, end)) = parse_liability_motif_span(motif) else {
                continue;
            };
            if occupied.binary_search(&start).is_ok() && occupied.binary_search(&end).is_ok() {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::FreeDithiolOnOccupied3dCys,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} emitted '{motif}' while both endpoints ({start}, {end}) are occupied in 3D disulfides or metal coordination",
                        chain.chain_id
                    ),
                ));
            }
        }
    }
}

#[inline]
fn parse_locked_columns_hex(hex_opt: Option<&str>) -> Option<u64> {
    let raw = hex_opt?.trim();
    let digits = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(digits, 16).ok()
}

#[inline]
fn is_pos_locked_in_window_mask(pos_1based: u16, span_start_1based: u16, mask: u64) -> bool {
    pos_1based
        .checked_sub(span_start_1based)
        .is_some_and(|bit| bit < 64 && ((mask >> bit) & 1) != 0)
}

/// Rule 16 (`COH-DMS-LOCK-4`): `dms_window` ranked single- and double-mutant recommendations must
/// never touch a locked (`ultraconserved` or `locked_columns_hex`) column in either `Construct` or
/// `Centroid` coordinate frames.
fn check_dms_mutant_on_locked_column(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let Some(ref dms) = report.dms_window else {
        return;
    };
    let locked_mask = parse_locked_columns_hex(dms.locked_columns_hex.as_deref());
    let span_start = dms.target.start_1based();
    let frame = dms.coordinate_frame();
    let chain_id = report.chains.first().map(|c| c.chain_id);

    for m in &dms.top_single_mutants {
        let pos_1based = match frame {
            pvault_core::epistasis::DmsCoordinateFrame::Construct => {
                m.construct_pos.map(ConstructPos1::get)
            }
            pvault_core::epistasis::DmsCoordinateFrame::Centroid => {
                m.centroid_col.map(pvault_core::types::CentroidCol1::get)
            }
        };
        let bit_locked = locked_mask.is_some_and(|mask| {
            pos_1based.is_some_and(|pos| is_pos_locked_in_window_mask(pos, span_start, mask))
        });
        if m.ultraconserved || bit_locked {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::DmsMutantOnLockedColumn,
                chain_id,
                format!(
                    "DMS single mutant '{}' (rank {}, pos={pos_1based:?}, ultraconserved={}) targets a locked column in window starting at {span_start}",
                    m.mutation_code, m.rank, m.ultraconserved
                ),
            ));
        }
    }

    if let Some(mask) = locked_mask {
        for dm in &dms.top_double_mutants {
            let positions = match frame {
                pvault_core::epistasis::DmsCoordinateFrame::Construct => [
                    dm.construct_pos_i.map(ConstructPos1::get),
                    dm.construct_pos_j.map(ConstructPos1::get),
                ],
                pvault_core::epistasis::DmsCoordinateFrame::Centroid => {
                    [Some(dm.centroid_col_i.get()), Some(dm.centroid_col_j.get())]
                }
            };
            if let Some(locked_pos) = positions
                .into_iter()
                .flatten()
                .find(|&pos| is_pos_locked_in_window_mask(pos, span_start, mask))
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::DmsMutantOnLockedColumn,
                    chain_id,
                    format!(
                        "DMS double mutant '{}' (rank {}) targets locked position {locked_pos} in window starting at {span_start}",
                        dm.mutation_code, dm.rank
                    ),
                ));
            }
        }
    }
}

/// Rule 17 (`COH-COF-CONTACT-5`): `violations[]` must never flag `in_cofactor_contact == true` on
/// a chain whose `cofactors` list is empty or whose cofactor audit was skipped
/// (`COFACTOR_CHECK_SKIPPED`).
fn check_violation_cofactor_contact_without_cofactor(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let has_contact_violation = chain.violations.iter().any(|v| v.in_cofactor_contact);
        if !has_contact_violation {
            continue;
        }
        let cofactor_skipped = report
            .checks
            .chain_skipped_has(chain.chain_id, AuditDiagnosticCode::CofactorCheckSkipped);
        if chain.cofactors.is_empty() || cofactor_skipped {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::ViolationCofactorContactWithoutCofactor,
                Some(chain.chain_id),
                format!(
                    "Chain #{} flagged violations[].in_cofactor_contact == true while cofactors.len()={} and COFACTOR_CHECK_SKIPPED={cofactor_skipped}",
                    chain.chain_id,
                    chain.cofactors.len()
                ),
            ));
        }
    }
}

/// Rule 18 (`COH-SECRETED-NDEGRON`): Sequestered `Secreted` / `N_DEGRON_SKIPPED` chains must never
/// leak cytosolic `mature_n_degron` or `n_degron_summary` DTO payloads (`INV-PR3-RW16-NDEGRON-CLEAR-8`).
fn check_secreted_or_membrane_n_degron_leaked(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let n_degron_skipped = report.intent
            == pvault_core::biophysics::ConstructCompartmentIntent::Secreted
            || report
                .checks
                .chain_skipped_has(chain.chain_id, AuditDiagnosticCode::NDegronSkipped);
        if !n_degron_skipped {
            continue;
        }
        if let Some(cp) = chain.cleavage_profile.as_ref()
            && (cp.mature_n_degron.is_some() || cp.n_degron_summary.is_some())
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::SecretedOrMembraneNDegronLeaked,
                Some(chain.chain_id),
                format!(
                    "Chain #{} leaked cytosolic cleavage_profile N-degron payload while intent='{}' / N_DEGRON_SKIPPED is active",
                    chain.chain_id,
                    report.intent.as_str()
                ),
            ));
        }
    }
}

fn find_dangling_pass_code_token(text: &str) -> Option<AuditDiagnosticCode> {
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if tok.ends_with("_PASS")
            && let Some(code) = AuditDiagnosticCode::from_str_token(tok)
        {
            return Some(code);
        }
    }
    None
}

/// Rule 19 (`COH-NO-DANGLING-PASS-REF`): Active `issues[]` and `post_crop.issues[]` prose must
/// never direct users to stripped `*_PASS` diagnostic codes (`INV-PR3-RW9-INLINE-COLYSIS-PH-6`).
fn check_dangling_pass_code_references(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let post_issues = report
        .post_crop
        .as_ref()
        .map_or(&[][..], |pc| pc.issues.as_slice());
    for (slice_label, issues) in [
        ("raw", report.issues.as_slice()),
        ("post_crop", post_issues),
    ] {
        for diag in issues {
            if let Some(code) = find_dangling_pass_code_token(&diag.message) {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::DanglingPassCodeReference,
                    diag.chain_id,
                    format!(
                        "{slice_label} {} message references stripped pass code {}",
                        diag.code.as_str(),
                        code.as_str()
                    ),
                ));
            }
            if let Some(ref rem) = diag.remediation
                && let Some(code) = find_dangling_pass_code_token(rem)
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::DanglingPassCodeReference,
                    diag.chain_id,
                    format!(
                        "{slice_label} {} remediation references stripped pass code {}",
                        diag.code.as_str(),
                        code.as_str()
                    ),
                ));
            }
        }
    }
}

const ECOLI_FORBIDDEN_MAMMALIAN_TOKENS: [&str; 8] = [
    "igk",
    "cd33",
    "fc/hsa",
    "hsa",
    "human serum albumin",
    "hek293",
    "cho",
    "gnti-",
];

const NON_ECOLI_FORBIDDEN_PROKARYOTIC_TOKENS: [&str; 8] = [
    "his6-mbp",
    "his6-sumo",
    "his6-trx",
    "16–18 °c",
    "16-18 °c",
    "shuffle",
    "origami",
    "isc/suf",
];

fn find_forbidden_token<'a>(text: &str, tokens: &[&'a str]) -> Option<&'a str> {
    tokens.iter().copied().find(|&tok| {
        if matches!(tok, "cho" | "igk" | "cd33" | "hsa") {
            contains_ascii_word_ci(text, tok)
        } else {
            contains_ascii_ci(text, tok)
        }
    })
}

/// Rule 20 (`COH-HOST-ECOLI-NGLYC`, `INV-HOST-SCI-5`): Under `effective_host == EColi`,
/// non-Cytosolic reports must never emit eukaryotic N-glyc diagnostics/passes, and active
/// remediation across any intent must never advise mammalian-only leaders/carriers/cell lines.
fn check_ecoli_secreted_nglyc_and_mammalian_leaks(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let effective_host = report.host.resolve_effective(report.intent);
    if !effective_host.is_ecoli() {
        return;
    }
    let post_issues = report
        .post_crop
        .as_ref()
        .map_or(&[][..], |pc| pc.issues.as_slice());
    let post_checks = report.post_crop.as_ref().map(|pc| &pc.checks);
    for (slice_label, issues, checks) in [
        ("raw", report.issues.as_slice(), Some(&report.checks)),
        ("post_crop", post_issues, post_checks),
    ] {
        if report.intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
            for diag in issues {
                if diag.code == AuditDiagnosticCode::SecretedNGlycosylation {
                    out.push(CoherenceViolation::new(
                        CoherenceViolationKind::EcoliSecretedEukaryoticNglyc,
                        diag.chain_id,
                        format!(
                            "{slice_label} emitted SECRETED_N_GLYCOSYLATION under effective_host=EColi (intent='{}')",
                            report.intent.as_str()
                        ),
                    ));
                }
            }
            if let Some(chk) = checks {
                for entry in &chk.chain_passed {
                    if entry
                        .codes
                        .contains(&AuditDiagnosticCode::SecretedNglycPass)
                    {
                        out.push(CoherenceViolation::new(
                            CoherenceViolationKind::EcoliSecretedEukaryoticNglyc,
                            Some(entry.chain_id),
                            format!(
                                "{slice_label} emitted SECRETED_NGLYC_PASS under effective_host=EColi (intent='{}')",
                                report.intent.as_str()
                            ),
                        ));
                    }
                }
            }
        }
        for diag in issues {
            if let Some(ref rem) = diag.remediation
                && let Some(tok) = find_forbidden_token(rem, &ECOLI_FORBIDDEN_MAMMALIAN_TOKENS)
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::EcoliSecretedEukaryoticNglyc,
                    diag.chain_id,
                    format!(
                        "{slice_label} {} remediation advised mammalian-only '{tok}' under effective_host=EColi",
                        diag.code.as_str()
                    ),
                ));
            }
        }
    }
}

/// Rule 21a (`COH-HOST-NON-ECOLI-PROTSOL`, `INV-HOST-SCI-5`): Enforces *E. coli* `Protein-Sol`
/// abstention whenever `!effective_host.runs_ecoli_protein_sol(intent)`.
fn check_host_protein_sol_gate(
    report: &ConstructAuditReportDto,
    effective_host: pvault_core::biophysics::EffectiveExpressionHost,
    post_issues: &[AuditIssueDto],
    post_checks: Option<&crate::dto::AuditChecksSummaryDto>,
    out: &mut Vec<CoherenceViolation>,
) {
    if effective_host.runs_ecoli_protein_sol(report.intent) {
        return;
    }
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_none() && chain.protein_sol_score.is_some() {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::HostMismatchedProteinSolOrProkaryoticAdvice,
                Some(chain.chain_id),
                format!(
                    "Chain #{} populated protein_sol_score under ({}, {}) outside Cytosolic × EColi",
                    chain.chain_id,
                    report.intent.as_str(),
                    effective_host.as_str()
                ),
            ));
        }
    }
    for (slice_label, issues, checks) in [
        ("raw", report.issues.as_slice(), Some(&report.checks)),
        ("post_crop", post_issues, post_checks),
    ] {
        for diag in issues {
            if matches!(
                diag.code,
                AuditDiagnosticCode::CytosolicExpressionSolubilityLow
                    | AuditDiagnosticCode::CytosolicExpressionSolubilityModerate
            ) {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::HostMismatchedProteinSolOrProkaryoticAdvice,
                    diag.chain_id,
                    format!(
                        "{slice_label} emitted {} under ({}, {}) outside Cytosolic × EColi",
                        diag.code.as_str(),
                        report.intent.as_str(),
                        effective_host.as_str()
                    ),
                ));
            }
        }
        if let Some(chk) = checks {
            for entry in &chk.chain_passed {
                if entry
                    .codes
                    .contains(&AuditDiagnosticCode::CytosolicExpressionSolubilityPass)
                {
                    out.push(CoherenceViolation::new(
                        CoherenceViolationKind::HostMismatchedProteinSolOrProkaryoticAdvice,
                        Some(entry.chain_id),
                        format!(
                            "{slice_label} emitted CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS under ({}, {}) outside Cytosolic × EColi",
                            report.intent.as_str(),
                            effective_host.as_str()
                        ),
                    ));
                }
            }
        }
    }
}

/// Rule 21 (`COH-HOST-NON-ECOLI-PROTSOL`, `INV-HOST-SCI-5`): Enforces *E. coli* `Protein-Sol`
/// abstention whenever `!effective_host.runs_ecoli_protein_sol(intent)` and forbids *E. coli*-only
/// tag/temperature/operon/strain remediation whenever `!effective_host.is_ecoli()`.
fn check_host_protein_sol_and_prokaryotic_remediation(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let effective_host = report.host.resolve_effective(report.intent);
    let post_issues = report
        .post_crop
        .as_ref()
        .map_or(&[][..], |pc| pc.issues.as_slice());
    let post_checks = report.post_crop.as_ref().map(|pc| &pc.checks);
    check_host_protein_sol_gate(report, effective_host, post_issues, post_checks, out);

    if effective_host.is_ecoli() {
        return;
    }
    for (slice_label, issues) in [
        ("raw", report.issues.as_slice()),
        ("post_crop", post_issues),
    ] {
        for diag in issues {
            if let Some(ref rem) = diag.remediation
                && let Some(tok) =
                    find_forbidden_token(rem, &NON_ECOLI_FORBIDDEN_PROKARYOTIC_TOKENS)
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::HostMismatchedProteinSolOrProkaryoticAdvice,
                    diag.chain_id,
                    format!(
                        "{slice_label} {} remediation advised E. coli-only '{tok}' under effective_host={}",
                        diag.code.as_str(),
                        effective_host.display_label()
                    ),
                ));
            }
        }
    }
}

const ECOLI_FORBIDDEN_NDEGRON_TOKENS: [&str; 4] =
    ["gid4", "pro/n-degron", "eukaryotic t1/2", "euk:"];

const EUK_FORBIDDEN_NDEGRON_TOKENS: [&str; 3] = ["e. coli t1/2", "e. coli:", "clps"];

/// Rule 22 (`COH-HOST-NDEGRON-MISMATCH`, `INV-HOST-SCI-5`): Verifies `N_DEGRON_HALF_LIFE_RISK`
/// prose and `cleavage_profile.n_degron_summary` tokens strictly match `effective_host`.
fn check_host_mismatched_n_degron(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let effective_host = report.host.resolve_effective(report.intent);
    if effective_host.is_unspecified() {
        return;
    }
    let post_issues = report
        .post_crop
        .as_ref()
        .map_or(&[][..], |pc| pc.issues.as_slice());
    let (forbidden_prose, forbidden_suffix): (&[&str], &str) = if effective_host.is_ecoli() {
        (&ECOLI_FORBIDDEN_NDEGRON_TOKENS, ":destabilizing_euk")
    } else {
        (&EUK_FORBIDDEN_NDEGRON_TOKENS, ":destabilizing_ecoli")
    };
    for (slice_label, issues) in [
        ("raw", report.issues.as_slice()),
        ("post_crop", post_issues),
    ] {
        for diag in issues {
            if diag.code != AuditDiagnosticCode::NDegronHalfLifeRisk {
                continue;
            }
            if let Some(tok) = find_forbidden_token(&diag.message, forbidden_prose) {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::HostMismatchedNDegron,
                    diag.chain_id,
                    format!(
                        "{slice_label} N_DEGRON_HALF_LIFE_RISK message leaked '{tok}' under effective_host={}",
                        effective_host.display_label()
                    ),
                ));
            }
            if let Some(ref rem) = diag.remediation
                && let Some(tok) = find_forbidden_token(rem, forbidden_prose)
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::HostMismatchedNDegron,
                    diag.chain_id,
                    format!(
                        "{slice_label} N_DEGRON_HALF_LIFE_RISK remediation leaked '{tok}' under effective_host={}",
                        effective_host.display_label()
                    ),
                ));
            }
        }
    }
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        if let Some(summary) = chain
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.n_degron_summary.as_deref())
            && summary.ends_with(forbidden_suffix)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::HostMismatchedNDegron,
                Some(chain.chain_id),
                format!(
                    "Chain #{} cleavage_profile.n_degron_summary ('{summary}') leaked cross-host status under effective_host={}",
                    chain.chain_id,
                    effective_host.display_label()
                ),
            ));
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
        let mut chain_b = chain;
        chain_b.protein_sol_score = None;
        let mut rep_b = single_chain_report(chain_b);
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
        chain_c.protein_sol_score = None;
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
        let mut chain = minimal_chain(1);
        chain.protein_sol_score = None;
        let mut rep = single_chain_report(chain);
        rep.host = pvault_core::biophysics::ExpressionHost::Mammalian;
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

    #[test]
    fn rule9_strip_signal_exceeds_cleavage_pos_positive_and_negative() {
        let mut chain = minimal_chain(1);
        chain.seq_len = 154;
        chain.has_signal_peptide = true;
        chain.signal_peptide_cleavage_pos = Some(pos(25));

        // Positive: MHHHHHH-Lysozyme 4-aa overshoot (`30:154` > `25 + 1 = 26`).
        let mut chain_sec = chain.clone();
        chain_sec.protein_sol_score = None;
        let mut rep = single_chain_report(chain_sec);
        rep.intent = ConstructCompartmentIntent::Secreted;
        rep.issues.push(
            AuditIssueDto::for_chain(
                1,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::TopologyAndIntent,
                Some(span(1, 25)),
                AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide,
                "Misordered tag before signal peptide".to_owned(),
            )
            .with_action(DiagnosticActionKind::StripSignal, "30:154"),
        );
        let v = check_report_coherence(&rep);
        assert_eq!(v.len(), 1);
        assert_eq!(
            v[0].kind,
            CoherenceViolationKind::StripSignalExceedsCleavagePos
        );

        // Positive: SignalPeptideInCytosolic overshoot (`27:154` > `26`).
        let mut rep_cyto = single_chain_report(chain);
        rep_cyto.issues.push(
            AuditIssueDto::for_chain(
                1,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::TopologyAndIntent,
                Some(span(1, 25)),
                AuditDiagnosticCode::SignalPeptideInCytosolic,
                "SP retained under cytosolic intent".to_owned(),
            )
            .with_action(DiagnosticActionKind::StripSignal, "27:154"),
        );
        let v_cyto = check_report_coherence(&rep_cyto);
        assert_eq!(v_cyto.len(), 1);
        assert_eq!(
            v_cyto[0].kind,
            CoherenceViolationKind::StripSignalExceedsCleavagePos
        );

        // Negative: Exact boundary `26:154` (`cleavage_pos + 1`) passes cleanly.
        rep.issues[0].action_payload = Some("26:154".to_owned());
        assert!(check_report_coherence(&rep).is_empty());

        // Negative: Malformed payload does not panic and does not false-positive.
        rep.issues[0].action_payload = Some("bad_payload".to_owned());
        assert!(check_report_coherence(&rep).is_empty());
    }

    #[test]
    fn rule10_crop_bisects_intact_domain_positive_negative_and_whole_precursor_sp() {
        use crate::dto::ConstructDomainSpanDto;
        use pvault_core::biophysics::SolubleCoreCropDto;

        // Positive: CYP3A4 PF00067 (38..=493) sliced at 242..=503 (excises 204 aa).
        let mut cyp = minimal_chain(1);
        cyp.seq_len = 503;
        cyp.domains.push(ConstructDomainSpanDto {
            span: span(38, 493),
            source: ConstructDomainSource::PfamPdom,
            label: "PF00067".to_owned(),
        });
        cyp.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(242, 503)),
            crop_applied: true,
            trimmed_n_term_residues: 241,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        let v_cyp = check_report_coherence(&single_chain_report(cyp.clone()));
        assert_eq!(v_cyp.len(), 1);
        assert_eq!(
            v_cyp[0].kind,
            CoherenceViolationKind::CropBisectsIntactDomain
        );

        let set_crop_start = |ch: &mut ChainViabilityDto, start1: u16, end1: u16| {
            let crop = ch.soluble_core_crop.as_mut().expect("crop");
            crop.recommended_span = Some(span(start1, end1));
            crop.trimmed_n_term_residues = start1 - 1;
        };

        // Negative: Clean terminal-TM crop `28..=503` leaves PF00067 intact.
        set_crop_start(&mut cyp, 28, 503);
        assert!(check_report_coherence(&single_chain_report(cyp.clone())).is_empty());

        // Negative: Small 19-aa fuzz (< 20 aa) inside domain passes cleanly; exact 20 aa fails.
        set_crop_start(&mut cyp, 57, 503);
        assert!(check_report_coherence(&single_chain_report(cyp.clone())).is_empty());
        set_crop_start(&mut cyp, 58, 503);
        assert_eq!(
            check_report_coherence(&single_chain_report(cyp.clone())).len(),
            1
        );

        // Negative: Disjoint second domain excluded intact (multi-domain receptor ectodomain crop).
        let mut rtk = minimal_chain(1);
        rtk.seq_len = 700;
        rtk.domains = vec![
            ConstructDomainSpanDto {
                span: span(30, 400),
                source: ConstructDomainSource::PfamPdom,
                label: "PF_ECTO".to_owned(),
            },
            ConstructDomainSpanDto {
                span: span(460, 690),
                source: ConstructDomainSource::PfamPdom,
                label: "PF_KINASE".to_owned(),
            },
        ];
        rtk.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(25, 410)),
            crop_applied: true,
            trimmed_n_term_residues: 24,
            trimmed_c_term_residues: 290,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        assert!(check_report_coherence(&single_chain_report(rtk)).is_empty());

        // Negative (INV-W1B-SP-CLAMP-1): Whole-precursor [1..=seq_len] PfamPdom envelope with
        // pure 25-aa SP excision (`26..=220`) passes cleanly, while cutting 20 aa past SP (`46..=220`) fails.
        let mut hormone = minimal_chain(1);
        hormone.seq_len = 220;
        hormone.has_signal_peptide = true;
        hormone.signal_peptide_cleavage_pos = Some(pos(25));
        hormone.domains.push(ConstructDomainSpanDto {
            span: span(1, 220),
            source: ConstructDomainSource::PfamPdom,
            label: "PF00103".to_owned(),
        });
        hormone.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(26, 220)),
            crop_applied: true,
            trimmed_n_term_residues: 25,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: Some(pos(25)),
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        assert!(check_report_coherence(&single_chain_report(hormone.clone())).is_empty());
        {
            let crop = hormone.soluble_core_crop.as_mut().expect("crop");
            crop.recommended_span = Some(span(46, 220));
            crop.trimmed_n_term_residues = 45;
        }
        let v_hormone = check_report_coherence(&single_chain_report(hormone));
        assert_eq!(v_hormone.len(), 1);
        assert_eq!(
            v_hormone[0].kind,
            CoherenceViolationKind::CropBisectsIntactDomain
        );
    }

    #[test]
    fn rule11_crop_leaves_all_idr_positive_and_negative() {
        use pvault_core::biophysics::{
            DisorderSpanProvenance, SolubleCoreCropDto, TopologySpanDto, TopologySpanKind,
        };

        // Positive: 100%-IDR chain (Tau-like) cropped to 244..=372 while full chain is IDR.
        let mut tau = minimal_chain(1);
        tau.seq_len = 758;
        tau.longest_idr = 758;
        tau.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(244, 372)),
            crop_applied: true,
            trimmed_n_term_residues: 243,
            trimmed_c_term_residues: 386,
            signal_peptide_cleavage_pos: None,
            topology_spans: vec![TopologySpanDto {
                kind: TopologySpanKind::LowComplexityIdr,
                span: span(1, 758),
                peak_score: 0.9,
                provenance: Some(DisorderSpanProvenance::Fallback1d),
                oligomer_state: None,
                heptad_stutters: None,
            }],
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        let v_tau = check_report_coherence(&single_chain_report(tau.clone()));
        assert_eq!(v_tau.len(), 1);
        assert_eq!(v_tau[0].kind, CoherenceViolationKind::CropLeavesAllIdr);

        // Positive: empty topology_spans with longest_idr >= seq_len also catches all-IDR crop.
        let mut tau_empty_spans = tau.clone();
        tau_empty_spans
            .soluble_core_crop
            .as_mut()
            .expect("crop")
            .topology_spans
            .clear();
        assert_eq!(
            check_report_coherence(&single_chain_report(tau_empty_spans)).len(),
            1
        );

        // Negative: crop abstained (`crop_applied == false`) on 100%-IDR chain passes cleanly.
        tau.soluble_core_crop.as_mut().expect("crop").crop_applied = false;
        assert!(check_report_coherence(&single_chain_report(tau.clone())).is_empty());

        // Negative: partial IDR chain (`longest_idr < seq_len`) cropping IDR tail away passes cleanly.
        tau.longest_idr = 200;
        tau.soluble_core_crop.as_mut().expect("crop").crop_applied = true;
        assert!(check_report_coherence(&single_chain_report(tau)).is_empty());
    }

    fn make_serp_test_report(
        patch: pvault_3d::SerpPatchDto,
        muts: Vec<crate::dto::VariantMutationDto>,
    ) -> ConstructAuditReportDto {
        let mut ch = minimal_chain(1);
        ch.construct_rescue = Some(ConstructRescueReportDto {
            pross_rescue_mutations: Vec::new(),
            serp_patches: vec![patch],
            rescue_note: None,
            pross_rescue_source: None,
        });
        let mut v = make_variant("serp_crystallography", 5.5, -4.0);
        v.mutations_applied = muts;
        v.mutation_count = u16::try_from(v.mutations_applied.len()).expect("len");
        ch.recommended_variants = vec![v];
        single_chain_report(ch)
    }

    #[test]
    fn rule12_serp_trevino_guard_hydrophilic_and_mixed_regimes() {
        use crate::dto::VariantMutationDto;
        use pvault_3d::SerpPatchDto;

        // 1. Hydrophilic unguarded regime (mean_sap < 0.65, guarded=false) with canonical K/E/Q -> A: PASS.
        let rep_hydrophilic = make_serp_test_report(
            SerpPatchDto {
                span: span(40, 44),
                motif: "KEQKK".to_owned(),
                mean_hse_up: 3.0,
                mean_sap_8a: 0.25,
                mean_shannon_entropy_bits: 1.8,
                trevino_solubility_guarded: false,
                suggested_substitutions: vec!["K40A".to_owned(), "E41A".to_owned()],
            },
            vec![
                VariantMutationDto {
                    expressed_pos: pos(40),
                    wt: Residue::K,
                    alt: Residue::A,
                },
                VariantMutationDto {
                    expressed_pos: pos(41),
                    wt: Residue::E,
                    alt: Residue::A,
                },
            ],
        );
        assert!(check_report_coherence(&rep_hydrophilic).is_empty());

        // 2. Per-residue mixed-guard regime (mean_sap < 0.65, guarded=true):
        //    K40A authorized by suggested_substitutions (E42 retained) -> PASS.
        let mixed_patch = SerpPatchDto {
            span: span(40, 42),
            motif: "KGE".to_owned(),
            mean_hse_up: 2.0,
            mean_sap_8a: 0.45,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: true,
            suggested_substitutions: vec!["K40A".to_owned()],
        };
        let rep_mixed_ok = make_serp_test_report(
            mixed_patch.clone(),
            vec![VariantMutationDto {
                expressed_pos: pos(40),
                wt: Residue::K,
                alt: Residue::A,
            }],
        );
        assert!(check_report_coherence(&rep_mixed_ok).is_empty());

        //    Mutating retained E42 -> A without suggested_substitutions authorization -> FAIL.
        let rep_mixed_bad_e = make_serp_test_report(
            mixed_patch,
            vec![
                VariantMutationDto {
                    expressed_pos: pos(40),
                    wt: Residue::K,
                    alt: Residue::A,
                },
                VariantMutationDto {
                    expressed_pos: pos(42),
                    wt: Residue::E,
                    alt: Residue::A,
                },
            ],
        );
        let v_mixed = check_report_coherence(&rep_mixed_bad_e);
        assert_eq!(v_mixed.len(), 1);
        assert_eq!(
            v_mixed[0].kind,
            CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard
        );

        //    Downgrading guarded K40S to K40A -> FAIL.
        let rep_downgrade = make_serp_test_report(
            SerpPatchDto {
                span: span(40, 43),
                motif: "KEQK".to_owned(),
                mean_hse_up: 3.0,
                mean_sap_8a: 0.50,
                mean_shannon_entropy_bits: 1.8,
                trevino_solubility_guarded: true,
                suggested_substitutions: vec!["K40S".to_owned(), "Q42T".to_owned()],
            },
            vec![VariantMutationDto {
                expressed_pos: pos(40),
                wt: Residue::K,
                alt: Residue::A,
            }],
        );
        assert_eq!(check_report_coherence(&rep_downgrade).len(), 1);
    }

    #[test]
    fn rule12_serp_trevino_guard_window_hydrophobic_and_summary_abstention() {
        use crate::dto::VariantMutationDto;
        use pvault_3d::SerpPatchDto;

        // 1. Window-level hydrophobic regime (mean_sap >= 0.65): guarded=true with polar K->S, Q->T -> PASS.
        let rep_win_ok = make_serp_test_report(
            SerpPatchDto {
                span: span(50, 53),
                motif: "KEQK".to_owned(),
                mean_hse_up: 3.0,
                mean_sap_8a: 0.72,
                mean_shannon_entropy_bits: 1.8,
                trevino_solubility_guarded: true,
                suggested_substitutions: vec!["K50S".to_owned(), "Q52T".to_owned()],
            },
            vec![
                VariantMutationDto {
                    expressed_pos: pos(50),
                    wt: Residue::K,
                    alt: Residue::S,
                },
                VariantMutationDto {
                    expressed_pos: pos(52),
                    wt: Residue::Q,
                    alt: Residue::T,
                },
            ],
        );
        assert!(check_report_coherence(&rep_win_ok).is_empty());

        // 2. mean_sap >= 0.65 with guarded=false -> FAIL.
        let rep_win_unguarded = make_serp_test_report(
            SerpPatchDto {
                span: span(50, 53),
                motif: "KEQK".to_owned(),
                mean_hse_up: 3.0,
                mean_sap_8a: 0.65,
                mean_shannon_entropy_bits: 1.8,
                trevino_solubility_guarded: false,
                suggested_substitutions: vec!["K50S".to_owned()],
            },
            vec![VariantMutationDto {
                expressed_pos: pos(50),
                wt: Residue::K,
                alt: Residue::S,
            }],
        );
        let v_unguarded = check_report_coherence(&rep_win_unguarded);
        assert_eq!(v_unguarded.len(), 1);
        assert_eq!(
            v_unguarded[0].kind,
            CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard
        );

        // 3. mean_sap >= 0.65, guarded=true, yet applied E51A -> FAIL.
        let rep_win_bad_mut = make_serp_test_report(
            SerpPatchDto {
                span: span(50, 53),
                motif: "KEQK".to_owned(),
                mean_hse_up: 3.0,
                mean_sap_8a: 0.80,
                mean_shannon_entropy_bits: 1.8,
                trevino_solubility_guarded: true,
                suggested_substitutions: vec!["K50S".to_owned()],
            },
            vec![VariantMutationDto {
                expressed_pos: pos(51),
                wt: Residue::E,
                alt: Residue::A,
            }],
        );
        assert_eq!(check_report_coherence(&rep_win_bad_mut).len(), 1);

        // 4. Summary mode (`construct_rescue == None`) abstains cleanly.
        let mut ch_summary = minimal_chain(1);
        ch_summary.construct_rescue = None;
        ch_summary.recommended_variants = vec![make_variant("serp_crystallography", 5.5, -4.0)];
        assert!(check_report_coherence(&single_chain_report(ch_summary)).is_empty());
    }

    #[test]
    fn rule13_solubility_low_warning_with_enhancer_tag_positive_negative_and_post_crop_scoping() {
        use crate::dto::{AuditChecksSummaryDto, PostCropDeltaDto};
        use pvault_core::biophysics::{
            CleavageMatureProfileDto, DetectedTerminalTagDto, SolubleCoreCropDto, TagTerminus,
            TerminalTagKind,
        };

        let mk_crop = |rec: ConstructSpan1| SolubleCoreCropDto {
            recommended_span: Some(rec),
            crop_applied: true,
            trimmed_n_term_residues: rec.start_1based() - 1,
            trimmed_c_term_residues: 450 - rec.end_1based(),
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        };
        let mk_enhancer_chain = |rec_span: Option<ConstructSpan1>| {
            let mut ch = minimal_chain(1);
            ch.seq_len = 450;
            ch.cleavage_profile = Some(CleavageMatureProfileDto {
                detected_tags: vec![DetectedTerminalTagDto {
                    kind: TerminalTagKind::Mbp,
                    terminus: TagTerminus::NTerm,
                    span: span(1, 200),
                }],
                ..CleavageMatureProfileDto::default()
            });
            ch.soluble_core_crop = rec_span.map(mk_crop);
            ch
        };
        let mk_sol_issue = |sev: AuditIssueSeverity, rem: &str| {
            AuditIssueDto::for_chain(
                1,
                sev,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                None,
                AuditDiagnosticCode::CytosolicExpressionSolubilityLow,
                "Low predicted solubility".to_owned(),
            )
            .with_remediation(rem)
        };

        // 1. Positive: Warning on raw report when MBP enhancer is attached -> violation.
        let mut rep_warn = single_chain_report(mk_enhancer_chain(None));
        rep_warn.issues.push(mk_sol_issue(
            AuditIssueSeverity::Warning,
            "Post-cleavage precipitation risk after MBP removal.",
        ));
        let v1 = check_report_coherence(&rep_warn);
        assert_eq!(v1.len(), 1);
        assert_eq!(
            v1[0].kind,
            CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag
        );

        // 2. Positive: Info severity with stale "Fuse to an N-terminal solubility enhancer" remediation -> violation.
        let mut rep_stale = single_chain_report(mk_enhancer_chain(None));
        rep_stale.issues.push(mk_sol_issue(
            AuditIssueSeverity::Info,
            "Fuse to an N-terminal solubility enhancer (His6-MBP).",
        ));
        assert_eq!(
            check_report_coherence(&rep_stale)[0].kind,
            CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag
        );

        // 3. Negative: Info severity + post-cleavage remediation passes cleanly.
        let mut rep_ok = single_chain_report(mk_enhancer_chain(None));
        rep_ok.issues.push(mk_sol_issue(
            AuditIssueSeverity::Info,
            "Monitor post-cleavage precipitation after MBP removal.",
        ));
        assert!(check_report_coherence(&rep_ok).is_empty());

        // 4. Post-crop scoping: when crop EXCISES MBP (`221..=450`), Warning in `post_crop` is VALID.
        let mut rep_excised = single_chain_report(mk_enhancer_chain(Some(span(221, 450))));
        rep_excised.post_crop = Some(PostCropDeltaDto {
            issues: vec![mk_sol_issue(AuditIssueSeverity::Warning, "Excised MBP.")],
            resolved_codes: Vec::new(),
            checks: AuditChecksSummaryDto::default(),
            evaluated_chain_ids: vec![1],
        });
        assert!(check_report_coherence(&rep_excised).is_empty());

        // 5. Post-crop scoping: when crop RETAINS MBP (`1..=435`), Warning in `post_crop` MUST FAIL.
        let mut rep_retained = single_chain_report(mk_enhancer_chain(Some(span(1, 435))));
        rep_retained.post_crop = Some(PostCropDeltaDto {
            issues: vec![mk_sol_issue(AuditIssueSeverity::Warning, "Retained MBP.")],
            resolved_codes: Vec::new(),
            checks: AuditChecksSummaryDto::default(),
            evaluated_chain_ids: vec![1],
        });
        assert_eq!(
            check_report_coherence(&rep_retained)[0].kind,
            CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag
        );
    }

    #[test]
    fn rule14_crop_span_frame_accounting_mismatch_positive_and_negative() {
        use pvault_core::biophysics::SolubleCoreCropDto;

        // 1. Positive: silent tag deletion (`recommended_span: 227..=435`, `trimmed_n: 0`, `trimmed_c: 15`, `seq_len: 450`).
        let mut ch = minimal_chain(1);
        ch.seq_len = 450;
        ch.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(227, 435)),
            crop_applied: true,
            trimmed_n_term_residues: 0,
            trimmed_c_term_residues: 15,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        let v1 = check_report_coherence(&single_chain_report(ch.clone()));
        assert_eq!(v1.len(), 1);
        assert_eq!(
            v1[0].kind,
            CoherenceViolationKind::CropSpanFrameAccountingMismatch
        );

        // 2. Negative: cloneable crop preserving GST (`1..=435`, `trimmed_n: 0`, `trimmed_c: 15`) + valid `wt_cropped_core`.
        ch.soluble_core_crop = Some(SolubleCoreCropDto {
            recommended_span: Some(span(1, 435)),
            crop_applied: true,
            trimmed_n_term_residues: 0,
            trimmed_c_term_residues: 15,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        });
        let mut wt_crop = make_variant("wt_cropped_core", 6.2, -3.0);
        wt_crop.crop_span = span(1, 435);
        wt_crop.mature_span = Some(span(227, 435));
        ch.recommended_variants = vec![wt_crop];
        assert!(check_report_coherence(&single_chain_report(ch.clone())).is_empty());

        // 3. Positive: `wt_cropped_core.mature_span` escapes `crop_span` -> violation.
        ch.recommended_variants[0].mature_span = Some(span(227, 450));
        let v3 = check_report_coherence(&single_chain_report(ch));
        assert_eq!(v3.len(), 1);
        assert_eq!(
            v3[0].kind,
            CoherenceViolationKind::CropSpanFrameAccountingMismatch
        );
    }

    #[test]
    fn rule15_free_dithiol_on_occupied_3d_cys_positive_and_negative() {
        use crate::dto::ChainSurfaceAuditDto;
        use pvault_3d::DisulfideCysPairDto;

        let make_sa =
            |pairs: Vec<DisulfideCysPairDto>, metals: Vec<ConstructPos1>| ChainSurfaceAuditDto {
                max_sap_8a: 0.0,
                folded_surface_residues_count: 100,
                disulfide_pairs: pairs,
                disulfide_pairs_total_count: 1,
                interchain_disulfide_cysteines_count: 0,
                exposed_free_cysteines: Vec::new(),
                exposed_free_cysteines_total_count: 0,
                buried_free_cysteines_count: 0,
                metal_coordinated_cysteines_count: u16::try_from(metals.len()).unwrap_or(0),
                metal_coordinated_residues: metals,
                protected_interface_residues_count: 0,
                template_accession: None,
                template_source: None,
                template_coverage_pct: None,
                projected_domains: Vec::new(),
            };

        // 1. Positive (disulfide-occupied endpoints 187 & 190 -> violation)
        let mut ch_ss = minimal_chain(1);
        ch_ss.liability_motifs =
            vec!["@free_dithiol_cx2c (Free Dithiol CxxC [187..=190])".to_owned()];
        ch_ss.surface_audit = Some(make_sa(
            vec![
                DisulfideCysPairDto {
                    res_i_1based: ConstructPos1::new(187).expect("pos"),
                    res_j_1based: ConstructPos1::new(201).expect("pos"),
                    cb_distance_a: 3.9,
                    ca_distance_a: 5.5,
                },
                DisulfideCysPairDto {
                    res_i_1based: ConstructPos1::new(190).expect("pos"),
                    res_j_1based: ConstructPos1::new(210).expect("pos"),
                    cb_distance_a: 4.0,
                    ca_distance_a: 5.6,
                },
            ],
            Vec::new(),
        ));
        let v_ss = check_report_coherence(&single_chain_report(ch_ss));
        assert_eq!(v_ss.len(), 1);
        assert_eq!(
            v_ss[0].kind,
            CoherenceViolationKind::FreeDithiolOnOccupied3dCys
        );

        // 2. Positive (metal-coordinated endpoints 48 & 51 -> violation)
        let mut ch_met = minimal_chain(1);
        ch_met.liability_motifs =
            vec!["@free_dithiol_cx2c (Free Dithiol CxxC [48..=51])".to_owned()];
        ch_met.surface_audit = Some(make_sa(
            Vec::new(),
            vec![
                ConstructPos1::new(48).expect("pos"),
                ConstructPos1::new(51).expect("pos"),
            ],
        ));
        let v_met = check_report_coherence(&single_chain_report(ch_met));
        assert_eq!(v_met.len(), 1);
        assert_eq!(
            v_met[0].kind,
            CoherenceViolationKind::FreeDithiolOnOccupied3dCys
        );

        // 3. Negative (only one endpoint occupied -> genuinely free dithiol half, allowed)
        let mut ch_half = minimal_chain(1);
        ch_half.liability_motifs =
            vec!["@free_dithiol_cx2c (Free Dithiol CxxC [48..=51])".to_owned()];
        ch_half.surface_audit = Some(make_sa(
            Vec::new(),
            vec![ConstructPos1::new(48).expect("pos")],
        ));
        assert!(check_report_coherence(&single_chain_report(ch_half)).is_empty());
    }

    #[test]
    fn rule16_dms_mutant_on_locked_column_construct_and_centroid() {
        use pvault_core::epistasis::{
            DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget, WindowedDmsReport,
        };
        use pvault_core::types::{CentroidCol1, CentroidColSpan1};

        // Construct frame: span 10..=15, bit 2 (pos 12) locked (`0x4`).
        let mut rep = single_chain_report(minimal_chain(1));
        rep.dms_window = Some(WindowedDmsReport {
            target: DmsWindowTarget::Construct { span: span(10, 15) },
            centroid_span: CentroidColSpan1::from_raw_1based(10, 15),
            window_cols: 6,
            evaluated_single_mutants: 95,
            evaluated_double_mutants: 0,
            mutable_columns_count: 5,
            locked_columns_count: 1,
            locked_columns_hex: Some("0x0000000000000004".to_owned()),
            top_single_mutants: vec![DmsSingleMutantEntry {
                rank: 1,
                centroid_col: CentroidCol1::new(12),
                construct_pos: ConstructPos1::new(12),
                wt_aa: 'G',
                mut_aa: 'A',
                mutation_code: "G12A".to_owned(),
                composite_score: 0.5,
                delta_log_odds: 0.5,
                epistatic_penalty: 0.0,
                ultraconserved: false,
            }],
            top_double_mutants: Vec::new(),
            fitness_source: None,
        });
        let v1 = check_report_coherence(&rep);
        assert_eq!(v1.len(), 1);
        assert_eq!(v1[0].kind, CoherenceViolationKind::DmsMutantOnLockedColumn);

        // Mutable position 13 (bit 3) passes cleanly.
        if let Some(dms) = rep.dms_window.as_mut() {
            dms.top_single_mutants[0].construct_pos = ConstructPos1::new(13);
            dms.top_single_mutants[0].centroid_col = CentroidCol1::new(13);
            dms.top_single_mutants[0].mutation_code = "A13V".to_owned();
        }
        assert!(check_report_coherence(&rep).is_empty());

        // Centroid frame double mutant touching locked bit 0 (col 20) triggers violation.
        rep.dms_window = Some(WindowedDmsReport {
            target: DmsWindowTarget::Centroid {
                span: CentroidColSpan1::from_raw_1based(20, 25).expect("cspan"),
            },
            centroid_span: CentroidColSpan1::from_raw_1based(20, 25),
            window_cols: 6,
            evaluated_single_mutants: 95,
            evaluated_double_mutants: 10,
            mutable_columns_count: 5,
            locked_columns_count: 1,
            locked_columns_hex: Some("0x0000000000000001".to_owned()),
            top_single_mutants: Vec::new(),
            top_double_mutants: vec![DmsDoubleMutantEntry {
                rank: 1,
                centroid_col_i: CentroidCol1::new(20).expect("col"),
                construct_pos_i: None,
                wt_i: 'G',
                mut_i: 'A',
                centroid_col_j: CentroidCol1::new(23).expect("col"),
                construct_pos_j: None,
                wt_j: 'L',
                mut_j: 'V',
                mutation_code: "G20A+L23V".to_owned(),
                composite_score: 0.4,
                delta_log_odds: 0.2,
                epistatic_synergy: 0.2,
                mutual_info_apc_bits: 0.3,
            }],
            fitness_source: None,
        });
        let v2 = check_report_coherence(&rep);
        assert_eq!(v2.len(), 1);
        assert_eq!(v2[0].kind, CoherenceViolationKind::DmsMutantOnLockedColumn);
    }

    #[test]
    fn rule17_violation_cofactor_contact_without_cofactor_positive_and_negative() {
        use crate::dto::{
            CofactorAnnotationDto, CofactorProvenance, ConstructColumnViolationDto,
            ConstructDefectKind, SkippedCheckDto,
        };
        use pvault_core::types::{CentroidCol1, CofactorClass};
        use pvault_query::reader::ViolationSeverityTier;

        let mk_viol = |in_contact: bool| ConstructColumnViolationDto {
            centroid_col_1based: CentroidCol1::new(17).expect("col"),
            conserved_residue: "T".to_owned(),
            shannon_entropy_bits: 0.3,
            clade_occupancy: 0.98,
            in_cofactor_contact: in_contact,
            defect_kind: ConstructDefectKind::Substituted,
            query_pos_1based: ConstructPos1::new(17),
            actual_residue: Some("A".to_owned()),
            severity_tier: ViolationSeverityTier::ConservativeWarning,
        };

        // 1. Positive: `in_cofactor_contact == true` with `cofactors: []` -> violation.
        let mut ch = minimal_chain(1);
        ch.violations = vec![mk_viol(true)];
        let v1 = check_report_coherence(&single_chain_report(ch.clone()));
        assert_eq!(v1.len(), 1);
        assert_eq!(
            v1[0].kind,
            CoherenceViolationKind::ViolationCofactorContactWithoutCofactor
        );

        // 2. Negative: backed by a verified cofactor and NOT skipped -> clean.
        ch.cofactors = vec![CofactorAnnotationDto {
            label: "MG (Mg2+)".to_owned(),
            cofactor_class: CofactorClass::ProstheticMetalOrRedox,
            provenance: CofactorProvenance::PdbHolo,
            verified_3d: true,
            chain_ids: vec![1],
            binding_span: None,
        }];
        let mut rep = single_chain_report(ch);
        assert!(check_report_coherence(&rep).is_empty());

        // 3. Positive: `COFACTOR_CHECK_SKIPPED` present even with a cofactor entry -> violation.
        rep.checks.skipped.push(SkippedCheckDto {
            code: AuditDiagnosticCode::CofactorCheckSkipped,
            chain_id: Some(1),
            reason: "no experimental holo structure".to_owned(),
        });
        let v3 = check_report_coherence(&rep);
        assert_eq!(v3.len(), 1);
        assert_eq!(
            v3[0].kind,
            CoherenceViolationKind::ViolationCofactorContactWithoutCofactor
        );
    }
}
