//! Pure, Zero-I/O Cross-Diagnostic Coherence Oracle (`pvault_audit::coherence`).
//!
//! Validates that a finalized [`ConstructAuditReportDto`] obeys all 17 cross-diagnostic biological
//! and structural consistency invariants without mutating state or performing any I/O.

use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainViabilityDto, ConstructAuditReportDto,
    ConstructDiagnosticItemDto, ConstructDomainSource, ConstructNoveltyStatus,
    DiagnosticActionKind, SharedPdbAssemblyDto, SynthesizedConstructVariantDto,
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
    /// `COH-FITNESS-SCOPE-1` (`INV-PR4-COHERENCE-5`): `construct_fitness.fitness_scope` violated
    /// span bounds, finite `(0, 100]` coverage bounds, or `unscored_out_of_domain_positions`
    /// disjointness / emptiness invariants.
    FitnessScopeInvalid = 23,
    /// `COH-VIOLATION-DOMAIN-ATTR-2` (`INV-PR4-COHERENCE-5`): `violations[].domain_attribution`
    /// carried an empty label, matched the chain's primary `cluster_id`, or referenced an
    /// out-of-bounds `query_pos_1based`.
    ViolationDomainAttributionInvalid = 24,
    /// `COH-PROJ-DOMAINS-1` (`RW-4`): `surface_audit.projected_domains` contained out-of-bounds,
    /// overlapping/unsorted, empty-accession, zero-mapped, or `identity_pct > 100` segment entries.
    ProjectedDomainsInvalid = 25,
    /// `COH-COMPOSITE-3D-2` (`RW-4`): `surface_audit` contained out-of-bounds or inverted Cys
    /// coordinates, truncated-count underflows, `template_coverage_pct > 100`, or missing
    /// `template_accession` on a composite (`projected_domains.len() >= 2`) chain.
    Composite3dSurfaceInconsistent = 26,
    /// `COH-SOLVED-PDB-DRIFT-1` (`RW-3`, `INV-PR1-COHERENCE-FIREWALL-5`): `novelty_status == AlreadySolved`
    /// with a winning experimental PDB assembly/monomer mapping, yet a non-composite, unpinned
    /// chain's experimental `surface_audit.template_accession` belongs to a different PDB entry
    /// without a shared-`mature_len` coverage deficit (`>= 5` pp).
    SolvedPdbTemplateDrift = 27,
    /// `COH-NGLYC-STERIC-CONTRA-2` (`RW-10`, `INV-PR1-COHERENCE-FIREWALL-5`): `SECRETED_NGLYC_PASS`
    /// is present on a chain whose `putative_nglyc_positions` is empty while `liability_motifs`
    /// still carries an active `@n_glycosylation` entry.
    NglycMotifStericContradiction = 28,
    /// `COH-NO-LOCAL-PATH-PROSE` (`RW-9`, `INV-PR2-VAULT-SANITIZE-2`): `report.vault` or any
    /// diagnostic/skip/compartment prose leaked a local host filesystem path or path-prefixed
    /// `.pvault`/`.pvpack` path.
    NoLocalFilesystemPathInProse = 29,
    /// `COH-SP1-TAG-SPACER` (`RW-8`, `INV-PR2-CLEAVAGE-ADT-3`): `NEO_NTERM_PYROGLUTAMATE` advised
    /// inserting a `"Gly-Ser spacer"` or referenced `"after the protease site"` on a chain whose
    /// cleavage mechanism is endogenous Signal Peptidase I.
    SignalPeptidaseTagSpacerContradiction = 30,
    /// `COH-MPNN-3D-CENTROID-PROSE` (`RW-5`, `INV-PR3-COHERENCE-RULE31-8`): `Mpnn3dOnly`
    /// `EVOLUTIONARY_FITNESS_DESTABILIZING` or `Mpnn3dOnly`-origin `EPISTASIS_FITNESS_SKIPPED`
    /// falsely cited `"cluster centroid"` or `"Hopf et al., 2017"` instead of `"3D template"` /
    /// `"Dauparas et al., 2022; ProteinMPNN"`.
    Mpnn3dOnlyClusterCentroidProse = 31,
    /// `COH-HINGE-CYS-SCRUB-1` (`INV-HINGE-CYS-SCRUB-EXCLUSION-3`): `cys_scrubbed` synthesized
    /// variant mutated a native `IgG` core-hinge `C-x(2)-C` cysteine on a chain whose
    /// `EXPOSED_FREE_CYSTEINE_3D` diagnostic explicitly protected native hinge cysteines.
    CysScrubbedMutatesProtectedHingeCys = 32,
    /// `COH-MISSING-MET-SUMO-1` (`INV-MISSING-MET-NDEGRON-RECONCILE-4`): `MISSING_INITIATOR_MET`
    /// recommended flush `SUMO` cleavage (contradicting `N_DEGRON_HALF_LIFE_RISK` `"avoid flush
    /// Ulp1/SUMO"` or Arg/N-degron/Pro destabilization), or recommended bare initiator `Met1` on
    /// an eukaryotic-destabilized (`R,K,L,F,W,Y,I,C,G,P`) insert.
    MissingMetSumoNDegronContradiction = 33,
    /// `COH-VIOLATION-TARGET-CORE-1` (`INV-SEAM-TARGET-CORE-5`): `violations[]` reported a
    /// `query_pos_1based` strictly outside the chain's scar-stripped `target_core_span` (falling
    /// back to `mature_span` or `1..=seq_len`), indicating pre-cleavage affinity tag or protease
    /// scar leakage (`DDDDK`, `IEGR`, `TEV`, `HRV-3C`, `Thrombin`, `SUMO`).
    ViolationOutsideTargetCore = 34,
    /// `COH-FITNESS-UNSCORED-ZERO-1` (`INV-1`): `construct_fitness` reported non-empty
    /// `unscored_out_of_domain_positions` while either `mutated_positions == 0` or every reported
    /// mutation lay in `unscored_out_of_domain_positions` with `|delta_e_total| <= 1e-5` and a
    /// non-abstained `nearly_neutral` / `None` verdict instead of delegating to 3D `Mpnn3dOnly` or
    /// abstaining with `PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN`.
    AllParentMutationsUnscoredZeroDeltaE = 35,
    /// `COH-BATCH-WT-MPNN-ZERO-2` (`INV-2`): `batch_leaderboard` emitted a non-outlier
    /// `BatchRankingMode::ParentAnchored` entry with `mutated_sites == 0` (exact WT match) whose
    /// `mpnn_3d_delta_e` was non-finite or exceeded `1e-4` in magnitude (unanchored raw nats leak).
    BatchWtMpnnNotZero = 36,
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

/// Audits `report` against all 36 cross-diagnostic coherence invariants in a pure, zero-I/O pass.
#[must_use]
pub fn check_report_coherence(report: &ConstructAuditReportDto) -> Vec<CoherenceViolation> {
    check_report_coherence_for_pin(report, crate::ClusterPin::None)
}

/// Audits `report` against all 36 cross-diagnostic coherence invariants honoring explicit user
/// `--cluster-id`/`--family` pin provenance (`INV-SEAM-COH-HOOK-1`, `INV-SEAM-PIN-2`): exempts
/// Rule 27 (`SolvedPdbTemplateDrift`) strictly when `cluster_pin.is_user_explicit()` on a monomer,
/// while enforcing all 36 rules unconditionally on `ClusterPin::None` and
/// `ClusterPin::AutoSeededForSuite(_)`.
#[must_use]
pub fn check_report_coherence_for_pin(
    report: &ConstructAuditReportDto,
    cluster_pin: crate::ClusterPin,
) -> Vec<CoherenceViolation> {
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
    check_fitness_scope_invariants(report, &mut violations);
    check_violation_domain_attribution_invariants(report, &mut violations);
    check_projected_domains_invariants(report, &mut violations);
    check_composite_3d_surface_consistency(report, &mut violations);
    check_solved_pdb_template_drift(report, cluster_pin, &mut violations);
    check_nglyc_motif_steric_contradiction(report, &mut violations);
    check_no_local_filesystem_path_in_prose(report, &mut violations);
    check_signal_peptidase_tag_spacer_contradiction(report, &mut violations);
    check_mpnn_3d_only_cluster_centroid_prose(report, &mut violations);
    check_cys_scrubbed_mutates_protected_hinge_cys(report, &mut violations);
    check_missing_met_sumo_n_degron_contradiction(report, &mut violations);
    check_violations_within_target_core(report, &mut violations);
    check_all_parent_mutations_unscored_zero_delta_e(report, &mut violations);
    check_batch_wt_mpnn_not_zero(report, &mut violations);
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
    use pvault_core::biophysics::{DisorderSpanProvenance, TopologySpanKind};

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
            // Full-precursor domains (both `PfamPdom` and `Domak3d` AFDB models) include the
            // N-terminal signal peptide (`1..=sp_pos`); trimming the signal peptide is never
            // globular domain bisection (`INV-W1B-SP-CLAMP-1`).
            let mut effective_dom_start = if is_whole_precursor_pdom
                || (dom_start == 1 && sp_pos.is_some_and(|p| p.get() < rec_start))
            {
                sp_pos.map_or(dom_start, |p| p.get().saturating_add(1))
            } else {
                dom_start
            };
            let mut effective_dom_end = dom_end;
            // Excising terminal transmembrane anchors or 3D-confirmed (`pLDDT < 50`) disordered
            // tails included inside a full-length family/precursor domain envelope is legitimate
            // ectodomain/IDR trimming, not globular fold bisection.
            for topo in &crop.topology_spans {
                let s = topo.span.start_1based();
                let e = topo.span.end_1based();
                if topo.kind == TopologySpanKind::TransmembraneHelix {
                    if s > rec_end && s <= effective_dom_end {
                        effective_dom_end = s.saturating_sub(1);
                    }
                    if e < rec_start && e >= effective_dom_start {
                        effective_dom_start = e.saturating_add(1);
                    }
                } else if topo.kind == TopologySpanKind::LowComplexityIdr
                    && topo.provenance == Some(DisorderSpanProvenance::Confirmed3d)
                {
                    if s <= effective_dom_start && e >= effective_dom_start {
                        effective_dom_start =
                            effective_dom_start.max(e.saturating_add(1).min(rec_start));
                    }
                    if e >= effective_dom_end && s <= effective_dom_end {
                        effective_dom_end = effective_dom_end.min(s.saturating_sub(1).max(rec_end));
                    }
                }
            }
            if effective_dom_start > effective_dom_end {
                continue;
            }
            // Disjoint excluded domains are removed intact rather than bisected.
            if rec_end < effective_dom_start || rec_start > effective_dom_end {
                continue;
            }
            let excised_n = rec_start.saturating_sub(effective_dom_start);
            let excised_c = effective_dom_end.saturating_sub(rec_end);
            if excised_n >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
                || excised_c >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::CropBisectsIntactDomain,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} soluble_core_crop ({rec_start}..={rec_end}) bisects domain '{}' ({dom_start}..={dom_end}, effective_start={effective_dom_start}, effective_end={effective_dom_end}) excising N={excised_n} aa / C={excised_c} aa",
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
                            "{slice_label} emitted {} under effective_host=EColi (intent='{}')",
                            diag.code.as_str(),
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

/// Rule 23 (`COH-FITNESS-SCOPE-1`, `INV-PR4-COHERENCE-5`): Validates `construct_fitness.fitness_scope`
/// span bounds, finite `(0, 100]` coverage percentage, and `unscored_out_of_domain_positions`
/// disjointness / emptiness invariants.
fn check_fitness_scope_invariants(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(fit) = chain.construct_fitness.as_ref() else {
            continue;
        };
        match fit.fitness_scope {
            Some(pvault_core::epistasis::FitnessScope::DomainScoped {
                scored_span,
                cargo_coverage_pct,
            }) => {
                if usize::from(scored_span.end_1based()) > chain.seq_len
                    || scored_span.start_1based() > scored_span.end_1based()
                {
                    out.push(CoherenceViolation::new(
                        CoherenceViolationKind::FitnessScopeInvalid,
                        Some(chain.chain_id),
                        format!(
                            "Chain #{} DomainScoped scored_span {}..={} exceeds seq_len {}",
                            chain.chain_id,
                            scored_span.start_1based(),
                            scored_span.end_1based(),
                            chain.seq_len
                        ),
                    ));
                }
                if !cargo_coverage_pct.is_finite()
                    || cargo_coverage_pct <= 0.0
                    || cargo_coverage_pct > 100.0
                {
                    out.push(CoherenceViolation::new(
                        CoherenceViolationKind::FitnessScopeInvalid,
                        Some(chain.chain_id),
                        format!(
                            "Chain #{} DomainScoped cargo_coverage_pct ({cargo_coverage_pct}) outside finite (0, 100]",
                            chain.chain_id
                        ),
                    ));
                }
                for &pos in &fit.unscored_out_of_domain_positions {
                    let p = pos.get();
                    if usize::from(p) > chain.seq_len
                        || (p >= scored_span.start_1based() && p <= scored_span.end_1based())
                    {
                        out.push(CoherenceViolation::new(
                            CoherenceViolationKind::FitnessScopeInvalid,
                            Some(chain.chain_id),
                            format!(
                                "Chain #{} unscored out-of-domain pos {p} is out of bounds (seq_len {}) or overlaps scored_span {}..={}",
                                chain.chain_id,
                                chain.seq_len,
                                scored_span.start_1based(),
                                scored_span.end_1based()
                            ),
                        ));
                    }
                }
            }
            Some(pvault_core::epistasis::FitnessScope::WholeCargo) | None => {
                if !fit.unscored_out_of_domain_positions.is_empty() {
                    out.push(CoherenceViolation::new(
                        CoherenceViolationKind::FitnessScopeInvalid,
                        Some(chain.chain_id),
                        format!(
                            "Chain #{} reported {} unscored_out_of_domain_positions under non-DomainScoped fitness_scope",
                            chain.chain_id,
                            fit.unscored_out_of_domain_positions.len()
                        ),
                    ));
                }
            }
        }
    }
}

/// Rule 24 (`COH-VIOLATION-DOMAIN-ATTR-2`, `INV-PR4-COHERENCE-5`): Validates non-primary
/// `violations[].domain_attribution` non-empty label, strict primary-cluster inequality, and
/// `query_pos_1based <= seq_len` bounds.
fn check_violation_domain_attribution_invariants(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        for v in &chain.violations {
            let Some(attr) = v.domain_attribution.as_ref() else {
                continue;
            };
            if attr.label.trim().is_empty() {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ViolationDomainAttributionInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} violation at centroid col {} has empty domain_attribution.label",
                        chain.chain_id, v.centroid_col_1based
                    ),
                ));
            }
            if Some(attr.cluster_id.get()) == chain.cluster_id {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ViolationDomainAttributionInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} violation stamped domain_attribution cluster_id {} matching primary chain.cluster_id",
                        chain.chain_id, attr.cluster_id.get()
                    ),
                ));
            }
            if let Some(qpos) = v.query_pos_1based
                && usize::from(qpos.get()) > chain.seq_len
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ViolationDomainAttributionInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} attributed violation query_pos_1based {} exceeds seq_len {}",
                        chain.chain_id, qpos, chain.seq_len
                    ),
                ));
            }
        }
    }
}

/// Rule 25 (`COH-PROJ-DOMAINS-1`, `RW-4`): Validates `surface_audit.projected_domains` bounds
/// (`1 <= start <= end <= seq_len`), non-empty `template_accession`, `mapped_residues > 0`,
/// `identity_pct <= 100`, and strictly ordered non-overlapping segment spans.
fn check_projected_domains_invariants(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(surf) = chain.surface_audit.as_ref() else {
            continue;
        };
        let mut prev_end: Option<u16> = None;
        for dom in &surf.projected_domains {
            let s1 = dom.query_span.start_1based();
            let e1 = dom.query_span.end_1based();
            if s1 > e1 || usize::from(e1) > chain.seq_len {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ProjectedDomainsInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} projected_domains entry '{}' span {s1}..={e1} exceeds seq_len {}",
                        chain.chain_id, dom.template_accession, chain.seq_len
                    ),
                ));
            }
            if dom.template_accession.trim().is_empty() {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ProjectedDomainsInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} projected_domains span {s1}..={e1} has empty template_accession",
                        chain.chain_id
                    ),
                ));
            }
            if dom.mapped_residues == 0 {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ProjectedDomainsInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} projected_domains '{}' ({s1}..={e1}) has mapped_residues == 0",
                        chain.chain_id, dom.template_accession
                    ),
                ));
            }
            if dom.identity_pct > 100 {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ProjectedDomainsInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} projected_domains '{}' ({s1}..={e1}) has identity_pct {} > 100",
                        chain.chain_id, dom.template_accession, dom.identity_pct
                    ),
                ));
            }
            if let Some(pe) = prev_end
                && s1 <= pe
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ProjectedDomainsInvalid,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} projected_domains '{}' ({s1}..={e1}) overlaps or is unsorted relative to previous end {pe}",
                        chain.chain_id, dom.template_accession
                    ),
                ));
            }
            prev_end = Some(e1);
        }
    }
}

/// Rule 26 (`COH-COMPOSITE-3D-2`, `RW-4`): Validates `surface_audit` Cys coordinate bounds,
/// total-vs-reported count consistency, `template_coverage_pct <= 100`, and composite
/// `template_accession` population when `projected_domains.len() >= 2`.
fn check_composite_3d_surface_consistency(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(surf) = chain.surface_audit.as_ref() else {
            continue;
        };
        for pair in &surf.disulfide_pairs {
            let ri = pair.res_i_1based.get();
            let rj = pair.res_j_1based.get();
            if ri >= rj || usize::from(rj) > chain.seq_len {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::Composite3dSurfaceInconsistent,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} disulfide_pairs entry ({ri}, {rj}) is inverted or exceeds seq_len {}",
                        chain.chain_id, chain.seq_len
                    ),
                ));
            }
        }
        for cys in &surf.exposed_free_cysteines {
            let p = cys.residue_1based.get();
            if usize::from(p) > chain.seq_len {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::Composite3dSurfaceInconsistent,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} exposed_free_cysteines entry {p} exceeds seq_len {}",
                        chain.chain_id, chain.seq_len
                    ),
                ));
            }
        }
        if usize::from(surf.disulfide_pairs_total_count) < surf.disulfide_pairs.len() {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::Composite3dSurfaceInconsistent,
                Some(chain.chain_id),
                format!(
                    "Chain #{} disulfide_pairs_total_count ({}) < disulfide_pairs.len() ({})",
                    chain.chain_id,
                    surf.disulfide_pairs_total_count,
                    surf.disulfide_pairs.len()
                ),
            ));
        }
        if usize::from(surf.exposed_free_cysteines_total_count) < surf.exposed_free_cysteines.len()
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::Composite3dSurfaceInconsistent,
                Some(chain.chain_id),
                format!(
                    "Chain #{} exposed_free_cysteines_total_count ({}) < exposed_free_cysteines.len() ({})",
                    chain.chain_id,
                    surf.exposed_free_cysteines_total_count,
                    surf.exposed_free_cysteines.len()
                ),
            ));
        }
        if let Some(cov) = surf.template_coverage_pct
            && cov > 100
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::Composite3dSurfaceInconsistent,
                Some(chain.chain_id),
                format!(
                    "Chain #{} template_coverage_pct ({cov}) exceeds 100",
                    chain.chain_id
                ),
            ));
        }
        if surf.projected_domains.len() >= 2
            && surf
                .template_accession
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::Composite3dSurfaceInconsistent,
                Some(chain.chain_id),
                format!(
                    "Chain #{} emitted {} projected_domains with empty template_accession",
                    chain.chain_id,
                    surf.projected_domains.len()
                ),
            ));
        }
    }
}

/// Coverage safety margin (percentage points) for Coherence Rule 27 (`5` pp stricter than Phase C's
/// `10` pp promotion band so legitimate coverage-deficit rejections remain strictly exempted).
const RULE27_COVERAGE_DEFICIT_MARGIN_PCT: u8 = 5;

#[inline]
const fn is_bifurcated_builtin_fusion_tag(kind: TerminalTagKind) -> bool {
    matches!(
        kind,
        TerminalTagKind::Mbp
            | TerminalTagKind::Sumo
            | TerminalTagKind::Gst
            | TerminalTagKind::TrxA
            | TerminalTagKind::NusA
            | TerminalTagKind::Gb1
            | TerminalTagKind::Zz
            | TerminalTagKind::DsbA
            | TerminalTagKind::DsbC
            | TerminalTagKind::HaloTag
            | TerminalTagKind::Snap
            | TerminalTagKind::SpyCatcher
    )
}

/// Extracts a canonical 4-character experimental wwPDB stem (`[1-9][A-Za-z0-9]{3}`) from a
/// `ChainSurfaceAuditDto::template_accession` token (`"6K0Y_B"`, `"pdb|5DK3_L/1-214"`, `"3K1K"`).
fn extract_experimental_pdb_stem_4(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("pdb|")
        .or_else(|| trimmed.strip_prefix("PDB|"))
        .unwrap_or(trimmed);
    let before_slash = stripped.split('/').next().unwrap_or(stripped);
    let stem = before_slash
        .split_once('_')
        .map_or(before_slash, |(s, _)| s);
    let b = stem.as_bytes();
    (b.len() == 4
        && b[0].is_ascii_digit()
        && b[0] != b'0'
        && b.iter().all(u8::is_ascii_alphanumeric))
    .then_some(stem)
}

/// Resolves dimensionally homogeneous `(eval_len, cargo_len, mature_len)` denominators for Rule 27
/// directly from `ChainViabilityDto` so both `surf.template_coverage_pct` (`eval_len`) and
/// `mapping.cov_query` (`cargo_len`) project cleanly onto `mature_len` (`INV-PR1-COHERENCE-FIREWALL-5`).
fn resolve_rule27_coverage_denominators(
    chain: &ChainViabilityDto,
) -> Option<(usize, usize, usize)> {
    let seq_len = chain.seq_len;
    if seq_len == 0 {
        return None;
    }
    let cp_opt = chain.cleavage_profile.as_ref();
    let has_builtin_fusion = cp_opt.is_some_and(|cp| {
        cp.detected_tags
            .iter()
            .any(|t| is_bifurcated_builtin_fusion_tag(t.kind))
    });
    let sp_tag_span = cp_opt.and_then(|cp| {
        cp.detected_tags
            .iter()
            .find(|t| t.kind == TerminalTagKind::SignalPeptide)
            .map(|t| t.span)
    });
    let (sp_len, sp_end_1based) = if !chain.has_signal_peptide {
        (0usize, 0u16)
    } else if let Some(sp_span) = sp_tag_span {
        (
            usize::from(sp_span.len_u16()).min(seq_len),
            sp_span.end_1based(),
        )
    } else if let Some(pos) = chain.signal_peptide_cleavage_pos {
        let p = pos.get();
        (usize::from(p).min(seq_len), p)
    } else {
        (0usize, 0u16)
    };
    let core_span = cp_opt.and_then(|cp| cp.target_core_span.or(cp.mature_span));
    let cargo_len = if let Some(sp) = core_span {
        let core_len = usize::from(sp.len_u16()).min(seq_len);
        let add_back_sp = if sp_len > 0 && sp.start_1based() > sp_end_1based {
            sp_len
        } else {
            0
        };
        core_len.saturating_add(add_back_sp).min(seq_len)
    } else if has_builtin_fusion {
        let fusion_len: usize = cp_opt.map_or(0, |cp| {
            cp.detected_tags
                .iter()
                .filter(|t| is_bifurcated_builtin_fusion_tag(t.kind))
                .map(|t| usize::from(t.span.len_u16()))
                .sum()
        });
        seq_len.saturating_sub(fusion_len).max(1)
    } else {
        seq_len
    };
    if cargo_len == 0 {
        return None;
    }
    let eval_len = if has_builtin_fusion {
        cargo_len
    } else {
        seq_len
    };
    let mature_len = if sp_len > 0 && sp_len < cargo_len {
        cargo_len - sp_len
    } else {
        cargo_len
    };
    (mature_len > 0).then_some((eval_len, cargo_len, mature_len))
}

fn rule27_exempted_by_coverage_deficit(
    chain: &ChainViabilityDto,
    surf_cov_opt: Option<u8>,
    mapping_cov_query: u8,
) -> bool {
    let Some(surf_cov) = surf_cov_opt else {
        return false;
    };
    let Some((eval_len, cargo_len, mature_len)) = resolve_rule27_coverage_denominators(chain)
    else {
        return false;
    };
    let norm_surf_cov =
        u8::try_from((usize::from(surf_cov).saturating_mul(eval_len) / mature_len).min(100))
            .unwrap_or(100);
    let norm_map_cov = u8::try_from(
        (usize::from(mapping_cov_query).saturating_mul(cargo_len) / mature_len).min(100),
    )
    .unwrap_or(100);
    norm_map_cov.saturating_add(RULE27_COVERAGE_DEFICIT_MARGIN_PCT) < norm_surf_cov
}

/// Rule 27 (`COH-SOLVED-PDB-DRIFT-1`, `RW-3`, `INV-PR1-COHERENCE-FIREWALL-5`): When
/// `novelty_status == AlreadySolved`, a non-composite, unpinned chain whose `surface_audit` uses
/// an experimental PDB template must match the winning `AlreadySolved` PDB entry unless exempted
/// by a shared-`mature_len` coverage deficit.
fn check_solved_pdb_template_drift(
    report: &ConstructAuditReportDto,
    cluster_pin: crate::ClusterPin,
    out: &mut Vec<CoherenceViolation>,
) {
    if report.novelty_status != ConstructNoveltyStatus::AlreadySolved {
        return;
    }
    if cluster_pin.is_user_explicit() && report.chains.len() == 1 {
        return;
    }
    let Some(top_asm) = report.shared_pdb_assemblies.first() else {
        return;
    };
    if top_asm.pdb_id.len() != 4 {
        return;
    }
    let targets: Vec<(u32, u8)> = if !top_asm.subunit_mappings.is_empty() {
        top_asm
            .subunit_mappings
            .iter()
            .map(|m| (m.query_chain_id, m.cov_query))
            .collect()
    } else if report.chains.len() == 1 {
        vec![(report.chains[0].chain_id, top_asm.max_cov_query)]
    } else {
        return;
    };
    let mut seen_cids: Vec<u32> = Vec::with_capacity(targets.len());
    for (raw_cid, mapping_cov_query) in targets {
        let Some(chain) = find_chain(report, raw_cid) else {
            continue;
        };
        if seen_cids.contains(&chain.chain_id) {
            continue;
        }
        seen_cids.push(chain.chain_id);
        let Some(surf) = chain.surface_audit.as_ref() else {
            continue;
        };
        if surf.projected_domains.len() >= 2
            || surf
                .template_source
                .is_some_and(|src| !src.is_experimental())
        {
            continue;
        }
        let Some(surf_acc) = surf.template_accession.as_deref() else {
            continue;
        };
        let Some(surf_pdb) = extract_experimental_pdb_stem_4(surf_acc) else {
            continue;
        };
        if surf_pdb.eq_ignore_ascii_case(&top_asm.pdb_id) {
            continue;
        }
        if crate::chain_eval::HeaderTemplatePin::classify(&chain.header).0
            != crate::chain_eval::HeaderTemplatePin::Unpinned
        {
            continue;
        }
        if rule27_exempted_by_coverage_deficit(chain, surf.template_coverage_pct, mapping_cov_query)
        {
            continue;
        }
        out.push(CoherenceViolation::new(
            CoherenceViolationKind::SolvedPdbTemplateDrift,
            Some(chain.chain_id),
            format!(
                "Chain #{} surface_audit.template_accession ('{surf_acc}', PDB '{surf_pdb}') drifted from AlreadySolved PDB '{}' without header pin, composite projection, or coverage-deficit exemption",
                chain.chain_id, top_asm.pdb_id
            ),
        ));
    }
}

/// Rule 28 (`COH-NGLYC-STERIC-CONTRA-2`, `RW-10`, `INV-PR1-COHERENCE-FIREWALL-5`):
/// `SECRETED_NGLYC_PASS` must never coexist with an active `@n_glycosylation` entry in
/// `liability_motifs` when `putative_nglyc_positions` is empty.
fn check_nglyc_motif_steric_contradiction(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for entry in &report.checks.chain_passed {
        if !entry
            .codes
            .contains(&AuditDiagnosticCode::SecretedNglycPass)
        {
            continue;
        }
        let Some(chain) = find_chain(report, entry.chain_id) else {
            continue;
        };
        if chain.putative_nglyc_positions.is_empty()
            && chain
                .liability_motifs
                .iter()
                .any(|m| contains_ascii_ci(m, "@n_glycosylation"))
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::NglycMotifStericContradiction,
                Some(chain.chain_id),
                format!(
                    "Chain #{} emitted SECRETED_NGLYC_PASS with empty putative_nglyc_positions while liability_motifs still contains @n_glycosylation",
                    chain.chain_id
                ),
            ));
        }
    }
}

fn vault_label_has_filesystem_path(vault: &str) -> bool {
    let trimmed = vault.trim();
    if trimmed.contains('/') || trimmed.contains('\\') {
        return true;
    }
    if matches!(trimmed.as_bytes(), [drive, b':', ..] if drive.is_ascii_alphabetic()) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.ends_with(".pvault") || lower.ends_with(".pvpack")
}

fn prose_contains_windows_drive_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    for i in 0..bytes.len().saturating_sub(2) {
        if bytes[i].is_ascii_alphabetic() && bytes[i + 1] == b':' {
            let boundary_before = i == 0
                || bytes[i - 1].is_ascii_whitespace()
                || matches!(bytes[i - 1], b'\'' | b'"' | b'(' | b'[' | b'`');
            if !boundary_before {
                continue;
            }
            if matches!(bytes[i + 2], b'\\' | b'/') {
                return true;
            }
            // Drive-prefixed vault filename (e.g. `C:sprot2503.pvault`) without falsely flagging
            // FASTA headers like `'H:Trastuzumab'` or `'A:KRAS'`.
            let rest = &text[i + 2..];
            let token = rest
                .split(|c: char| {
                    c.is_ascii_whitespace() || matches!(c, '\'' | '"' | ')' | ']' | ',' | ';')
                })
                .next()
                .unwrap_or("");
            let lower_tok = token.to_ascii_lowercase();
            if lower_tok.ends_with(".pvault") || lower_tok.ends_with(".pvpack") {
                return true;
            }
        }
    }
    false
}

fn prose_contains_path_prefixed_vault_file(text: &str) -> bool {
    for raw_tok in text.split(|c: char| {
        c.is_ascii_whitespace() || matches!(c, '\'' | '"' | '(' | ')' | '[' | ']' | ',' | ';')
    }) {
        if raw_tok.contains('/') || raw_tok.contains('\\') {
            let lower = raw_tok.to_ascii_lowercase();
            if lower.contains(".pvault") || lower.contains(".pvpack") {
                return true;
            }
        }
    }
    false
}

fn prose_contains_local_filesystem_path(text: &str) -> bool {
    const UNIX_PREFIXES: [&str; 5] = ["/home/", "/Users/", "/var/", "/tmp/", "/data/"];
    UNIX_PREFIXES.iter().any(|p| text.contains(p))
        || prose_contains_windows_drive_path(text)
        || prose_contains_path_prefixed_vault_file(text)
}

fn check_issues_and_skips_for_local_paths(
    issues: &[AuditIssueDto],
    skips: &[crate::dto::SkippedCheckDto],
    scope: &str,
    out: &mut Vec<CoherenceViolation>,
) {
    for issue in issues {
        if prose_contains_local_filesystem_path(&issue.message) {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::NoLocalFilesystemPathInProse,
                issue.chain_id,
                format!(
                    "{scope} issue '{}' message leaks a local filesystem path: '{}'",
                    issue.code.as_str(),
                    issue.message
                ),
            ));
        }
        if let Some(ref rem) = issue.remediation
            && prose_contains_local_filesystem_path(rem)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::NoLocalFilesystemPathInProse,
                issue.chain_id,
                format!(
                    "{scope} issue '{}' remediation leaks a local filesystem path: '{rem}'",
                    issue.code.as_str()
                ),
            ));
        }
    }
    for skip in skips {
        if prose_contains_local_filesystem_path(&skip.reason) {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::NoLocalFilesystemPathInProse,
                skip.chain_id,
                format!(
                    "{scope} skipped check '{}' reason leaks a local filesystem path: '{}'",
                    skip.code.as_str(),
                    skip.reason
                ),
            ));
        }
    }
}

/// Rule 27 (`COH-NO-LOCAL-PATH-PROSE`, `INV-PR2-VAULT-SANITIZE-2`): Rejects raw host filesystem
/// paths in `report.vault`, `compartment_summary`, `issues[]`, `checks.skipped[].reason`, and
/// `post_crop.*`.
fn check_no_local_filesystem_path_in_prose(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    if let Some(ref vault) = report.vault
        && vault_label_has_filesystem_path(vault)
    {
        out.push(CoherenceViolation::new(
            CoherenceViolationKind::NoLocalFilesystemPathInProse,
            None,
            format!("report.vault contains an unsanitized filesystem path or extension: '{vault}'"),
        ));
    }
    if prose_contains_local_filesystem_path(&report.compartment_summary) {
        out.push(CoherenceViolation::new(
            CoherenceViolationKind::NoLocalFilesystemPathInProse,
            None,
            format!(
                "report.compartment_summary leaks a local filesystem path: '{}'",
                report.compartment_summary
            ),
        ));
    }
    check_issues_and_skips_for_local_paths(&report.issues, &report.checks.skipped, "report", out);
    if let Some(ref pc) = report.post_crop {
        check_issues_and_skips_for_local_paths(&pc.issues, &pc.checks.skipped, "post_crop", out);
    }
}

fn is_endogenous_sp1_cleavage(cp: &pvault_core::biophysics::CleavageMatureProfileDto) -> bool {
    matches!(
        cp.n_cleavage_mechanism,
        pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase
    ) || (cp.n_cleavage_mechanism.is_none()
        && cp.protease_site.as_deref() == Some("Signal peptidase I"))
}

/// Rule 28 (`COH-SP1-TAG-SPACER`, `INV-PR2-CLEAVAGE-ADT-3`): Flags `NEO_NTERM_PYROGLUTAMATE`
/// advising an engineered-tag `"Gly-Ser spacer"` or referencing `"after the protease site"` on a
/// chain cleaved solely by endogenous Signal Peptidase I.
fn check_signal_peptidase_tag_spacer_contradiction(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let all_issues = report
        .issues
        .iter()
        .chain(report.post_crop.iter().flat_map(|pc| pc.issues.iter()));
    for issue in all_issues {
        if issue.code != AuditDiagnosticCode::NeoNtermPyroglutamate {
            continue;
        }
        let Some(cid) = issue.chain_id else {
            continue;
        };
        let Some(chain) = find_chain(report, cid) else {
            continue;
        };
        let Some(cp) = chain.cleavage_profile.as_ref() else {
            continue;
        };
        if !is_endogenous_sp1_cleavage(cp) {
            continue;
        }
        let Some(ref rem) = issue.remediation else {
            continue;
        };
        let lower = rem.to_ascii_lowercase();
        if lower.contains("gly-ser spacer") || lower.contains("after the protease site") {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::SignalPeptidaseTagSpacerContradiction,
                Some(cid),
                format!(
                    "Chain #{cid} NEO_NTERM_PYROGLUTAMATE advises engineered tag spacer remediation ('{rem}') on an endogenous Signal Peptidase I cleavage site"
                ),
            ));
        }
    }
}

#[inline]
fn prose_falsely_cites_msa_centroid_or_hopf(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("cluster centroid")
        || lower.contains("hopf et al., 2017")
        || lower.contains("hopf et al. 2017")
}

#[inline]
fn prose_cites_mpnn_or_3d_template(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("3d template") || lower.contains("proteinmpnn") || lower.contains("dauparas")
}

#[inline]
fn is_structural_template_token(acc: &str, is_experimental_source: bool) -> bool {
    is_experimental_source
        || extract_experimental_pdb_stem_4(acc).is_some()
        || acc.starts_with("AF-")
        || acc.starts_with("af-")
}

/// Extracts `'ACC'` immediately following case-insensitive `"cluster centroid "` in `reason`.
fn extract_quoted_cluster_centroid_acc(reason: &str) -> Option<&str> {
    let lower = reason.to_ascii_lowercase();
    let needle = "cluster centroid '";
    let start = lower.find(needle)? + needle.len();
    let rest = reason.get(start..)?;
    let end = rest.find('\'')?;
    let acc = rest.get(..end)?.trim();
    (!acc.is_empty()).then_some(acc)
}

fn skip_reason_is_mpnn_3d_only_origin(
    chain: &crate::dto::ChainViabilityDto,
    skip: &crate::dto::SkippedCheckDto,
    scope_skips: &[crate::dto::SkippedCheckDto],
) -> bool {
    // Proof 1: Chain carries `Mpnn3dOnly` fitness_source directly.
    if chain
        .construct_fitness
        .as_ref()
        .and_then(|f| f.fitness_source)
        == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
    {
        return true;
    }
    // Proof 2: Skip reason itself mixes 3D-template / ProteinMPNN / Dauparas with MSA centroid/Hopf.
    if prose_cites_mpnn_or_3d_template(&skip.reason) {
        return true;
    }
    // Proof 3: Chain lacks an evaluated MSA clade in this scope (no cluster or clade skipped).
    let clade_skipped_in_scope = scope_skips.iter().any(|s| {
        s.code == AuditDiagnosticCode::CladeConservationSkipped && s.chain_id == skip.chain_id
    });
    if chain.cluster_id.is_none() || clade_skipped_in_scope {
        return true;
    }
    // Proof 4: Quoted `'ACC'` after `"cluster centroid "` matches a structurally identifiable `.p3d`
    // template token on `chain` AND differs from `chain.matched_accession` (zero-FPR on UniProt).
    if let Some(quoted_acc) = extract_quoted_cluster_centroid_acc(&skip.reason) {
        let same_as_matched = chain
            .matched_accession
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case(quoted_acc));
        if !same_as_matched {
            let matches_surface_template = chain.surface_audit.as_ref().is_some_and(|sa| {
                sa.template_accession.as_deref().is_some_and(|t| {
                    t.eq_ignore_ascii_case(quoted_acc)
                        && is_structural_template_token(
                            t,
                            sa.template_source
                                .is_some_and(pvault_core::types::StructureSource::is_experimental),
                        )
                })
            });
            let matches_primary_template = chain.primary_template.as_deref().is_some_and(|t| {
                t.eq_ignore_ascii_case(quoted_acc) && is_structural_template_token(t, false)
            });
            if matches_surface_template || matches_primary_template {
                return true;
            }
        }
    }
    false
}

fn check_mpnn_3d_only_prose_in_scope(
    report: &ConstructAuditReportDto,
    issues: &[crate::dto::AuditIssueDto],
    skips: &[crate::dto::SkippedCheckDto],
    scope: &str,
    out: &mut Vec<CoherenceViolation>,
) {
    for issue in issues {
        if issue.code != AuditDiagnosticCode::EvolutionaryFitnessDestabilizing {
            continue;
        }
        let Some(cid) = issue.chain_id else {
            continue;
        };
        let Some(chain) = find_chain(report, cid) else {
            continue;
        };
        if chain
            .construct_fitness
            .as_ref()
            .and_then(|f| f.fitness_source)
            != Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
        {
            continue;
        }
        let bad_msg = prose_falsely_cites_msa_centroid_or_hopf(&issue.message);
        let bad_rem = issue
            .remediation
            .as_deref()
            .is_some_and(prose_falsely_cites_msa_centroid_or_hopf);
        if bad_msg || bad_rem {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse,
                Some(cid),
                format!(
                    "{scope} Chain #{cid} Mpnn3dOnly EVOLUTIONARY_FITNESS_DESTABILIZING falsely cites 'cluster centroid' or 'Hopf et al., 2017': '{}'",
                    issue.message
                ),
            ));
        }
    }
    for skip in skips {
        if skip.code != AuditDiagnosticCode::EpistasisFitnessSkipped
            || !prose_falsely_cites_msa_centroid_or_hopf(&skip.reason)
        {
            continue;
        }
        let Some(cid) = skip.chain_id else {
            continue;
        };
        let Some(chain) = find_chain(report, cid) else {
            continue;
        };
        if skip_reason_is_mpnn_3d_only_origin(chain, skip, skips) {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse,
                Some(cid),
                format!(
                    "{scope} Chain #{cid} Mpnn3dOnly EPISTASIS_FITNESS_SKIPPED falsely cites 'cluster centroid' or 'Hopf et al., 2017': '{}'",
                    skip.reason
                ),
            ));
        }
    }
}

/// Rule 31 (`COH-MPNN-3D-CENTROID-PROSE`, `INV-PR3-COHERENCE-RULE31-8`): Rejects `"cluster centroid"`
/// or `"Hopf et al., 2017"` prose on `Mpnn3dOnly` `EVOLUTIONARY_FITNESS_DESTABILIZING` warnings and
/// observably `Mpnn3dOnly`-origin `EPISTASIS_FITNESS_SKIPPED` entries across both top-level `report`
/// and `report.post_crop`.
fn check_mpnn_3d_only_cluster_centroid_prose(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    check_mpnn_3d_only_prose_in_scope(
        report,
        &report.issues,
        &report.checks.skipped,
        "report",
        out,
    );
    if let Some(ref pc) = report.post_crop {
        check_mpnn_3d_only_prose_in_scope(report, &pc.issues, &pc.checks.skipped, "post_crop", out);
    }
}

fn parse_cys_positions_in_brackets_after(text: &str, anchor: &str) -> Vec<ConstructPos1> {
    let lower = text.to_ascii_lowercase();
    let Some(anchor_idx) = lower.find(anchor) else {
        return Vec::new();
    };
    let tail = &text[anchor_idx..];
    let Some(open) = tail.find('[') else {
        return Vec::new();
    };
    let rest = &tail[open + 1..];
    let Some(close) = rest.find(']') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for tok in rest[..close].split(',') {
        let trimmed = tok.trim();
        if let Some(num_str) = trimmed.strip_prefix("Cys")
            && let Ok(raw) = num_str.parse::<u16>()
            && let Some(pos) = ConstructPos1::new(raw)
        {
            out.push(pos);
        }
    }
    out
}

fn reconstruct_wt_residues_from_variant(
    variant: &SynthesizedConstructVariantDto,
) -> Option<Vec<Residue>> {
    let seq = variant.sequence.as_deref()?;
    let mut residues: Vec<Residue> = seq
        .bytes()
        .map(Residue::from_ascii)
        .collect::<Option<Vec<_>>>()?;
    let s1 = variant.crop_span.start_1based();
    for m in &variant.mutations_applied {
        if let Some(rel0) = m.expressed_pos.get().checked_sub(s1)
            && let Some(slot) = residues.get_mut(usize::from(rel0))
        {
            *slot = m.wt;
        }
    }
    Some(residues)
}

/// Rule 32 (`COH-HINGE-CYS-SCRUB-1`, `INV-HINGE-CYS-SCRUB-EXCLUSION-3`): `cys_scrubbed` variants
/// must never mutate a native `IgG` core-hinge (`C-x(2)-C` / `CPPCP`), `PF07654` Ig-constant, or
/// low-pLDDT monomeric cysteine protected by `EXPOSED_FREE_CYSTEINE_3D` (`RW-1` / `INV-1`).
fn check_cys_scrubbed_mutates_protected_hinge_cys(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        let Some(cys_var) = chain
            .recommended_variants
            .iter()
            .find(|v| v.variant_id == "cys_scrubbed")
        else {
            continue;
        };
        let mut protected_positions: Vec<ConstructPos1> = Vec::new();
        let mut has_hinge_protection_issue = false;
        for issue in &report.issues {
            if issue.chain_id != Some(chain.chain_id)
                || issue.code != AuditDiagnosticCode::ExposedFreeCysteine3d
            {
                continue;
            }
            let rem = issue.remediation.as_deref().unwrap_or("");
            let has_no_mutate = contains_ascii_ci(rem, "rather than mutating")
                || contains_ascii_ci(rem, "do not mutate");
            if has_no_mutate && contains_ascii_ci(rem, "hinge") {
                has_hinge_protection_issue = true;
            }
            let is_protected_rem = has_no_mutate
                && (contains_ascii_ci(rem, "hinge")
                    || contains_ascii_ci(rem, "ig-constant")
                    || contains_ascii_ci(rem, "low-plddt")
                    || contains_ascii_ci(rem, "protected monomeric"));
            if is_protected_rem {
                for anchor in ["hinge", "ig-constant", "low-plddt", "monomeric"] {
                    protected_positions.extend(parse_cys_positions_in_brackets_after(
                        &issue.message,
                        anchor,
                    ));
                    protected_positions.extend(parse_cys_positions_in_brackets_after(rem, anchor));
                }
            }
        }
        let ig_c1_spans: Vec<pvault_core::types::ConstructSpan1> = chain
            .domains
            .iter()
            .filter(|d| crate::chain_eval::is_ig_c1_set_domain_label(&d.label))
            .map(|d| d.span)
            .collect();
        let pos_is_secreted_monomeric = |pos: ConstructPos1| -> bool {
            if report.intent != pvault_core::biophysics::ConstructCompartmentIntent::Secreted {
                return false;
            }
            let Some(s) = chain.surface_audit.as_ref() else {
                return false;
            };
            if report.chains.len() == 1 {
                return true;
            }
            if !s.projected_domains.is_empty() {
                return s
                    .projected_domains
                    .iter()
                    .find(|seg| seg.query_span.contains(pos))
                    .is_none_or(|seg| {
                        seg.template_source.is_none_or(|src| !src.is_experimental())
                    });
            }
            s.template_source.is_none_or(|src| !src.is_experimental())
        };
        let wt_full = (cys_var.crop_span.start_1based() == 1)
            .then(|| reconstruct_wt_residues_from_variant(cys_var))
            .flatten();
        for m in &cys_var.mutations_applied {
            let matches_listed = protected_positions.contains(&m.expressed_pos);
            let is_monomeric_pos = pos_is_secreted_monomeric(m.expressed_pos);
            let matches_ig_hinge = (has_hinge_protection_issue || is_monomeric_pos)
                && wt_full.as_deref().is_some_and(|wt| {
                    crate::chain_eval::is_cppcp_or_igg_hinge_cys(wt, m.expressed_pos)
                });
            let matches_ig_constant = is_monomeric_pos
                && crate::chain_eval::is_in_ig_constant_or_tail(&ig_c1_spans, m.expressed_pos);
            if matches_listed || matches_ig_hinge || matches_ig_constant {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} cys_scrubbed variant mutates protected secreted monomeric/Ig cysteine {}{}{}",
                        chain.chain_id,
                        m.wt.to_char(),
                        m.expressed_pos,
                        m.alt.to_char(),
                    ),
                ));
            }
        }
    }
}

fn check_missing_met_n_degron_in_scope(
    report: &ConstructAuditReportDto,
    issues: &[AuditIssueDto],
    scope: &str,
    out: &mut Vec<CoherenceViolation>,
) {
    let effective_host = report.host.resolve_effective(report.intent);
    for issue in issues {
        if issue.code != AuditDiagnosticCode::MissingInitiatorMet {
            continue;
        }
        let Some(cid) = issue.chain_id else {
            continue;
        };
        let rem = issue.remediation.as_deref().unwrap_or("");
        let recommends_sumo = contains_ascii_ci(rem, "sumo")
            && !contains_ascii_ci(rem, "avoid")
            && !contains_ascii_ci(rem, "rather than");
        let n_degron_forbids_sumo = issues.iter().any(|other| {
            other.chain_id == Some(cid)
                && other.code == AuditDiagnosticCode::NDegronHalfLifeRisk
                && (contains_ascii_ci(&other.message, "sumo")
                    || other
                        .remediation
                        .as_deref()
                        .is_some_and(|r| contains_ascii_ci(r, "sumo")))
                && (contains_ascii_ci(&other.message, "avoid")
                    || other
                        .remediation
                        .as_deref()
                        .is_some_and(|r| contains_ascii_ci(r, "avoid")))
        });
        let chain = find_chain(report, cid);
        let nd = chain
            .and_then(|c| c.cleavage_profile.as_ref())
            .and_then(|cp| cp.mature_n_degron.as_ref());
        let first_res = nd.map(|n| n.first_residue).or_else(|| {
            chain
                .and_then(|c| c.cleavage_profile.as_ref())
                .map(|cp| cp.neo_n_terminus)
        });
        let is_arg_or_pro = first_res.is_some_and(|ch| {
            matches!(
                ch,
                'R' | 'K' | 'H' | 'L' | 'F' | 'W' | 'Y' | 'I' | 'D' | 'E' | 'N' | 'Q' | 'C' | 'P'
            )
        });
        let host_destab = nd.is_some_and(|n| n.is_direct_destabilizing_for_host(effective_host));
        if recommends_sumo && (n_degron_forbids_sumo || is_arg_or_pro || host_destab) {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::MissingMetSumoNDegronContradiction,
                Some(cid),
                format!(
                    "{scope} Chain #{cid} MISSING_INITIATOR_MET recommends flush SUMO on destabilizing/blocked N-terminus ({first_res:?}): '{rem}'",
                ),
            ));
        }
        let euk_bare_met_destab = !effective_host.is_ecoli()
            && (first_res.is_some_and(|ch| {
                matches!(ch, 'R' | 'K' | 'L' | 'F' | 'W' | 'Y' | 'I' | 'C' | 'P')
            }) || nd.is_some_and(|n| {
                n.is_p1_prime_proline_degron()
                    || n.is_p2_prime_proline_degron()
                    || n.is_glycine_n_degron()
            }));
        if euk_bare_met_destab && contains_ascii_ci(rem, "prepend initiator met1") {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::MissingMetSumoNDegronContradiction,
                Some(cid),
                format!(
                    "{scope} Chain #{cid} MISSING_INITIATOR_MET advises bare initiator Met1 on eukaryotic-destabilized N-terminus ({first_res:?}): '{rem}'",
                ),
            ));
        }
    }
}

/// Rule 33 (`COH-MISSING-MET-SUMO-1`, `INV-MISSING-MET-NDEGRON-RECONCILE-4`): `MISSING_INITIATOR_MET`
/// must never recommend flush `SUMO` on Arg/N-degron, `P1'=Pro`, or `N_DEGRON_HALF_LIFE_RISK`
/// chains, nor recommend bare initiator `Met1` on eukaryotic-destabilized N-termini.
fn check_missing_met_sumo_n_degron_contradiction(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    check_missing_met_n_degron_in_scope(report, &report.issues, "report", out);
    if let Some(ref pc) = report.post_crop {
        check_missing_met_n_degron_in_scope(report, &pc.issues, "post_crop", out);
    }
}

/// Rule 34 (`COH-VIOLATION-TARGET-CORE-1`, `INV-SEAM-TARGET-CORE-5`): Every `violations[]` entry
/// with a concrete `query_pos_1based` must lie strictly inside the chain's scar-stripped
/// `target_core_span` (falling back to `mature_span` or `1..=seq_len`), ensuring pre-cleavage
/// tags and protease scars never leak into clade conservation violations.
fn check_violations_within_target_core(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() || chain.violations.is_empty() {
            continue;
        }
        let target_span = chain
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.target_core_span.or(cp.mature_span))
            .or_else(|| {
                let end1 = u16::try_from(chain.seq_len).ok()?;
                ConstructSpan1::from_raw_1based(1, end1)
            });
        let Some(target_span) = target_span else {
            continue;
        };
        for v in &chain.violations {
            if let Some(qpos) = v.query_pos_1based
                && is_outside_span(qpos, target_span)
            {
                out.push(CoherenceViolation::new(
                    CoherenceViolationKind::ViolationOutsideTargetCore,
                    Some(chain.chain_id),
                    format!(
                        "Chain #{} violation at query_pos_1based={} (MSA col {}) lies outside target_core_span {}..={}",
                        chain.chain_id,
                        qpos.get(),
                        v.centroid_col_1based.get(),
                        target_span.start_1based(),
                        target_span.end_1based()
                    ),
                ));
            }
        }
    }
}

/// Rule 35 (`COH-FITNESS-UNSCORED-ZERO-1`, `INV-1`): Rejects any chain reporting non-empty
/// `unscored_out_of_domain_positions` while either `mutated_positions == 0` or every reported
/// mutation lies in `unscored_out_of_domain_positions` with `|delta_e_total| <= 1e-5` and a
/// non-abstained `NearlyNeutral` / `None` verdict.
fn check_all_parent_mutations_unscored_zero_delta_e(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    for chain in &report.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let Some(fit) = chain.construct_fitness.as_ref() else {
            continue;
        };
        if fit.unscored_out_of_domain_positions.is_empty() {
            continue;
        }
        let zero_scored_zero_delta = fit.mutated_positions == 0
            || (fit.unscored_out_of_domain_positions.len() >= usize::from(fit.mutated_positions)
                && fit.delta_e_total.is_finite()
                && fit.delta_e_total.abs() <= 1e-5
                && matches!(
                    fit.effect_class,
                    Some(pvault_core::epistasis::MutationalEffectClass::NearlyNeutral) | None
                ));
        if zero_scored_zero_delta {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::AllParentMutationsUnscoredZeroDeltaE,
                Some(chain.chain_id),
                format!(
                    "Chain #{} reported non-abstained construct_fitness (mutated_positions={}, delta_e_total={:.4}, effect_class={:?}) despite all {} mutation(s) falling in unscored_out_of_domain_positions",
                    chain.chain_id,
                    fit.mutated_positions,
                    fit.delta_e_total,
                    fit.effect_class,
                    fit.unscored_out_of_domain_positions.len()
                ),
            ));
        }
    }
}

/// Rule 36 (`COH-BATCH-WT-MPNN-ZERO-2`, `INV-2`): In `BatchRankingMode::ParentAnchored`, every
/// aligned candidate with `mutated_sites == 0` (exact WT match) reporting `Some(mpnn_3d_delta_e)`
/// must satisfy `mpnn_3d_delta_e.is_finite() && mpnn_3d_delta_e.abs() <= 1e-4`.
fn check_batch_wt_mpnn_not_zero(
    report: &ConstructAuditReportDto,
    out: &mut Vec<CoherenceViolation>,
) {
    let Some(entries) = report.batch_leaderboard.as_deref() else {
        return;
    };
    for entry in entries {
        if entry.is_unaligned_outlier
            || entry.ranking_mode != pvault_core::epistasis::BatchRankingMode::ParentAnchored
            || entry.mutated_sites != 0
        {
            continue;
        }
        if let Some(mpnn_val) = entry.mpnn_3d_delta_e
            && (!mpnn_val.is_finite() || mpnn_val.abs() > 1e-4)
        {
            out.push(CoherenceViolation::new(
                CoherenceViolationKind::BatchWtMpnnNotZero,
                None,
                format!(
                    "ParentAnchored batch entry '{}' (idx={}, mutated_sites=0) reported unanchored mpnn_3d_delta_e={mpnn_val} (|val| > 1e-4)",
                    entry.construct_label, entry.construct_idx
                ),
            ));
        }
    }
}
