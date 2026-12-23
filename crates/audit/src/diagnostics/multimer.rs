//! Stage-4 Multimer Pairing, Compartment Co-Localization, Cofactor, & PDB Novelty Emission
//! (`pvault_audit::diagnostics::multimer`, `INV-AUDIT-WRITEONLY-SINK-1`).

use super::codes::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use super::sink::DiagnosticSink;
use crate::dto::{
    AuditConflictDto, AuditObservationDto, CofactorAnnotationDto, ConstructNoveltyStatus,
    CovalentComplexBufferComponentDto, DiagnosticAction, SharedPdbAssemblyDto,
};
use crate::multimer::{
    ComplexPairingDiagOutcome, ComplexPairingEvaluation, MonomerAssemblyOutcome,
    ParalogCompetitionFinding, PdbNoveltyEvaluation, find_unbridged_membrane_soluble_chains,
};

/// Emits complex pairing / compartment co-localization diagnostics from frozen Stage-4
/// [`ComplexPairingEvaluation`] into `sink`.
pub(crate) fn emit_complex_pairing_diagnostic(
    eval: &ComplexPairingEvaluation,
    sink: &mut DiagnosticSink,
) {
    match &eval.diag_outcome {
        ComplexPairingDiagOutcome::MonomerSkipped | ComplexPairingDiagOutcome::PairedPass => {
            // A8 #1 (`INV-W9B-1`): single-chain monomers report N/A via `compartment_summary`
            // without emitting noise in `skipped[]` (`MultimerPairingSkipped` variant retained
            // in wire enum for `backwards_compatible: true` stability).
        }
        ComplexPairingDiagOutcome::HomomerSkipped { total_chain_count } => {
            sink.emit_skipped_complex(
                AuditSkippedCode::HomomerCoevolutionSkipped,
                format!(
                    "All {total_chain_count} chains share an identical subunit sequence (homo-oligomer); cross-family taxonomic species pairing and operon co-evolution checks do not apply."
                ),
            );
        }
        ComplexPairingDiagOutcome::CompartmentConflictVerifiedPdb { chain_ids } => {
            // INV-MULTIMER-COMPARTMENT-CONSISTENCY: experimentally verified PDB co-complexes
            // (>= 80% subunit identity) set `eval.compartment_conflict = false` and surface the
            // bridging PDB provenance in `report.compartment_summary`; NEVER emit a hard
            // `MultimerCompartmentConflict` contradicting `compartment_conflict: false`.
            let _ = chain_ids.as_slice();
        }
        ComplexPairingDiagOutcome::CompartmentConflictError { chain_ids } => {
            sink.emit_conflict(
                AuditConflictDto::for_complex(
                    AuditConflictCode::MultimerCompartmentConflict,
                    eval.compartment_summary.clone(),
                )
                .with_chain_ids(chain_ids.clone()),
            );
        }
        ComplexPairingDiagOutcome::ZeroPairedSpeciesVerifiedPdb
        | ComplexPairingDiagOutcome::ZeroPairedSpeciesUnverified => {
            sink.emit_observation(AuditObservationDto::for_complex(
                AuditObservationCode::MultimerZeroPairedSpecies,
                eval.compartment_summary.clone(),
            ));
        }
    }
}

/// Formats a cofactor label for diagnostic prose, appending verbatim `({k}/{N} PDB)` strictly when
/// `1 <= k <= N && N >= 2` (`INV-4`). Never prints `0/N PDB`; leaves `CofactorAnnotationDto.label`
/// as the pure CCD/motif token.
fn format_cofactor_prose_label(
    label: &str,
    occ: Option<crate::chain_eval::holo_propagate::PdbHoloOccupancy>,
) -> std::borrow::Cow<'_, str> {
    if let Some(o) = occ
        && o.is_displayable_ratio()
    {
        std::borrow::Cow::Owned(format!(
            "{label} ({}/{} PDB)",
            o.holo_entries, o.total_entries
        ))
    } else {
        std::borrow::Cow::Borrowed(label)
    }
}

#[derive(Default)]
struct CofactorClassBucket<'a> {
    pdb_holo_labels: Vec<std::borrow::Cow<'a, str>>,
    geometry_3d_labels: Vec<&'a str>,
    motif_1d_labels: Vec<&'a str>,
    chain_ids: Vec<u32>,
}

use crate::chain_eval::holo_propagate::extend_unique_sorted_chain_ids;

impl<'a> CofactorClassBucket<'a> {
    #[inline]
    fn push(
        &mut self,
        label: &'a str,
        provenance: crate::dto::CofactorProvenance,
        chain_ids: &[u32],
        occupancy: Option<crate::chain_eval::holo_propagate::PdbHoloOccupancy>,
    ) {
        match provenance {
            crate::dto::CofactorProvenance::PdbHolo => {
                self.pdb_holo_labels
                    .push(format_cofactor_prose_label(label, occupancy));
            }
            crate::dto::CofactorProvenance::Geometry3d => {
                self.geometry_3d_labels.push(label);
            }
            crate::dto::CofactorProvenance::Motif1d => {
                self.motif_1d_labels.push(label);
            }
        }
        extend_unique_sorted_chain_ids(&mut self.chain_ids, chain_ids);
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.pdb_holo_labels.is_empty()
            && self.geometry_3d_labels.is_empty()
            && self.motif_1d_labels.is_empty()
    }

    fn format_message(
        &self,
        pdb_holo_prefix: &str,
        geometry_3d_prefix: &str,
        motif_1d_prefix: &str,
    ) -> String {
        let mut clauses: Vec<String> = Vec::with_capacity(3);
        if !self.pdb_holo_labels.is_empty() {
            clauses.push(format!(
                "{pdb_holo_prefix}: {}",
                self.pdb_holo_labels.join(", ")
            ));
        }
        if !self.geometry_3d_labels.is_empty() {
            let prefix = if clauses.is_empty() {
                geometry_3d_prefix
            } else {
                "additional 3D-geometry-inferred apo candidate(s)"
            };
            clauses.push(format!("{prefix}: {}", self.geometry_3d_labels.join(", ")));
        }
        if !self.motif_1d_labels.is_empty() {
            let prefix = if clauses.is_empty() {
                motif_1d_prefix
            } else {
                "additional unverified 1D candidate(s)"
            };
            clauses.push(format!("{prefix}: {}", self.motif_1d_labels.join(", ")));
        }
        if clauses.is_empty() {
            String::new()
        } else {
            format!("{}.", clauses.join("; "))
        }
    }
}

#[derive(Default)]
struct ClassifiedCofactorBuckets<'a> {
    fes_labels: Vec<std::borrow::Cow<'a, str>>,
    fes_chain_ids: Vec<u32>,
    prosthetic: CofactorClassBucket<'a>,
    folding: CofactorClassBucket<'a>,
    substrate: CofactorClassBucket<'a>,
}

fn partition_cofactor_buckets(
    all_annotations: &[CofactorAnnotationDto],
) -> ClassifiedCofactorBuckets<'_> {
    use pvault_core::types::CofactorClass;

    let mut b = ClassifiedCofactorBuckets::default();
    for ann in all_annotations {
        if !ann.tier.is_biological_cofactor() {
            continue;
        }
        match ann.cofactor_class {
            CofactorClass::ProstheticMetalOrRedox => {
                if ann.is_actionable_o2_labile_fes() {
                    b.fes_labels.push(format_cofactor_prose_label(
                        &ann.label,
                        ann.pdb_holo_occupancy,
                    ));
                    extend_unique_sorted_chain_ids(&mut b.fes_chain_ids, &ann.chain_ids);
                } else {
                    b.prosthetic.push(
                        &ann.label,
                        ann.provenance,
                        &ann.chain_ids,
                        ann.pdb_holo_occupancy,
                    );
                }
            }
            CofactorClass::FoldingEssentialLigand => {
                b.folding.push(
                    &ann.label,
                    ann.provenance,
                    &ann.chain_ids,
                    ann.pdb_holo_occupancy,
                );
            }
            CofactorClass::ReversibleCatalyticSubstrate => {
                b.substrate.push(
                    &ann.label,
                    ann.provenance,
                    &ann.chain_ids,
                    ann.pdb_holo_occupancy,
                );
            }
            CofactorClass::SmallMoleculeLigandOrInhibitor => {}
        }
    }
    b
}

struct CofactorBucketEmitSpec {
    code: AuditObservationCode,
    message: String,
    chain_ids: Vec<u32>,
}

fn emit_cofactor_bucket_observation(spec: CofactorBucketEmitSpec, sink: &mut DiagnosticSink) {
    sink.emit_observation(
        AuditObservationDto::for_complex(spec.code, spec.message).with_chain_ids(spec.chain_ids),
    );
}

/// Closed 1-byte experimental 3D template authority for cofactor abstention classification,
/// making illegal `ExperimentalHighResApo && !experimental` unrepresentable at compile time.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum CofactorTemplateAuthority {
    /// Zero experimental PDB templates on the chain (AFDB/ESMFold predicted or no 3D structure).
    #[default]
    PredictedOrNo3d = 1,
    /// At least one experimental PDB template is present without high-resolution apo-negative
    /// authority (NMR, resolution `> 3.00 Å`, partial `< 70%` coverage, or ligand-occupied
    /// without high-res apo sibling corroboration).
    ExperimentalNonApoOrLowRes = 2,
    /// Full-coverage (`>= 70%` mature) high-resolution (`<= 3.00 Å`) unoccupied apo experimental
    /// crystal authority (direct or sibling-corroborated).
    ExperimentalHighResApo = 3,
}

const _: () = assert!(core::mem::size_of::<CofactorTemplateAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CofactorTemplateAuthority>>() == 1);

impl CofactorTemplateAuthority {
    #[inline]
    #[must_use]
    pub(crate) const fn from_authority_and_template(
        exp_pdb_authority: crate::structural_model::ExpPdbCoverageAuthority,
        has_experimental_template: bool,
    ) -> Self {
        if exp_pdb_authority.has_high_res_apo_authority() {
            Self::ExperimentalHighResApo
        } else if has_experimental_template || exp_pdb_authority.is_experimental() {
            Self::ExperimentalNonApoOrLowRes
        } else {
            Self::PredictedOrNo3d
        }
    }
}

/// Closed 1-byte per-chain cofactor audit state replacing complex-wide bool-OR flattening
/// (`INV-W12-COFACTOR-SSOT-1`, `INV-W9-SKIPPED-BIJECTION-2`, `INV-C6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ChainCofactorAuditState {
    /// Chain carries `>= 1` emitted biological cofactor/substrate annotation
    /// (`tier.is_biological_cofactor()`).
    Annotated = 1,
    /// Chain carries `>= 1` excised metal, prosthetic, or catalytic active-site conflict; never
    /// emits `COFACTOR_CHECK_SKIPPED` or claims apo compatibility alongside an active-site loss.
    ExcisedActiveSiteConflict = 2,
    /// Chain's experimental template carries valence-vetted `BioLiP2` holo cofactor(s) that did
    /// not overlap the modeled construct region (never mislabeled as an unoccupied apo crystal).
    TruncatedHoloTemplate = 3,
    /// High-resolution unoccupied experimental apo crystal (`<= 3.00 Å`, directly on primary or
    /// corroborated by an unoccupied high-res sibling PDB entry) observed 0 biological cofactors
    /// (`partial`: transient/weak reversible substrates cannot be ruled out).
    ExperimentalHighResApo = 4,
    /// Experimental PDB template present without high-resolution apo-negative authority (NMR,
    /// resolution `> 3.00 Å`, partial `< 70%` coverage, or non-cofactor/low-occupancy ligand
    /// without high-res apo corroboration); transient or unmodeled cofactors cannot be ruled out.
    ExperimentalNonApoOrLowRes = 5,
    /// No experimental 3D template was available (AFDB/predicted or no 3D structure; `not_evaluated`).
    #[default]
    PredictedOrNo3d = 6,
    /// Chain emitted `LIGAND_CONTACT_DISRUPTED` on a primary-template catalytic ligand/nucleotide
    /// or `MG` pocket; suppresses contradictory `COFACTOR_CHECK_SKIPPED` so
    /// `audit_checks.cofactors_and_metals` resolves cleanly to `Observation` (`INV-C6`).
    LigandContactDisrupted = 7,
}

const _: () = assert!(core::mem::size_of::<ChainCofactorAuditState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ChainCofactorAuditState>>() == 1);

/// Cohesive per-chain cofactor evidence inputs for [`ChainCofactorAuditState::from_evidence`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct ChainCofactorEvidenceInput {
    pub(crate) has_annotations: bool,
    pub(crate) has_excised_active_sites: bool,
    pub(crate) has_ligand_contact_disruptions: bool,
    pub(crate) holo_overlap: crate::structural_model::TemplateHoloOverlapOutcome,
    pub(crate) template_authority: CofactorTemplateAuthority,
}

impl ChainCofactorAuditState {
    #[inline]
    #[must_use]
    pub(crate) const fn from_evidence(inp: ChainCofactorEvidenceInput) -> Self {
        if inp.has_annotations {
            Self::Annotated
        } else if inp.has_excised_active_sites {
            Self::ExcisedActiveSiteConflict
        } else if inp.has_ligand_contact_disruptions {
            Self::LigandContactDisrupted
        } else if matches!(
            inp.holo_overlap,
            crate::structural_model::TemplateHoloOverlapOutcome::NonOverlappingTruncated
        ) {
            Self::TruncatedHoloTemplate
        } else {
            match inp.template_authority {
                CofactorTemplateAuthority::ExperimentalHighResApo => Self::ExperimentalHighResApo,
                CofactorTemplateAuthority::ExperimentalNonApoOrLowRes => {
                    Self::ExperimentalNonApoOrLowRes
                }
                CofactorTemplateAuthority::PredictedOrNo3d => Self::PredictedOrNo3d,
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_experimental_apo_authority(self) -> bool {
        matches!(self, Self::ExperimentalHighResApo)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn skipped_reason(self) -> Option<&'static str> {
        match self {
            Self::Annotated | Self::ExcisedActiveSiteConflict | Self::LigandContactDisrupted => {
                None
            }
            Self::TruncatedHoloTemplate => Some(
                "Experimental holo template contains BioLiP2-filtered cofactor/metal ligand(s) that did not overlap the modeled construct region; apo compatibility cannot be asserted and cofactor requirements were not evaluated.",
            ),
            Self::ExperimentalHighResApo => Some(
                "Experimental high-resolution apo crystal template (<= 3.00 Å) observed 0 BioLiP2-filtered biological cofactors or vetted metals and no 1D cofactor motif; transient/weak reversible substrates or unmodeled ligands cannot be ruled out.",
            ),
            Self::ExperimentalNonApoOrLowRes => Some(
                "Experimental PDB template observed 0 BioLiP2-filtered biological cofactors or vetted metals and no 1D cofactor motif, but lacks high-resolution apo-negative authority (e.g., NMR, resolution > 3.00 Å, partial coverage, or non-cofactor/low-occupancy ligand without high-res apo corroboration); transient or unmodeled cofactors cannot be ruled out.",
            ),
            Self::PredictedOrNo3d => Some(
                "No experimental holo-3D ligand or prosthetic metal/redox motif detected (AFDB/predicted or no 3D structure); transient NTP/Mg2+ or catalytic cofactor sites (e.g., Walker-A / nucleases) require an experimental holo structure to evaluate.",
            ),
        }
    }
}

/// Emits complex cofactor supplementation / buffer-stability / substrate / Fe-S / skipped
/// diagnostics from aggregated complex [`CofactorAnnotationDto`] records and per-chain
/// [`ChainCofactorAuditState`] entries into `sink` (`INV-W12-COFACTOR-SSOT-1`, `INV-C6`).
pub(crate) fn emit_complex_cofactor_diagnostics(
    all_annotations: &[CofactorAnnotationDto],
    chain_states: &[(u32, ChainCofactorAuditState)],
    sink: &mut DiagnosticSink,
) {
    let has_biological = all_annotations
        .iter()
        .any(|c| c.tier.is_biological_cofactor());
    if has_biological {
        emit_classified_cofactor_diagnostics(all_annotations, sink);
    }
    match chain_states {
        [] => {
            if !has_biological
                && let Some(reason) = ChainCofactorAuditState::PredictedOrNo3d.skipped_reason()
            {
                sink.emit_skipped_complex(AuditSkippedCode::CofactorCheckSkipped, reason);
            }
        }
        [(_cid, state)] => {
            if !has_biological && let Some(reason) = state.skipped_reason() {
                sink.emit_skipped_complex(AuditSkippedCode::CofactorCheckSkipped, reason);
            }
        }
        multi => {
            for &(chain_id, state) in multi {
                if let Some(reason) = state.skipped_reason() {
                    sink.emit_skipped_chain(
                        chain_id,
                        AuditSkippedCode::CofactorCheckSkipped,
                        reason,
                    );
                }
            }
        }
    }
}

pub(crate) fn emit_classified_cofactor_diagnostics(
    all_annotations: &[CofactorAnnotationDto],
    sink: &mut DiagnosticSink,
) {
    let buckets = partition_cofactor_buckets(all_annotations);

    if !buckets.fes_labels.is_empty() {
        emit_cofactor_bucket_observation(
            CofactorBucketEmitSpec {
                code: AuditObservationCode::FeSClusterO2LabileWarn,
                message: format!(
                    "O2-labile iron-sulfur / Radical SAM prosthetic cofactor(s) detected: {}.",
                    buckets.fes_labels.join(", ")
                ),
                chain_ids: buckets.fes_chain_ids,
            },
            sink,
        );
    }

    let standard_buckets = [
        (
            buckets.prosthetic,
            AuditObservationCode::CofactorSupplementationHint,
            (
                "Structurally coordinated prosthetic metal / redox cofactor(s) verified",
                "3D-geometry-inferred prosthetic metal / redox cofactor candidate(s) (apo coordination geometry, no crystallographic holo ligand)",
                "Prosthetic metal / redox cofactor candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            ),
        ),
        (
            buckets.folding,
            AuditObservationCode::CofactorBufferStabilityHint,
            (
                "3D-verified folding-essential ligand(s) detected",
                "3D-geometry-inferred folding-essential ligand candidate(s) (apo coordination geometry, no crystallographic holo ligand)",
                "Folding-essential ligand candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            ),
        ),
        (
            buckets.substrate,
            AuditObservationCode::CofactorSubstrateNote,
            (
                "3D-observed reversible catalytic substrate / co-substrate(s)",
                "3D-geometry-inferred reversible catalytic substrate / co-substrate candidate(s) (apo geometry, no crystallographic holo ligand)",
                "Reversible catalytic substrate / co-substrate motif(s) (unverified in 3D)",
            ),
        ),
    ];

    for (bucket, code, (pdb_p, geom_p, motif_p)) in standard_buckets {
        if bucket.is_empty() {
            continue;
        }
        emit_cofactor_bucket_observation(
            CofactorBucketEmitSpec {
                code,
                message: bucket.format_message(pdb_p, geom_p, motif_p),
                chain_ids: bucket.chain_ids,
            },
            sink,
        );
    }
}

fn emit_paralog_competition_findings(
    findings: &[ParalogCompetitionFinding],
    sink: &mut DiagnosticSink,
) {
    for f in findings {
        let copy_noun = if f.copy_count == 1 {
            "1 template copy"
        } else {
            "shared polymer entity"
        };
        sink.emit_observation(
            AuditObservationDto::for_complex(
                AuditObservationCode::ParalogousSubunitCompetition,
                format!(
                    "Non-identical paralogous subunits Chain #{} ('{}') and Chain #{} ('{}') compete for the same PDB polymer entity {}_{} ({copy_noun}); subunits may represent mutually exclusive alternative isoforms rather than a simultaneous stoichiometric assembly.",
                    f.id_lo, f.hdr_lo, f.id_hi, f.hdr_hi, f.pdb_id, f.pdb_chain
                ),
            )
            .with_chain_ids(f.chain_ids.clone()),
        );
    }
}

fn emit_monomer_assembly_outcome(outcome: &MonomerAssemblyOutcome, sink: &mut DiagnosticSink) {
    match outcome {
        MonomerAssemblyOutcome::None => {}
        MonomerAssemblyOutcome::AllShortPeptideSkipped { note } => {
            sink.emit_skipped_complex(AuditSkippedCode::PdbNoveltySkipped, note.clone());
        }
    }
}

fn append_novelty_diagnostics(
    novelty_status: ConstructNoveltyStatus,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    sink: &mut DiagnosticSink,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str());
    match novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            let action = top_pdb.and_then(DiagnosticAction::open_pdb_from_str);
            sink.emit_observation(
                AuditObservationDto::for_complex(
                    AuditObservationCode::PdbAlreadySolved,
                    novelty_note.to_owned(),
                )
                .with_opt_typed_action(action),
            );
        }
        ConstructNoveltyStatus::HomologTemplateKnown
        | ConstructNoveltyStatus::HomologComplexKnown => {
            let action = top_pdb.and_then(DiagnosticAction::open_pdb_from_str);
            sink.emit_observation(
                AuditObservationDto::for_complex(
                    AuditObservationCode::PdbHomologTemplateAvailable,
                    novelty_note.to_owned(),
                )
                .with_opt_typed_action(action),
            );
        }
        ConstructNoveltyStatus::NovelMonomer
        | ConstructNoveltyStatus::NovelComplex
        | ConstructNoveltyStatus::None => {}
    }
}

/// Emits paralog competition, monomer assembly, and PDB novelty diagnostics in canonical order.
pub(crate) fn emit_pdb_novelty_and_assembly_diagnostics(
    novelty_eval: &PdbNoveltyEvaluation,
    sink: &mut DiagnosticSink,
) {
    emit_paralog_competition_findings(&novelty_eval.paralog_competitions, sink);
    emit_monomer_assembly_outcome(&novelty_eval.monomer_assembly_outcome, sink);
    append_novelty_diagnostics(
        novelty_eval.novelty_status,
        &novelty_eval.novelty_note,
        &novelty_eval.shared_pdb_assemblies,
        sink,
    );
}

/// Emits deferred multimer `NO_TM_IN_MEMBRANE_INTENT` conflicts post-Stage-3 (`INV-AUDIT-ADT-TRUST-7`,
/// `INV-W8-10`), dispatching every unbridged zero-TM chain through the same [`MembraneZeroTmPolicy`]
/// used by monomers (abstaining on prokaryotic Sec/SPII lipobox homomers such as `Lpp`, recommending
/// `SwitchIntent(Secreted)` on extracellular/GPI-anchored chains such as `CD59`).
pub(crate) fn emit_complex_membrane_intent_diagnostics(
    summaries: &[crate::ChainEvaluatedSummary],
    stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    policy: crate::dto::AuditPolicyContext,
    raw_sink: &mut DiagnosticSink,
) {
    if policy.intent != pvault_core::biophysics::ConstructCompartmentIntent::Membrane
        || !stoichiometry.is_multimer()
    {
        return;
    }
    for chain_id in find_unbridged_membrane_soluble_chains(summaries, shared_pdb_assemblies) {
        let (zero_tm_policy, topo_source) =
            summaries.iter().find(|s| s.chain_id == chain_id).map_or(
                (
                    crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
                    pvault_core::biophysics::NtermEvidenceSource::SignalpHmm,
                ),
                |s| (s.membrane_zero_tm_policy, s.topology_predictor_source),
            );
        if let Some(conflict) =
            super::one_d_and_topology::build_no_tm_in_membrane_intent_conflict_for_source(
                chain_id,
                zero_tm_policy,
                topo_source,
            )
        {
            raw_sink.emit_conflict(conflict);
        }
    }
}

/// Unified `0..chain_summaries.len()` inputs for deferred multimer isoelectric crash,
/// complex co-lysis buffer band-exclusion, and Stage-4 odd-Cys deferral resolution
/// (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-SEAM-5`, `INV-W1-REDOX-SSOT-1`,
/// `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-W8-9`).
pub(crate) struct ComplexBufferEvalInput<'a> {
    pub(crate) chain_summaries: &'a [crate::ChainEvaluatedSummary],
    pub(crate) valid_indices: &'a [usize],
    pub(crate) stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    pub(crate) cargo_core_classes: &'a crate::sibling_assembly::SequenceEquivalencePartition,
    pub(crate) expressed_identity_classes:
        &'a crate::sibling_assembly::SequenceEquivalencePartition,
    pub(crate) covalent_disulfide_edges: &'a [(usize, usize)],
    pub(crate) shared_pdb_assemblies: &'a [SharedPdbAssemblyDto],
    pub(crate) intent: pvault_core::biophysics::ConstructCompartmentIntent,
}

/// Single-authority Stage-4 multimer buffer & covalent-component outcome (`INV-W8-9`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ComplexBufferEvalOutcome {
    pub(crate) complex_buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) covalent_complex_components: Vec<CovalentComplexBufferComponentDto>,
    /// Canonical `rep_idx` indices belonging to a multi-chain covalent component that is safe at
    /// pH 7.4 (`!comp_audit.in_precipitation_zone`), so per-chain `in_precipitation_zone` is
    /// cleared without overwriting per-chain `active_pi` or `net_charge_ph74`.
    pub(crate) safe_covalent_member_rep_indices: Vec<usize>,
}

/// Internal SSOT representation of one connected component across `active_classes` (`INV-W8-9`).
struct CovalentComplexComponent {
    member_chain_ids: Vec<u32>,
    rep_chain_id: u32,
    class_indices: Vec<usize>,
    reduced_copy_weights: Vec<u32>,
    component_gcd: u32,
    buffer_audit: pvault_core::biophysics::IsoelectricBufferAuditDto,
    is_covalent_multichain: bool,
}

struct ActiveExpressedClass {
    rep_idx: usize,
    rep_chain_id: u32,
    valid_count: u32,
    member_chain_ids: Vec<u32>,
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

fn partition_active_covalent_components(
    spec: &ComplexBufferEvalInput<'_>,
) -> (Vec<ActiveExpressedClass>, Vec<Vec<usize>>) {
    use std::collections::{BTreeMap, BTreeSet};

    let n = spec.chain_summaries.len();
    let mut is_valid_active = vec![false; n];
    for &idx in spec.valid_indices {
        if let Some(s) = spec.chain_summaries.get(idx)
            && !s.buffer_audit.is_empty_slice()
        {
            is_valid_active[idx] = true;
        }
    }

    let mut active_classes: Vec<ActiveExpressedClass> = Vec::new();
    let mut cargo_to_active_e: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for exp_class in spec.expressed_identity_classes.classes() {
        let mut valid_members: Vec<usize> = exp_class
            .member_indices
            .iter()
            .copied()
            .filter(|&m| m < n && is_valid_active[m])
            .collect();
        if valid_members.is_empty() {
            continue;
        }
        valid_members.sort_unstable();
        let rep_idx = valid_members[0];
        let rep_chain_id = spec.chain_summaries[rep_idx].chain_id;
        let mut member_chain_ids: Vec<u32> = valid_members
            .iter()
            .map(|&m| spec.chain_summaries[m].chain_id)
            .collect();
        member_chain_ids.sort_unstable();
        member_chain_ids.dedup();
        let cargo_rep_id = spec
            .cargo_core_classes
            .class_for_chain(rep_idx)
            .map_or(rep_idx, |c| c.rep_idx);
        let e_id = active_classes.len();
        cargo_to_active_e
            .entry(cargo_rep_id)
            .or_default()
            .push(e_id);
        active_classes.push(ActiveExpressedClass {
            rep_idx,
            rep_chain_id,
            valid_count: u32::try_from(valid_members.len()).unwrap_or(u32::MAX),
            member_chain_ids,
        });
    }

    let k = active_classes.len();
    let mut parent: Vec<usize> = (0..k).collect();
    if spec.intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
        let mut covalent_cargo_classes: BTreeSet<usize> = BTreeSet::new();
        let mut cargo_edges: Vec<(usize, usize)> = Vec::new();
        for &(lo, hi) in spec.covalent_disulfide_edges {
            if lo < n && hi < n && is_valid_active[lo] && is_valid_active[hi] {
                let c_lo = spec
                    .cargo_core_classes
                    .class_for_chain(lo)
                    .map_or(lo, |c| c.rep_idx);
                let c_hi = spec
                    .cargo_core_classes
                    .class_for_chain(hi)
                    .map_or(hi, |c| c.rep_idx);
                covalent_cargo_classes.insert(c_lo);
                covalent_cargo_classes.insert(c_hi);
                if c_lo != c_hi {
                    cargo_edges.push((c_lo.min(c_hi), c_lo.max(c_hi)));
                }
            }
        }
        for c_id in &covalent_cargo_classes {
            if let Some(es) = cargo_to_active_e.get(c_id) {
                for &e in es.iter().skip(1) {
                    uf_union(&mut parent, es[0], e);
                }
            }
        }
        for (c_lo, c_hi) in cargo_edges {
            if let (Some(es_lo), Some(es_hi)) =
                (cargo_to_active_e.get(&c_lo), cargo_to_active_e.get(&c_hi))
                && let (Some(&e_a), Some(&e_b)) = (es_lo.first(), es_hi.first())
            {
                uf_union(&mut parent, e_a, e_b);
            }
        }
    }

    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for e_id in 0..k {
        let root = uf_find(&mut parent, e_id);
        groups.entry(root).or_default().push(e_id);
    }
    let mut components: Vec<Vec<usize>> = groups.into_values().collect();
    components.sort_by_key(|es| {
        es.iter()
            .map(|&e| active_classes[e].rep_chain_id)
            .min()
            .unwrap_or(u32::MAX)
    });
    (active_classes, components)
}

fn build_covalent_complex_component(
    summaries: &[crate::ChainEvaluatedSummary],
    active_classes: &[ActiveExpressedClass],
    comp_es: &[usize],
) -> CovalentComplexComponent {
    let mut g = 0u32;
    for &e in comp_es {
        g = if g == 0 {
            active_classes[e].valid_count
        } else {
            gcd_u32(g, active_classes[e].valid_count)
        };
    }
    let component_gcd = g.max(1);
    let reduced_copy_weights: Vec<u32> = comp_es
        .iter()
        .map(|&e| (active_classes[e].valid_count / component_gcd).max(1))
        .collect();
    let mut member_chain_ids: Vec<u32> = Vec::new();
    for &e in comp_es {
        extend_unique_sorted_chain_ids(&mut member_chain_ids, &active_classes[e].member_chain_ids);
    }
    let rep_chain_id = member_chain_ids
        .first()
        .copied()
        .unwrap_or(active_classes[comp_es[0]].rep_chain_id);
    let (buffer_audit, is_covalent_multichain) = if comp_es.len() >= 2 {
        let inputs: Vec<pvault_core::biophysics::CovalentChainChargeInput> = comp_es
            .iter()
            .zip(reduced_copy_weights.iter().copied())
            .filter_map(|(&e, w)| {
                summaries[active_classes[e].rep_idx]
                    .covalent_charge_input
                    .map(|ci| ci.with_copy_weight(w))
            })
            .collect();
        if inputs.len() == comp_es.len() {
            (
                pvault_core::biophysics::evaluate_covalent_complex_buffer_audit(&inputs),
                true,
            )
        } else {
            let rep_idx = active_classes[comp_es[0]].rep_idx;
            (summaries[rep_idx].buffer_audit, false)
        }
    } else {
        let rep_idx = active_classes[comp_es[0]].rep_idx;
        (summaries[rep_idx].buffer_audit, false)
    };
    CovalentComplexComponent {
        member_chain_ids,
        rep_chain_id,
        class_indices: comp_es.to_vec(),
        reduced_copy_weights,
        component_gcd,
        buffer_audit,
        is_covalent_multichain,
    }
}

/// Minimum 1D identity (`>= 80%` on BOTH subunit mappings) required for Phase 2 cross-component
/// `shared_pdb_assemblies` balancing of deferred `unmodeled_cys == 1` odd-Cys observations
/// (`INV-W8-9`).
const ODD_CYS_SHARED_ASSEMBLY_MIN_PCT_ID: u8 = 80;

fn assemblies_link_deferred_to_partner_component(
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    deferred_member_ids: &[u32],
    partner_non_deferred_ids: &[u32],
) -> bool {
    shared_pdb_assemblies.iter().any(|asm| {
        let has_deferred = asm.subunit_mappings.iter().any(|m| {
            m.pct_id_1d >= ODD_CYS_SHARED_ASSEMBLY_MIN_PCT_ID
                && deferred_member_ids.binary_search(&m.query_chain_id).is_ok()
        });
        let has_partner = asm.subunit_mappings.iter().any(|m| {
            m.pct_id_1d >= ODD_CYS_SHARED_ASSEMBLY_MIN_PCT_ID
                && partner_non_deferred_ids
                    .binary_search(&m.query_chain_id)
                    .is_ok()
        });
        has_deferred && has_partner
    })
}

/// Resolves deferred `unmodeled_cys == 1` multimer `ODD_CYSTEINE_COUNT_SECRETED` observations
/// using strict two-phase, permutation-invariant, 2-adic `gcd`-reduced parity conservation
#[derive(Default)]
struct CompOddCysState {
    residual_capacity: u8,
    has_explicit_odd_interchain: bool,
    partner_non_deferred_ids: Vec<u32>,
}

fn try_suppress_cross_component_odd_cys(
    spec: &ComplexBufferEvalInput<'_>,
    active_classes: &[ActiveExpressedClass],
    components: &[CovalentComplexComponent],
    comp_states: &mut [CompOddCysState],
    e_id: usize,
    comp_idx: usize,
) -> bool {
    let s = &spec.chain_summaries[active_classes[e_id].rep_idx];
    if s.mature_non_metal_non_lipobox_cys_count.is_multiple_of(2) {
        return false;
    }
    let d_count = active_classes[e_id].valid_count;
    for (p_comp_idx, p_comp) in components.iter().enumerate() {
        let p_state = &comp_states[p_comp_idx];
        if p_comp_idx == comp_idx
            || p_state.residual_capacity == 0
            || !p_state.has_explicit_odd_interchain
        {
            continue;
        }
        let g = gcd_u32(d_count, p_comp.component_gcd);
        let equal_two_adic_stoich = (d_count / g) % 2 == 1 && (p_comp.component_gcd / g) % 2 == 1;
        if equal_two_adic_stoich
            && assemblies_link_deferred_to_partner_component(
                spec.shared_pdb_assemblies,
                &active_classes[e_id].member_chain_ids,
                &p_state.partner_non_deferred_ids,
            )
        {
            comp_states[p_comp_idx].residual_capacity -= 1;
            return true;
        }
    }
    false
}

/// (`INV-W8-9`, `INV-AUDIT-WRITEONLY-SINK-1`).
fn resolve_deferred_multimer_odd_cys_secreted(
    spec: &ComplexBufferEvalInput<'_>,
    active_classes: &[ActiveExpressedClass],
    components: &[CovalentComplexComponent],
    raw_sink: &mut DiagnosticSink,
) {
    if spec.intent != pvault_core::biophysics::ConstructCompartmentIntent::Secreted {
        return;
    }
    let summaries = spec.chain_summaries;
    let mut comp_states: Vec<CompOddCysState> = (0..components.len())
        .map(|_| CompOddCysState::default())
        .collect();
    let mut deferred: Vec<(usize, usize, u32)> = Vec::new();
    let mut seen_rep_indices: Vec<usize> = Vec::new();

    for (comp_idx, comp) in components.iter().enumerate() {
        let mut has_non_deferred_odd_interchain = false;
        let mut non_deferred_reduced_cys_sum = 0usize;
        for (&e_id, &reduced_w) in comp
            .class_indices
            .iter()
            .zip(comp.reduced_copy_weights.iter())
        {
            let rep_idx = active_classes[e_id].rep_idx;
            seen_rep_indices.push(rep_idx);
            let s = &summaries[rep_idx];
            if s.pending_unmodeled_odd_cys_secreted.is_some() {
                deferred.push((e_id, comp_idx, reduced_w));
            } else {
                extend_unique_sorted_chain_ids(
                    &mut comp_states[comp_idx].partner_non_deferred_ids,
                    &active_classes[e_id].member_chain_ids,
                );
                let inter_weighted = usize::from(s.interchain_disulfide_cys_count)
                    .saturating_mul(reduced_w as usize);
                if inter_weighted % 2 == 1 {
                    has_non_deferred_odd_interchain = true;
                }
                non_deferred_reduced_cys_sum = non_deferred_reduced_cys_sum.saturating_add(
                    usize::from(s.mature_non_metal_non_lipobox_cys_count)
                        .saturating_mul(reduced_w as usize),
                );
            }
        }
        comp_states[comp_idx].has_explicit_odd_interchain = has_non_deferred_odd_interchain;
        // Phase 1 component-local balancing accepts EITHER an explicit verified covalent edge
        // (`comp.is_covalent_multichain`, e.g., Trastuzumab HC+LC where the HC-LC interchain Cys
        // sits in an unmodeled CH1/hinge tail) OR explicit per-chain `interchain_disulfide_cys_count`.
        // Phase 2 cross-component balancing strictly requires `has_explicit_odd_interchain`.
        if (comp.is_covalent_multichain || has_non_deferred_odd_interchain)
            && non_deferred_reduced_cys_sum % 2 == 1
        {
            comp_states[comp_idx].residual_capacity = 1;
        }
    }

    // Sort deferred canonical classes in strict ascending canonical `chain_id` order.
    deferred.sort_by_key(|&(e_id, _, _)| active_classes[e_id].rep_chain_id);
    let mut suppressed = vec![false; deferred.len()];

    // Phase 1: Verified covalent component-local balancing (order-invariant priority).
    for (d_idx, &(e_id, comp_idx, reduced_w)) in deferred.iter().enumerate() {
        if !components[comp_idx].is_covalent_multichain
            || comp_states[comp_idx].residual_capacity == 0
        {
            continue;
        }
        let s = &summaries[active_classes[e_id].rep_idx];
        let weighted_cys = usize::from(s.mature_non_metal_non_lipobox_cys_count)
            .saturating_mul(reduced_w as usize);
        if weighted_cys % 2 == 1 {
            comp_states[comp_idx].residual_capacity -= 1;
            suppressed[d_idx] = true;
        }
    }

    // Phase 2: Cross-component `>= 80%`-ID `shared_pdb_assemblies` balancing (1-to-1 conservation
    // and equal 2-adic copy valuation).
    for (d_idx, &(e_id, comp_idx, _)) in deferred.iter().enumerate() {
        if !suppressed[d_idx]
            && try_suppress_cross_component_odd_cys(
                spec,
                active_classes,
                components,
                &mut comp_states,
                e_id,
                comp_idx,
            )
        {
            suppressed[d_idx] = true;
        }
    }

    for (d_idx, &(e_id, _, _)) in deferred.iter().enumerate() {
        if !suppressed[d_idx]
            && let Some(pending) = summaries[active_classes[e_id].rep_idx]
                .pending_unmodeled_odd_cys_secreted
                .as_ref()
        {
            raw_sink.emit_observation(pending.observation.clone());
        }
    }

    // Fail-safe: emit any deferred observation on a unique canonical summary not present in
    // `active_classes` (e.g., degenerate empty buffer slice).
    seen_rep_indices.sort_unstable();
    seen_rep_indices.dedup();
    for (idx, raw_s) in summaries.iter().enumerate() {
        if let crate::EvaluatedChainRef::Unique(s) = raw_s.as_evaluated_ref()
            && seen_rep_indices.binary_search(&idx).is_err()
            && let Some(pending) = s.pending_unmodeled_odd_cys_secreted.as_ref()
        {
            raw_sink.emit_observation(pending.observation.clone());
        }
    }
}

fn emit_colysis_band_conflict_for_components(
    subunits: &[pvault_core::biophysics::ComplexSubunitPiInput],
    rep_to_members: &std::collections::BTreeMap<u32, Vec<u32>>,
    raw_sink: &mut DiagnosticSink,
) {
    if let pvault_core::biophysics::ComplexColysisBandEvaluation::NoJointSafeWindow {
        widest_gap_x100,
        min_pi_x100,
        max_pi_x100,
        subunit_count,
        crashed_ph74_chain_ids,
        has_non_finite_pi,
    } = pvault_core::biophysics::evaluate_complex_colysis_bands(subunits)
    {
        let mut expanded_crashed_ids: Vec<u32> = Vec::with_capacity(crashed_ph74_chain_ids.len());
        for cid in crashed_ph74_chain_ids {
            if let Some(members) = rep_to_members.get(&cid) {
                extend_unique_sorted_chain_ids(&mut expanded_crashed_ids, members);
            } else {
                extend_unique_sorted_chain_ids(&mut expanded_crashed_ids, &[cid]);
            }
        }
        let pi_range = match (min_pi_x100, max_pi_x100) {
            (Some(lo), Some(hi)) => {
                format!(
                    " (subunit pI span {:.2}..={:.2})",
                    f64::from(lo) / 100.0,
                    f64::from(hi) / 100.0
                )
            }
            _ => String::new(),
        };
        let detail = if has_non_finite_pi {
            format!(
                "Complex co-lysis pH window cannot be verified across {subunit_count} unique subunits{pi_range} due to non-finite calculated pI."
            )
        } else {
            let widest = f64::from(widest_gap_x100) / 100.0;
            let crashed_label = super::format_offending_chain_ids(&expanded_crashed_ids);
            let crashed_clause = if crashed_label.is_empty() {
                String::new()
            } else {
                format!("; pH 7.40 isoelectric overlap on {crashed_label}")
            };
            format!(
                "No joint safe co-lysis pH window (>= 0.20 pH clearance outside +/-0.50 pH of all subunit pIs) exists across {subunit_count} unique subunits over pH 6.00..=8.50{pi_range} (widest safe gap {widest:.2} pH{crashed_clause})."
            )
        };
        raw_sink.emit_observation(
            AuditObservationDto::for_complex(AuditObservationCode::ComplexBufferPhMismatch, detail)
                .with_chain_ids(expanded_crashed_ids),
        );
    }
}

/// Emits deferred multimer `ISOELECTRIC_CRASH_PH74` (after oxidizing-intent covalent
/// disulfide-linked connected-component partitioning), complex-level `COMPLEX_BUFFER_PH_MISMATCH`,
/// and two-phase permutation-invariant Stage-4 odd-Cys deferral resolution (`INV-7`, `INV-SEAM-5`,
/// `INV-W1-REDOX-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-W8-9`, bit-identical to
/// `web/src/views/multimer/ph_window.ts`).
///
/// Returns [`ComplexBufferEvalOutcome`] carrying top-level `complex_buffer_audit`, all disjoint
/// `covalent_complex_components`, and `safe_covalent_member_rep_indices` so per-chain
/// `ChainViabilityDto::buffer_audit` retains its own chain pI / charge
/// while clearing `in_precipitation_zone = false` when governed by a safe covalent complex.
pub(crate) fn emit_complex_isoelectric_and_buffer_diagnostics(
    spec: &ComplexBufferEvalInput<'_>,
    raw_sink: &mut DiagnosticSink,
) -> ComplexBufferEvalOutcome {
    use std::collections::BTreeMap;

    if !spec.stoichiometry.is_multimer() {
        return ComplexBufferEvalOutcome::default();
    }
    let (active_classes, raw_components) = partition_active_covalent_components(spec);
    if raw_components.is_empty() {
        resolve_deferred_multimer_odd_cys_secreted(spec, &active_classes, &[], raw_sink);
        return ComplexBufferEvalOutcome::default();
    }

    let components: Vec<CovalentComplexComponent> = raw_components
        .iter()
        .map(|comp_es| {
            build_covalent_complex_component(spec.chain_summaries, &active_classes, comp_es)
        })
        .collect();

    let mut subunits: Vec<pvault_core::biophysics::ComplexSubunitPiInput> =
        Vec::with_capacity(components.len());
    let mut rep_to_members: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut outcome = ComplexBufferEvalOutcome::default();

    for comp in &components {
        if comp.is_covalent_multichain {
            if outcome.complex_buffer_audit.is_none() {
                outcome.complex_buffer_audit = Some(comp.buffer_audit);
            }
            outcome
                .covalent_complex_components
                .push(CovalentComplexBufferComponentDto {
                    member_chain_ids: comp.member_chain_ids.clone(),
                    buffer_audit: comp.buffer_audit,
                });
            if !comp.buffer_audit.in_precipitation_zone {
                for &e in &comp.class_indices {
                    outcome
                        .safe_covalent_member_rep_indices
                        .push(active_classes[e].rep_idx);
                }
            }
            if comp.buffer_audit.crashes_1d_at_ph74() {
                raw_sink.emit_observation(
                    AuditObservationDto::for_complex(
                        AuditObservationCode::IsoelectricCrashPh74,
                        format!(
                            "Calculated covalent disulfide-linked complex isoelectric point (pI {:.2}, {} covalently linked subunits) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
                            comp.buffer_audit.active_pi,
                            comp.class_indices.len(),
                            comp.buffer_audit.net_charge_ph74,
                        ),
                    )
                    .with_chain_ids(comp.member_chain_ids.clone()),
                );
            }
            rep_to_members.insert(comp.rep_chain_id, comp.member_chain_ids.clone());
        } else {
            super::one_d_and_topology::append_isoelectric_crash_diagnostic_for_audit(
                comp.rep_chain_id,
                &comp.buffer_audit,
                raw_sink,
            );
        }
        subunits.push(
            pvault_core::biophysics::ComplexSubunitPiInput::from_buffer_audit(
                comp.rep_chain_id,
                comp.buffer_audit,
            ),
        );
    }

    emit_colysis_band_conflict_for_components(&subunits, &rep_to_members, raw_sink);
    resolve_deferred_multimer_odd_cys_secreted(spec, &active_classes, &components, raw_sink);
    outcome
}
