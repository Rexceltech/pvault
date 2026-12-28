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

/// Closed 1-byte observed cofactor annotation surface state on a chain
/// (`INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ObservedCofactorSurfaceState {
    /// Zero cofactor or `pdb_holo` ligand annotations surfaced in `cofactors[]`.
    #[default]
    None = 1,
    /// `cofactors[]` surfaces one or more `pdb_holo` small-molecule/inhibitor or unvetted metal
    /// ligands, with zero biological prosthetic/folding/substrate annotations.
    UnvettedOrInhibitorPdbHoloOnly = 2,
    /// `cofactors[]` surfaces one or more biological cofactor/substrate annotations
    /// (`tier.is_biological_cofactor()`).
    BiologicalAnnotated = 3,
}

const _: () = assert!(core::mem::size_of::<ObservedCofactorSurfaceState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ObservedCofactorSurfaceState>>() == 1);

impl ObservedCofactorSurfaceState {
    #[must_use]
    pub(crate) fn from_cofactors(cofactors: &[CofactorAnnotationDto]) -> Self {
        if cofactors.iter().any(|c| c.tier.is_biological_cofactor()) {
            Self::BiologicalAnnotated
        } else if cofactors
            .iter()
            .any(|c| c.provenance == crate::dto::CofactorProvenance::PdbHolo)
        {
            Self::UnvettedOrInhibitorPdbHoloOnly
        } else {
            Self::None
        }
    }
}

/// Closed 1-byte per-chain cofactor audit state replacing complex-wide bool-OR flattening
/// (`INV-W12-COFACTOR-SSOT-1`, `INV-W9-SKIPPED-BIJECTION-2`, `INV-C6`,
/// `INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1`).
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
    /// Experimental holo crystal template observed small-molecule/inhibitor or unvetted metal
    /// ligand(s) (`pdb_holo` in `cofactors[]` or holo/inhibitor `pocket_occupancy`) with 0 vetted
    /// biological cofactors and no 1D cofactor motif; never mislabeled as an `"apo"` crystal
    /// (`partial`, `INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1`).
    ExperimentalHoloUnvettedOrInhibitorOnly = 8,
}

const _: () = assert!(core::mem::size_of::<ChainCofactorAuditState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ChainCofactorAuditState>>() == 1);

/// Cohesive per-chain cofactor evidence inputs for [`ChainCofactorAuditState::from_evidence`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct ChainCofactorEvidenceInput {
    pub(crate) surface_state: ObservedCofactorSurfaceState,
    pub(crate) has_excised_active_sites: bool,
    pub(crate) has_ligand_contact_disruptions: bool,
    pub(crate) holo_overlap: crate::structural_model::TemplateHoloOverlapOutcome,
    pub(crate) template_authority: CofactorTemplateAuthority,
    pub(crate) pocket_occupancy: crate::structural_model::PocketOccupancyAuthority,
}

impl ChainCofactorAuditState {
    #[inline]
    #[must_use]
    pub(crate) const fn from_evidence(inp: ChainCofactorEvidenceInput) -> Self {
        if matches!(
            inp.surface_state,
            ObservedCofactorSurfaceState::BiologicalAnnotated
        ) {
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
        } else if !matches!(
            inp.template_authority,
            CofactorTemplateAuthority::PredictedOrNo3d
        ) && (matches!(
            inp.surface_state,
            ObservedCofactorSurfaceState::UnvettedOrInhibitorPdbHoloOnly
        ) || inp.pocket_occupancy.has_inhibitor()
            || inp.pocket_occupancy.has_biological_cofactor())
        {
            Self::ExperimentalHoloUnvettedOrInhibitorOnly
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
        matches!(
            self,
            Self::ExperimentalHighResApo | Self::ExperimentalHoloUnvettedOrInhibitorOnly
        )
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
            Self::ExperimentalHoloUnvettedOrInhibitorOnly => Some(
                "Experimental holo crystal template observed small-molecule/inhibitor or unvetted metal ligand(s) (surfaced in cofactors[]) with 0 vetted BioLiP2 biological prosthetic/nucleotide cofactors and no 1D cofactor motif; physiological cofactor requirements remain partially evaluated.",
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

/// Unified `0..chain_summaries.len()` inputs for deferred multimer isoelectric crash and
/// complex co-lysis buffer band-exclusion (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-SEAM-5`,
/// `INV-W1-REDOX-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-W8-9`,
/// `INV-W2-BUFFER-FAIL-CLOSED-4`).
pub(crate) struct ComplexBufferEvalInput<'a> {
    pub(crate) chain_summaries: &'a [crate::ChainEvaluatedSummary],
    pub(crate) valid_indices: &'a [usize],
    pub(crate) stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    pub(crate) cargo_core_classes: &'a crate::sibling_assembly::SequenceEquivalencePartition,
    pub(crate) expressed_identity_classes:
        &'a crate::sibling_assembly::SequenceEquivalencePartition,
    pub(crate) covalent_disulfide_edges: &'a [(usize, usize)],
    pub(crate) intent: pvault_core::biophysics::ConstructCompartmentIntent,
}

/// Single-authority Stage-4 multimer buffer & covalent-component outcome (`INV-W8-9`,
/// `INV-W2-BUFFER-FAIL-CLOSED-4`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ComplexBufferEvalOutcome {
    pub(crate) complex_buffer_audit: Option<pvault_core::biophysics::IsoelectricBufferAuditDto>,
    pub(crate) covalent_complex_components: Vec<CovalentComplexBufferComponentDto>,
    /// Canonical `rep_idx` indices belonging to either (a) a safe multi-chain covalent component
    /// (`!comp_audit.in_precipitation_zone`) or (b) an abstained multi-chain covalent component
    /// containing an ionizable-ambiguous partner (`B/Z/X/O`), so per-chain `in_precipitation_zone`
    /// is cleared without overwriting factual monomer `active_pi` or `net_charge_ph74`.
    pub(crate) clear_precipitation_flag_rep_indices: Vec<usize>,
}

/// Aggregated redox cysteine inputs for a covalently linked multi-chain component
/// (`INV-CRIT6-REDOX-ISOELECTRIC-1`).
struct CovalentComponentRedoxEval {
    charge_inputs: Vec<pvault_core::biophysics::CovalentChainChargeInput>,
    any_verified_3d: bool,
    aggregate_verified_disulfide_cys: u32,
    aggregate_total_cys: u32,
}

/// Closed buffer evaluation state of one connected component across `active_classes`
/// (`INV-W8-9`, `INV-W2-BUFFER-FAIL-CLOSED-4`, `INV-CRIT6-REDOX-ISOELECTRIC-1`).
enum ComponentBufferState {
    EvaluatedCovalent {
        buffer_audit: pvault_core::biophysics::IsoelectricBufferAuditDto,
        redox: CovalentComponentRedoxEval,
    },
    EvaluatedSingle {
        buffer_audit: pvault_core::biophysics::IsoelectricBufferAuditDto,
        charge_input: Option<pvault_core::biophysics::CovalentChainChargeInput>,
        disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority,
    },
    AbstainedCovalent {
        ambiguous_chain_ids: Vec<u32>,
        ambiguous_mask: pvault_core::biophysics::IonizableAmbiguousMask,
    },
    SkippedSingle,
}

/// Internal SSOT representation of one connected component across `active_classes` (`INV-W8-9`).
struct CovalentComplexComponent {
    member_chain_ids: Vec<u32>,
    rep_chain_id: u32,
    class_indices: Vec<usize>,
    buffer_state: ComponentBufferState,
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
        if idx < n {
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
    let buffer_state = if comp_es.len() >= 2 {
        let mut inputs: Vec<pvault_core::biophysics::CovalentChainChargeInput> =
            Vec::with_capacity(comp_es.len());
        let mut any_verified_3d = false;
        let mut aggregate_verified_disulfide_cys = 0u32;
        let mut aggregate_total_cys = 0u32;
        let mut ambiguous_chain_ids: Vec<u32> = Vec::new();
        let mut ambiguous_mask = pvault_core::biophysics::IonizableAmbiguousMask::EMPTY;
        for (&e, w) in comp_es.iter().zip(reduced_copy_weights.iter().copied()) {
            let s = &summaries[active_classes[e].rep_idx];
            if let (Some(ci), Some(buf)) = (s.covalent_charge_input, s.buffer_audit)
                && !buf.is_empty_slice()
            {
                inputs.push(ci.with_copy_weight(w));
                aggregate_total_cys =
                    aggregate_total_cys.saturating_add(w.saturating_mul(ci.free_cys_count));
                if let crate::chain_eval::outcomes::DisulfideRedoxAuthority::Verified3d {
                    structural_disulfide_cys,
                } = s.disulfide_redox
                {
                    any_verified_3d = true;
                    let per_chain_masked =
                        u32::from(structural_disulfide_cys).min(ci.free_cys_count);
                    aggregate_verified_disulfide_cys = aggregate_verified_disulfide_cys
                        .saturating_add(w.saturating_mul(per_chain_masked));
                }
            } else {
                extend_unique_sorted_chain_ids(
                    &mut ambiguous_chain_ids,
                    &active_classes[e].member_chain_ids,
                );
                ambiguous_mask = ambiguous_mask.union(s.buffer_ionizable_ambiguous);
            }
        }
        if inputs.len() == comp_es.len() {
            let buffer_audit =
                pvault_core::biophysics::evaluate_covalent_complex_buffer_audit(&inputs);
            ComponentBufferState::EvaluatedCovalent {
                buffer_audit,
                redox: CovalentComponentRedoxEval {
                    charge_inputs: inputs,
                    any_verified_3d,
                    aggregate_verified_disulfide_cys,
                    aggregate_total_cys,
                },
            }
        } else {
            ComponentBufferState::AbstainedCovalent {
                ambiguous_chain_ids,
                ambiguous_mask,
            }
        }
    } else {
        let rep_idx = active_classes[comp_es[0]].rep_idx;
        let s = &summaries[rep_idx];
        match s.buffer_audit {
            Some(buf) if !buf.is_empty_slice() => ComponentBufferState::EvaluatedSingle {
                buffer_audit: buf,
                charge_input: s.covalent_charge_input,
                disulfide_redox: s.disulfide_redox,
            },
            _ => ComponentBufferState::SkippedSingle,
        }
    };
    CovalentComplexComponent {
        member_chain_ids,
        rep_chain_id,
        class_indices: comp_es.to_vec(),
        buffer_state,
    }
}

fn emit_abstained_covalent_buffer_skipped(
    member_chain_ids: &[u32],
    ambiguous_chain_ids: &[u32],
    ambiguous_mask: pvault_core::biophysics::IonizableAmbiguousMask,
    raw_sink: &mut DiagnosticSink,
) {
    let comp_label = super::format_offending_chain_ids(member_chain_ids);
    let amb_label = super::format_offending_chain_ids(ambiguous_chain_ids);
    let sym_clause = if ambiguous_mask.is_empty() {
        String::new()
    } else {
        format!(
            " ionizable-ambiguous residue(s) ({})",
            ambiguous_mask.format_symbols()
        )
    };
    let partner_clause = if amb_label.is_empty() {
        String::new()
    } else {
        format!(" on {amb_label}")
    };
    raw_sink.emit_skipped_dto(crate::dto::SkippedCheckDto::for_chains(
        member_chain_ids.to_vec(),
        AuditSkippedCode::BufferCheckSkipped,
        format!(
            "Covalent disulfide-linked complex ({comp_label}) contains{sym_clause}{partner_clause} with undefined Bjellqvist pKa; covalent complex theoretical pI and co-lysis buffer solubility checks skipped."
        ),
    ));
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

fn emit_covalent_complex_isoelectric_crash_diagnostic(
    comp: &CovalentComplexComponent,
    buffer_audit: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    redox: &CovalentComponentRedoxEval,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    raw_sink: &mut DiagnosticSink,
) {
    use super::one_d_and_topology::{IsoelectricRedoxOutcome, evaluate_isoelectric_redox_outcome};

    if !buffer_audit.crashes_1d_at_ph74() {
        return;
    }
    let outcome = evaluate_isoelectric_redox_outcome(
        intent,
        &redox.charge_inputs,
        redox.any_verified_3d,
        redox.aggregate_verified_disulfide_cys,
        redox.aggregate_total_cys,
    );
    let pi = buffer_audit.active_pi;
    let z74 = buffer_audit.net_charge_ph74;
    let n_subunits = comp.class_indices.len();
    let detail = match outcome {
        IsoelectricRedoxOutcome::SuppressVerifiedOxidizedSafe => return,
        IsoelectricRedoxOutcome::EmitReducedStandard => format!(
            "Calculated covalent disulfide-linked complex isoelectric point (pI {pi:.2}, {n_subunits} covalently linked subunits) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {z74:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
        ),
        IsoelectricRedoxOutcome::EmitBothReducedAndOxidizedInBand { ox_pi, ox_z74 } => format!(
            "Calculated covalent disulfide-linked complex isoelectric point (reduced pI {pi:.2}, net charge {z74:+.1}; disulfide-oxidized pI {ox_pi:.2}, net charge {ox_z74:+.1}; {n_subunits} covalently linked subunits) lies within +/-0.50 pH units of physiological pH 7.40; neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
        ),
        IsoelectricRedoxOutcome::EmitSequenceOnlyRedoxUncertain { max_ox_pi } => format!(
            "Calculated covalent disulfide-linked complex isoelectric point (pI {pi:.2}, {n_subunits} covalently linked subunits) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {z74:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk (reduced sequence state; full disulfide oxidation shifts pI to ~{max_ox_pi:.2}, outside the pH 7.40 +/-0.50 band).",
        ),
    };
    raw_sink.emit_observation(
        AuditObservationDto::for_complex(AuditObservationCode::IsoelectricCrashPh74, detail)
            .with_chain_ids(comp.member_chain_ids.clone()),
    );
}

/// Emits deferred multimer `ISOELECTRIC_CRASH_PH74` (after oxidizing-intent covalent
/// disulfide-linked connected-component partitioning) and complex-level `COMPLEX_BUFFER_PH_MISMATCH`
/// (`INV-7`, `INV-SEAM-5`, `INV-W1-REDOX-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-W8-9`,
/// `INV-W2-BUFFER-FAIL-CLOSED-4`, `INV-CRIT6-REDOX-ISOELECTRIC-1`, bit-identical to
/// `web/src/views/multimer/ph_window.ts`).
///
/// Returns [`ComplexBufferEvalOutcome`] carrying top-level `complex_buffer_audit`, all disjoint
/// `covalent_complex_components`, and `clear_precipitation_flag_rep_indices` so per-chain
/// `ChainViabilityDto::buffer_audit` retains its own chain pI / charge while clearing
/// `in_precipitation_zone = false` when governed by a safe or abstained covalent complex.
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
        match &comp.buffer_state {
            ComponentBufferState::EvaluatedCovalent {
                buffer_audit,
                redox,
            } => {
                if outcome.complex_buffer_audit.is_none() {
                    outcome.complex_buffer_audit = Some(*buffer_audit);
                }
                outcome
                    .covalent_complex_components
                    .push(CovalentComplexBufferComponentDto {
                        member_chain_ids: comp.member_chain_ids.clone(),
                        buffer_audit: *buffer_audit,
                    });
                if !buffer_audit.in_precipitation_zone {
                    for &e in &comp.class_indices {
                        outcome
                            .clear_precipitation_flag_rep_indices
                            .push(active_classes[e].rep_idx);
                    }
                }
                emit_covalent_complex_isoelectric_crash_diagnostic(
                    comp,
                    buffer_audit,
                    redox,
                    spec.intent,
                    raw_sink,
                );
                rep_to_members.insert(comp.rep_chain_id, comp.member_chain_ids.clone());
                subunits.push(
                    pvault_core::biophysics::ComplexSubunitPiInput::from_buffer_audit(
                        comp.rep_chain_id,
                        *buffer_audit,
                    ),
                );
            }
            ComponentBufferState::EvaluatedSingle {
                buffer_audit,
                charge_input,
                disulfide_redox,
            } => {
                super::one_d_and_topology::append_isoelectric_crash_diagnostic_for_audit(
                    comp.rep_chain_id,
                    buffer_audit,
                    spec.intent,
                    *charge_input,
                    *disulfide_redox,
                    raw_sink,
                );
                subunits.push(
                    pvault_core::biophysics::ComplexSubunitPiInput::from_buffer_audit(
                        comp.rep_chain_id,
                        *buffer_audit,
                    ),
                );
            }
            ComponentBufferState::AbstainedCovalent {
                ambiguous_chain_ids,
                ambiguous_mask,
            } => {
                for &e in &comp.class_indices {
                    outcome
                        .clear_precipitation_flag_rep_indices
                        .push(active_classes[e].rep_idx);
                }
                emit_abstained_covalent_buffer_skipped(
                    &comp.member_chain_ids,
                    ambiguous_chain_ids,
                    *ambiguous_mask,
                    raw_sink,
                );
            }
            ComponentBufferState::SkippedSingle => {}
        }
    }

    emit_colysis_band_conflict_for_components(&subunits, &rep_to_members, raw_sink);
    outcome
}
