//! Stage-4 Multimer Pairing, Compartment Co-Localization, Cofactor, & PDB Novelty Emission
//! (`pvault_audit::diagnostics::multimer`, `INV-AUDIT-WRITEONLY-SINK-1`).

use super::codes::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
use super::sink::DiagnosticSink;
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, CofactorAnnotationDto, ConstructNoveltyStatus,
    DiagnosticAction, SharedPdbAssemblyDto,
};
use crate::multimer::{
    ComplexPairingDiagOutcome, ComplexPairingEvaluation, MonomerAssemblyOutcome,
    ParalogCompetitionFinding, PdbNoveltyEvaluation, find_unbridged_membrane_soluble_chains,
};
use pvault_core::biophysics::EffectiveExpressionHost;

/// Emits complex pairing / compartment co-localization diagnostics from frozen Stage-4
/// [`ComplexPairingEvaluation`] into `sink`.
pub(crate) fn emit_complex_pairing_diagnostic(
    eval: &ComplexPairingEvaluation,
    sink: &mut DiagnosticSink,
) {
    match &eval.diag_outcome {
        ComplexPairingDiagOutcome::MonomerSkipped { chain_id } => {
            if let Some(cid) = *chain_id {
                sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::MultimerPairingSkipped,
                    "Single-chain monomer construct; inter-chain taxonomic species pairing, operon proximity, and compartment co-localization checks skipped.",
                );
            }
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
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Info,
                    AuditIssueCode::MultimerCompartmentConflict,
                    eval.compartment_summary.clone(),
                )
                .with_chain_ids(chain_ids.clone())
                .with_remediation(
                    "Experimental PDB co-complex confirms physical binding; strip the secretory signal peptide/leader from the extracellular subunit if co-expressing both chains in a single cytosolic compartment (or purify separately and reconstitute in vitro).",
                ),
            );
        }
        ComplexPairingDiagOutcome::CompartmentConflictError { chain_ids } => {
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Error,
                    AuditIssueCode::MultimerCompartmentConflict,
                    eval.compartment_summary.clone(),
                )
                .with_chain_ids(chain_ids.clone())
                .with_remediation(
                    "Verify that all chains co-localize in the same subcellular compartment or crop extracellular chains to interacting cytosolic domains.",
                ),
            );
        }
        ComplexPairingDiagOutcome::ZeroPairedSpeciesVerifiedPdb { pdb_id } => {
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Info,
                    AuditIssueCode::MultimerZeroPairedSpecies,
                    eval.compartment_summary.clone(),
                )
                .with_remediation(format!(
                    "Experimental PDB co-complex {pdb_id} already verifies physical assembly; co-evolutionary species pairing is not required to validate this interface."
                )),
            );
        }
        ComplexPairingDiagOutcome::ZeroPairedSpeciesUnverified {
            is_partial_subset,
            remediation,
        } => {
            let severity = if *is_partial_subset {
                AuditIssueSeverity::Info
            } else {
                AuditIssueSeverity::Warning
            };
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    severity,
                    AuditIssueCode::MultimerZeroPairedSpecies,
                    eval.compartment_summary.clone(),
                )
                .with_remediation(remediation.clone()),
            );
        }
        // NEW-10: uncurated UniRef30 species-pairing PASS badge retired; raw `paired_species_count`
        // telemetry remains intact on `ConstructAuditReportDto`.
        ComplexPairingDiagOutcome::PairedPass => {}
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
    best_posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    best_posterior_label: Option<&'a str>,
}

fn select_stronger_cofactor_posterior<'a>(
    cur_post: &mut Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    cur_label: &mut Option<&'a str>,
    cand_post: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    cand_label: &'a str,
) {
    let Some(pb) = cand_post else {
        return;
    };
    let replace = match (*cur_post, *cur_label) {
        (None, _) => true,
        (Some(pa), Some(la)) => {
            pb.p_cofactor.total_cmp(&pa.p_cofactor).is_gt()
                || (pb.p_cofactor.total_cmp(&pa.p_cofactor).is_eq()
                    && (pb.evidence_terms.len() > pa.evidence_terms.len()
                        || (pb.evidence_terms.len() == pa.evidence_terms.len() && cand_label < la)))
        }
        (Some(pa), None) => pb.p_cofactor.total_cmp(&pa.p_cofactor).is_ge(),
    };
    if replace {
        *cur_post = Some(pb);
        *cur_label = Some(cand_label);
    }
}

use crate::chain_eval::holo_propagate::extend_unique_sorted_chain_ids;

impl<'a> CofactorClassBucket<'a> {
    #[inline]
    fn push(
        &mut self,
        label: &'a str,
        provenance: crate::dto::CofactorProvenance,
        chain_ids: &[u32],
        posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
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
        select_stronger_cofactor_posterior(
            &mut self.best_posterior,
            &mut self.best_posterior_label,
            posterior,
            label,
        );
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
    fes_posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    fes_posterior_label: Option<&'a str>,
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
        match ann.cofactor_class {
            CofactorClass::ProstheticMetalOrRedox => {
                if ann.is_actionable_o2_labile_fes() {
                    b.fes_labels.push(format_cofactor_prose_label(
                        &ann.label,
                        ann.pdb_holo_occupancy,
                    ));
                    extend_unique_sorted_chain_ids(&mut b.fes_chain_ids, &ann.chain_ids);
                    select_stronger_cofactor_posterior(
                        &mut b.fes_posterior,
                        &mut b.fes_posterior_label,
                        ann.bayesian_posterior,
                        &ann.label,
                    );
                } else {
                    b.prosthetic.push(
                        &ann.label,
                        ann.provenance,
                        &ann.chain_ids,
                        ann.bayesian_posterior,
                        ann.pdb_holo_occupancy,
                    );
                }
            }
            CofactorClass::FoldingEssentialLigand => {
                b.folding.push(
                    &ann.label,
                    ann.provenance,
                    &ann.chain_ids,
                    ann.bayesian_posterior,
                    ann.pdb_holo_occupancy,
                );
            }
            CofactorClass::ReversibleCatalyticSubstrate => {
                b.substrate.push(
                    &ann.label,
                    ann.provenance,
                    &ann.chain_ids,
                    ann.bayesian_posterior,
                    ann.pdb_holo_occupancy,
                );
            }
            // INV-AUDIT-RETIRE-LIGAND-NOTE-2: unclassified small-molecule ligands remain in
            // `chain.cofactors[]` / `report.cofactors[]` with full 3D pocket protection without
            // emitting a noisy issue row.
            CofactorClass::SmallMoleculeLigandOrInhibitor => {}
        }
    }
    b
}

struct CofactorBucketEmitSpec<'a> {
    severity: AuditIssueSeverity,
    code: AuditIssueCode,
    message: String,
    remediation: &'a str,
    chain_ids: Vec<u32>,
    posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
}

fn emit_cofactor_bucket_issue(spec: CofactorBucketEmitSpec<'_>, sink: &mut DiagnosticSink) {
    let evidence = spec
        .posterior
        .as_ref()
        .map(pvault_core::biophysics::project_cofactor_diagnostic_evidence);
    sink.emit_issue(
        AuditIssueDto::for_complex(spec.severity, spec.code, spec.message)
            .with_chain_ids(spec.chain_ids)
            .with_remediation(spec.remediation)
            .with_opt_calibrated_evidence(evidence),
    );
}

/// Emits complex cofactor supplementation / buffer-stability / substrate / Fe-S / skipped
/// diagnostics from aggregated complex [`CofactorAnnotationDto`] records into `sink`.
pub(crate) fn emit_complex_cofactor_diagnostics(
    all_annotations: &[CofactorAnnotationDto],
    effective_host: EffectiveExpressionHost,
    sink: &mut DiagnosticSink,
) {
    if all_annotations.is_empty() {
        sink.emit_skipped_complex(
            AuditSkippedCode::CofactorCheckSkipped,
            "No BioLiP2-filtered 3D holo ligand or sequence/UniProt metal/cofactor motif detected; cofactor supplementation check skipped (apo-compatible unless an unmodeled ligand is required).",
        );
        return;
    }
    emit_classified_cofactor_diagnostics_with_host(all_annotations, effective_host, sink);
}

pub(crate) fn emit_classified_cofactor_diagnostics_with_host(
    all_annotations: &[CofactorAnnotationDto],
    effective_host: EffectiveExpressionHost,
    sink: &mut DiagnosticSink,
) {
    let buckets = partition_cofactor_buckets(all_annotations);

    if !buckets.fes_labels.is_empty() {
        let fes_remediation = if effective_host.is_ecoli() {
            "Supplement expression media with Fe2+/S2- (ferric ammonium citrate + L-cysteine), co-express isc/suf Fe-S assembly operons, and purify under reducing/anaerobic conditions (never use oxidizing SHuffle/Origami strains)."
        } else {
            "Supplement expression media with bioavailable iron/cysteine, maintain reducing/anaerobic purification conditions (1-5 mM TCEP/DTT, degassed buffers), and avoid oxidizing secretory compartments to protect O2-labile Fe-S clusters."
        };
        emit_cofactor_bucket_issue(
            CofactorBucketEmitSpec {
                severity: AuditIssueSeverity::Warning,
                code: AuditIssueCode::FeSClusterO2LabileWarn,
                message: format!(
                    "O2-labile iron-sulfur / Radical SAM prosthetic cofactor(s) detected: {}.",
                    buckets.fes_labels.join(", ")
                ),
                remediation: fes_remediation,
                chain_ids: buckets.fes_chain_ids,
                posterior: buckets.fes_posterior,
            },
            sink,
        );
    }

    let standard_buckets = [
        (
            buckets.prosthetic,
            AuditIssueCode::CofactorSupplementationHint,
            (
                "Structurally coordinated prosthetic metal / redox cofactor(s) verified",
                "3D-geometry-inferred prosthetic metal / redox cofactor candidate(s) (apo coordination geometry, no crystallographic holo ligand)",
                "Prosthetic metal / redox cofactor candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            ),
            "Supplement expression media and lysis/purification buffers with the required prosthetic metal ions or tight redox cofactors (omit EDTA for metalloproteins).",
        ),
        (
            buckets.folding,
            AuditIssueCode::CofactorBufferStabilityHint,
            (
                "3D-verified folding-essential ligand(s) detected",
                "3D-geometry-inferred folding-essential ligand candidate(s) (apo coordination geometry, no crystallographic holo ligand)",
                "Folding-essential ligand candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            ),
            "Include required fold-stabilizing divalent cations (e.g., 1-5 mM Mg2+/Mn2+/Ca2+, omitting EDTA) or tight nucleotide stabilizers (e.g., GDP/GTP) in lysis and purification buffers.",
        ),
        (
            buckets.substrate,
            AuditIssueCode::CofactorSubstrateNote,
            (
                "3D-observed reversible catalytic substrate / co-substrate(s)",
                "3D-geometry-inferred reversible catalytic substrate / co-substrate candidate(s) (apo geometry, no crystallographic holo ligand)",
                "Reversible catalytic substrate / co-substrate motif(s) (unverified in 3D)",
            ),
            "Reversible catalytic substrate observed in PDB (pocket protected from mutagenesis); typically omitted from expression media unless intentionally added as a folding/stabilization chaperone.",
        ),
    ];

    for (bucket, code, (pdb_p, geom_p, motif_p), remediation) in standard_buckets {
        if bucket.is_empty() {
            continue;
        }
        emit_cofactor_bucket_issue(
            CofactorBucketEmitSpec {
                severity: AuditIssueSeverity::Info,
                code,
                message: bucket.format_message(pdb_p, geom_p, motif_p),
                remediation,
                chain_ids: bucket.chain_ids,
                posterior: bucket.best_posterior,
            },
            sink,
        );
    }
}

fn format_homomer_stoichiometry_noun(copies: u16) -> String {
    match copies {
        2 => "homodimer".to_owned(),
        3 => "homotrimer".to_owned(),
        4 => "homotetramer".to_owned(),
        5 => "homopentamer".to_owned(),
        6 => "homohexamer".to_owned(),
        8 => "homo-octamer".to_owned(),
        n => format!("{n}-mer homo-oligomer"),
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
        sink.emit_issue(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                AuditIssueCode::ParalogousSubunitCompetition,
                format!(
                    "Non-identical paralogous subunits Chain #{} ('{}') and Chain #{} ('{}') compete for the same PDB polymer entity {}_{} ({copy_noun}); subunits may represent mutually exclusive alternative isoforms rather than a simultaneous stoichiometric assembly.",
                    f.id_lo, f.hdr_lo, f.id_hi, f.hdr_hi, f.pdb_id, f.pdb_chain
                ),
            )
            .with_chain_ids(f.chain_ids.clone())
            .with_remediation(
                "Verify whether competing paralogs co-assemble simultaneously or partition them into separate isoform-specific sub-complex audits.",
            ),
        );
    }
}

fn emit_monomer_assembly_outcome(outcome: &MonomerAssemblyOutcome, sink: &mut DiagnosticSink) {
    match outcome {
        MonomerAssemblyOutcome::None => {}
        MonomerAssemblyOutcome::AllShortPeptideSkipped { note } => {
            sink.emit_skipped_complex(AuditSkippedCode::PdbNoveltySkipped, note.clone());
        }
        MonomerAssemblyOutcome::NativeHomooligomerInfo {
            chain_id,
            template_label,
            copies,
            total_chains,
            consensus_pdbs,
        } => {
            let (message, remediation) = if total_chains == copies {
                let noun = format_homomer_stoichiometry_noun(*copies);
                let provenance = match consensus_pdbs {
                    Some((k, n)) => format!(
                        "{k}/{n} standalone experimental PDB entries report a homo-oligomer"
                    ),
                    None => "single-structure PDB Assembly 1 metadata — native solution stoichiometry may differ".to_owned(),
                };
                (
                    format!(
                        "Template metadata: crystallographic PDB Assembly 1 for {template_label} lists a {noun} ({copies} identical copies; {provenance}). Monomer audit leaves oligomerization interfaces unmasked."
                    ),
                    format!(
                        "If your target assembles as a homo-oligomer in solution, audit it as a multi-chain complex (e.g., {copies} copies per PDB Assembly 1 or verified native stoichiometry) to enable 3D interface masking (quaternary_interface_mask)."
                    ),
                )
            } else {
                (
                    format!(
                        "Template metadata: crystallographic PDB Assembly 1 for {template_label} lists {copies} copies of this subunit within a {total_chains}-chain assembly (single-structure PDB Assembly 1 metadata — native solution stoichiometry may differ). Monomer audit leaves oligomerization interfaces unmasked."
                    ),
                    format!(
                        "If your target assembles with oligomeric partners in solution, audit the multi-chain complex ({copies} copies / {total_chains}-chain PDB Assembly 1 or verified native stoichiometry) to enable 3D interface masking (quaternary_interface_mask)."
                    ),
                )
            };
            sink.emit_issue(
                AuditIssueDto::for_chain(
                    *chain_id,
                    AuditIssueSeverity::Info,
                    None,
                    AuditIssueCode::PdbNativeHomooligomerInfo,
                    message,
                )
                .with_remediation(remediation),
            );
        }
    }
}

fn append_novelty_diagnostics(
    novelty_status: ConstructNoveltyStatus,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    allow_novel_target_pass: bool,
    sink: &mut DiagnosticSink,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str());
    match novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            let rem = top_pdb.map(|id| {
                format!("Inspect existing experimental PDB structure {id} before de novo folding.")
            });
            let action = top_pdb.and_then(DiagnosticAction::open_pdb_from_str);
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Info,
                    AuditIssueCode::PdbAlreadySolved,
                    novelty_note.to_owned(),
                )
                .with_opt_remediation(rem)
                .with_opt_typed_action(action),
            );
        }
        ConstructNoveltyStatus::HomologComplexKnown => {
            let rem = top_pdb.map(|id| {
                format!(
                    "Use homologous experimental PDB template {id} to guide domain boundaries and interface geometry."
                )
            });
            let action = top_pdb.and_then(DiagnosticAction::open_pdb_from_str);
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Info,
                    AuditIssueCode::PdbHomologTemplateAvailable,
                    novelty_note.to_owned(),
                )
                .with_opt_remediation(rem)
                .with_opt_typed_action(action),
            );
        }
        ConstructNoveltyStatus::NovelMonomer | ConstructNoveltyStatus::NovelComplex => {
            if allow_novel_target_pass {
                sink.emit_pass_complex(AuditPassCode::PdbNovelTargetPass);
            }
        }
        ConstructNoveltyStatus::None => {}
    }
}

/// Emits paralog competition, monomer assembly, and PDB novelty diagnostics in canonical order.
pub(crate) fn emit_pdb_novelty_and_assembly_diagnostics(
    novelty_eval: &PdbNoveltyEvaluation,
    allow_novel_target_pass: bool,
    sink: &mut DiagnosticSink,
) {
    emit_paralog_competition_findings(&novelty_eval.paralog_competitions, sink);
    emit_monomer_assembly_outcome(&novelty_eval.monomer_assembly_outcome, sink);
    append_novelty_diagnostics(
        novelty_eval.novelty_status,
        &novelty_eval.novelty_note,
        &novelty_eval.shared_pdb_assemblies,
        allow_novel_target_pass,
        sink,
    );
}

/// Emits deferred multimer `NO_TM_IN_MEMBRANE_INTENT` warnings post-Stage-3 (`INV-AUDIT-ADT-TRUST-7`),
/// consuming the Stage-3/multimer unbridged soluble chain IDs from
/// [`find_unbridged_membrane_soluble_chains`].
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
        let issue = super::one_d_and_topology::build_no_tm_in_membrane_intent_issue(chain_id);
        raw_sink.emit_issue(issue);
    }
}

/// Emits complex-level `Warning: COMPLEX_BUFFER_PH_CONFLICT` strictly when Stage-3 unique subunit
/// isoelectric exclusion bands (`[pI - 0.50, pI + 0.50]`) leave no contiguous safe co-lysis pH
/// window of width `>= 0.20 pH` across `pH 6.00..=8.50` (`INV-7`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`,
/// bit-identical to `web/src/views/multimer/ph_window.ts`).
pub(crate) fn emit_complex_buffer_ph_conflict_diagnostic(
    summaries: &[crate::ChainEvaluatedSummary],
    stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    raw_sink: &mut DiagnosticSink,
) {
    if !stoichiometry.is_multimer() {
        return;
    }
    let subunits: Vec<pvault_core::biophysics::ComplexSubunitPiInput> = summaries
        .iter()
        .filter_map(|s| match s.as_evaluated_ref() {
            crate::EvaluatedChainRef::Unique(u) => {
                Some(pvault_core::biophysics::ComplexSubunitPiInput {
                    chain_id: u.chain_id,
                    buffer_audit: u.buffer_audit,
                })
            }
            crate::EvaluatedChainRef::IdenticalCopy => None,
        })
        .collect();
    if let pvault_core::biophysics::ComplexColysisBandEvaluation::NoJointSafeWindow {
        widest_gap_x100,
        min_pi_x100,
        max_pi_x100,
        subunit_count,
        crashed_ph74_chain_ids,
        has_non_finite_pi,
    } = pvault_core::biophysics::evaluate_complex_colysis_bands(&subunits)
    {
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
            let crashed_label = super::format_offending_chain_ids(&crashed_ph74_chain_ids);
            let crashed_clause = if crashed_label.is_empty() {
                String::new()
            } else {
                format!("; pH 7.40 isoelectric overlap on {crashed_label}")
            };
            format!(
                "No joint safe co-lysis pH window (>= 0.20 pH clearance outside +/-0.50 pH of all subunit pIs) exists across {subunit_count} unique subunits over pH 6.00..=8.50{pi_range} (widest safe gap {widest:.2} pH{crashed_clause})."
            )
        };
        raw_sink.emit_issue(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                AuditIssueCode::ComplexBufferPhConflict,
                detail,
            )
            .with_chain_ids(crashed_ph74_chain_ids)
            .with_remediation(
                "Express/purify conflicting subunits separately at their respective optimal pHs before in vitro reconstitution, increase ionic strength / add stabilizing cosolvents (e.g., 300-500 mM NaCl, 5-10% glycerol, or L-Arg/L-Glu), or attach a solubility/charge-shifting fusion tag (e.g., MBP/SUMO) to separate subunit pIs.",
            ),
        );
    }
}
