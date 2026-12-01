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
    ParalogCompetitionFinding, PdbNoveltyEvaluation, is_o2_labile_fes_hint,
};
use pvault_core::biophysics::{ConstructDiagnosticCategory, EffectiveExpressionHost};

/// Emits complex pairing / compartment co-localization diagnostics from frozen Stage-4
/// [`ComplexPairingEvaluation`] into `sink`.
pub(crate) fn emit_complex_pairing_diagnostic(
    eval: &ComplexPairingEvaluation,
    sink: &mut DiagnosticSink,
) {
    let cat = ConstructDiagnosticCategory::MultimerCoEvolution;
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
                    cat,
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
                    cat,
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
                    cat,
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
                    cat,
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

fn extend_unique_sorted_chain_ids(dst: &mut Vec<u32>, src: &[u32]) {
    if src.is_empty() {
        return;
    }
    dst.extend(src.iter().copied().filter(|&id| id > 0));
    dst.sort_unstable();
    dst.dedup();
}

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
    small_molecule: CofactorClassBucket<'a>,
}

impl ClassifiedCofactorBuckets<'_> {
    #[inline]
    fn has_only_small_molecule_ligands(&self) -> bool {
        self.fes_labels.is_empty()
            && self.prosthetic.is_empty()
            && self.folding.is_empty()
            && self.substrate.is_empty()
            && !self.small_molecule.is_empty()
    }
}

fn partition_cofactor_buckets(
    all_annotations: &[CofactorAnnotationDto],
) -> ClassifiedCofactorBuckets<'_> {
    use pvault_core::types::CofactorClass;

    let mut b = ClassifiedCofactorBuckets::default();
    for ann in all_annotations {
        match ann.cofactor_class {
            CofactorClass::ProstheticMetalOrRedox => {
                if is_o2_labile_fes_hint(&ann.label) {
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
            CofactorClass::SmallMoleculeLigandOrInhibitor => {
                b.small_molecule.push(
                    &ann.label,
                    ann.provenance,
                    &ann.chain_ids,
                    None,
                    ann.pdb_holo_occupancy,
                );
            }
        }
    }
    b
}

fn emit_small_molecule_ligand_diagnostic(
    small_molecule: &CofactorClassBucket<'_>,
    sink: &mut DiagnosticSink,
) {
    let message = if !small_molecule.pdb_holo_labels.is_empty()
        && small_molecule.geometry_3d_labels.is_empty()
        && small_molecule.motif_1d_labels.is_empty()
    {
        format!(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket: {}. Pocket residues are protected from surface mutagenesis.",
            small_molecule.pdb_holo_labels.join(", ")
        )
    } else if small_molecule.pdb_holo_labels.is_empty() {
        small_molecule.format_message(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket",
            "3D-geometry-inferred small-molecule ligand candidate(s) without crystallographic holo verification",
            "Sequence/annotation small-molecule ligand or enzyme hint(s) without 3D holo verification",
        )
    } else {
        let mut extras = Vec::new();
        if !small_molecule.geometry_3d_labels.is_empty() {
            extras.push(format!(
                "additional 3D-geometry-inferred apo candidate(s): {}",
                small_molecule.geometry_3d_labels.join(", ")
            ));
        }
        if !small_molecule.motif_1d_labels.is_empty() {
            extras.push(format!(
                "additional unverified 1D annotation hint(s): {}",
                small_molecule.motif_1d_labels.join(", ")
            ));
        }
        format!(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket: {} (pocket residues protected from surface mutagenesis); {}.",
            small_molecule.pdb_holo_labels.join(", "),
            extras.join("; ")
        )
    };
    sink.emit_issue(
        AuditIssueDto::for_complex(
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditIssueCode::CofactorSmallMoleculeLigandNote,
            message,
        )
        .with_chain_ids(small_molecule.chain_ids.clone())
        .with_remediation(
            "Reference only; non-cofactor small-molecule ligands, synthetic inhibitors, or sequence enzyme annotations do NOT require expression-media supplementation.",
        ),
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
        let mut item = AuditIssueDto::for_complex(
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditIssueCode::FeSClusterO2LabileWarn,
            format!(
                "O2-labile iron-sulfur / Radical SAM prosthetic cofactor(s) detected: {}.",
                buckets.fes_labels.join(", ")
            ),
        )
        .with_chain_ids(buckets.fes_chain_ids.clone())
        .with_remediation(fes_remediation);
        if let Some(post) = buckets.fes_posterior {
            item = item.with_calibrated_evidence(
                pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
            );
        }
        sink.emit_issue(item);
    }
    if !buckets.prosthetic.is_empty() {
        let message = buckets.prosthetic.format_message(
            "Structurally coordinated prosthetic metal / redox cofactor(s) verified",
            "3D-geometry-inferred prosthetic metal / redox cofactor candidate(s) (apo coordination geometry, no crystallographic holo ligand)",
            "Prosthetic metal / redox cofactor candidate(s) detected (1D motif/Pfam, unverified in 3D)",
        );
        let mut item = AuditIssueDto::for_complex(
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditIssueCode::CofactorSupplementationHint,
            message,
        )
        .with_chain_ids(buckets.prosthetic.chain_ids.clone())
        .with_remediation(
            "Supplement expression media and lysis/purification buffers with the required prosthetic metal ions or tight redox cofactors (omit EDTA for metalloproteins).",
        );
        if let Some(post) = buckets.prosthetic.best_posterior {
            item = item.with_calibrated_evidence(
                pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
            );
        }
        sink.emit_issue(item);
    }
    if !buckets.folding.is_empty() {
        let message = buckets.folding.format_message(
            "3D-verified folding-essential ligand(s) detected",
            "3D-geometry-inferred folding-essential ligand candidate(s) (apo coordination geometry, no crystallographic holo ligand)",
            "Folding-essential ligand candidate(s) detected (1D motif/Pfam, unverified in 3D)",
        );
        let mut item = AuditIssueDto::for_complex(
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditIssueCode::CofactorBufferStabilityHint,
            message,
        )
        .with_chain_ids(buckets.folding.chain_ids.clone())
        .with_remediation(
            "Include required fold-stabilizing divalent cations (e.g., 1-5 mM Mg2+/Mn2+/Ca2+, omitting EDTA) or tight nucleotide stabilizers (e.g., GDP/GTP) in lysis and purification buffers.",
        );
        if let Some(post) = buckets.folding.best_posterior {
            item = item.with_calibrated_evidence(
                pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
            );
        }
        sink.emit_issue(item);
    }
    if !buckets.substrate.is_empty() {
        let message = buckets.substrate.format_message(
            "3D-observed reversible catalytic substrate / co-substrate(s)",
            "3D-geometry-inferred reversible catalytic substrate / co-substrate candidate(s) (apo geometry, no crystallographic holo ligand)",
            "Reversible catalytic substrate / co-substrate motif(s) (unverified in 3D)",
        );
        let mut item = AuditIssueDto::for_complex(
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditIssueCode::CofactorSubstrateNote,
            message,
        )
        .with_chain_ids(buckets.substrate.chain_ids.clone())
        .with_remediation(
            "Assay and co-crystallization reference only; reversible catalytic substrates do NOT require expression-media supplementation.",
        );
        if let Some(post) = buckets.substrate.best_posterior {
            item = item.with_calibrated_evidence(
                pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
            );
        }
        sink.emit_issue(item);
    }
    if buckets.has_only_small_molecule_ligands() {
        emit_small_molecule_ligand_diagnostic(&buckets.small_molecule, sink);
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
                ConstructDiagnosticCategory::StructuralNovelty,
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
        } => {
            let (message, remediation) = if total_chains == copies {
                let noun = format_homomer_stoichiometry_noun(*copies);
                (
                    format!(
                        "Experimental template {template_label} is a biological {noun} (Assembly 1 stoichiometry = {copies} identical copies); monomer audit leaves surface patches unmasked."
                    ),
                    format!(
                        "Consider auditing this construct as a {copies}-chain homo-oligomer to enable homomeric 3D interface masking (quaternary_interface_mask) and avoid flagging buried oligomerization interfaces as aggregation-prone surface patches."
                    ),
                )
            } else {
                (
                    format!(
                        "Experimental template {template_label} contains {copies} copies of this subunit within a {total_chains}-chain biological assembly (Assembly 1); monomer audit leaves surface patches unmasked."
                    ),
                    format!(
                        "Consider auditing this construct with its oligomeric partners ({copies} copies / {total_chains}-chain assembly) to enable quaternary 3D interface masking (quaternary_interface_mask) and avoid flagging buried oligomerization interfaces as aggregation-prone surface patches."
                    ),
                )
            };
            sink.emit_issue(
                AuditIssueDto::for_chain(
                    *chain_id,
                    AuditIssueSeverity::Info,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    None,
                    AuditIssueCode::PdbNativeHomooligomerInfo,
                    message,
                )
                .with_remediation(remediation),
            );
        }
    }
}

pub(crate) fn format_homolog_complex_coverage_range_note(
    novelty_note: &str,
    top_assembly: Option<&SharedPdbAssemblyDto>,
) -> String {
    let Some(top) = top_assembly.filter(|a| a.subunit_mappings.len() >= 2) else {
        return novelty_note.to_owned();
    };
    let min_cov = top
        .subunit_mappings
        .iter()
        .map(|m| m.cov_query)
        .min()
        .unwrap_or(top.max_cov_query);
    let max_cov = top
        .subunit_mappings
        .iter()
        .map(|m| m.cov_query)
        .max()
        .unwrap_or(top.max_cov_query);
    if min_cov >= max_cov {
        return novelty_note.to_owned();
    }
    let needle = format!("{}% query coverage", top.max_cov_query);
    if novelty_note.contains(&needle) {
        novelty_note.replacen(&needle, &format!("{min_cov}..{max_cov}% query coverage"), 1)
    } else {
        novelty_note.to_owned()
    }
}

pub(crate) fn append_novelty_diagnostics(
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
                    ConstructDiagnosticCategory::StructuralNovelty,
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
            let message = format_homolog_complex_coverage_range_note(
                novelty_note,
                shared_pdb_assemblies.first(),
            );
            sink.emit_issue(
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Info,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    AuditIssueCode::PdbHomologTemplateAvailable,
                    message,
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

/// Minimum 1D sequence identity (`80%`) on both subunits required for a shared PDB assembly to
/// qualify as a verified membrane co-complex bridging a soluble accessory partner to a TM-positive
/// subunit (`INV-AUDIT-ADT-TRUST-7`).
const VERIFIED_MEMBRANE_COCOMPLEX_MIN_PCT_ID: u8 = 80;

/// Emits deferred multimer `NO_TM_IN_MEMBRANE_INTENT` warnings post-Stage-3 and strictly BEFORE
/// `dedup_all_reconciled_post_crop_diagnostics` (`INV-AUDIT-ADT-TRUST-7`), purely suppressing the
/// warning on a 0-TM soluble chain when a verified PDB co-complex (`pct_id_1d >= 80%` on both
/// subunits) bridges it to at least one TM-positive partner in the same request (e.g., `HLA-A` +
/// `B2M`), guaranteeing 100% chain-order permutation invariance and strict `post_crop` parity.
pub(crate) fn emit_complex_membrane_intent_diagnostics(
    summaries: &[crate::ChainEvaluatedSummary],
    stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    cropped_chain_ids: &[u32],
    policy: super::AuditPolicyContext,
    raw_sink: &mut DiagnosticSink,
    pre_dedup_post_crop_sink: &mut DiagnosticSink,
) {
    if policy.intent != pvault_core::biophysics::ConstructCompartmentIntent::Membrane
        || !stoichiometry.is_multimer()
    {
        return;
    }
    let is_tm_positive = |cid: u32| -> bool {
        summaries
            .iter()
            .find(|s| s.chain_id == cid)
            .is_some_and(|s| s.biology.topology != crate::chain_eval::ChainTopologyClass::Globular)
    };
    for raw_summary in summaries {
        let crate::EvaluatedChainRef::Unique(summary) = raw_summary.as_evaluated_ref() else {
            continue;
        };
        if summary.biology.topology != crate::chain_eval::ChainTopologyClass::Globular {
            continue;
        }
        let bridged_to_tm_partner = shared_pdb_assemblies.iter().any(|asm| {
            let mut has_self = false;
            let mut has_tm_partner = false;
            for m in &asm.subunit_mappings {
                if m.pct_id_1d < VERIFIED_MEMBRANE_COCOMPLEX_MIN_PCT_ID {
                    continue;
                }
                let canonical_cid = summaries
                    .iter()
                    .find(|s| s.chain_id == m.query_chain_id)
                    .map_or(m.query_chain_id, |s| {
                        s.identical_to_chain_id.unwrap_or(s.chain_id)
                    });
                if canonical_cid == summary.chain_id {
                    has_self = true;
                } else if is_tm_positive(canonical_cid) {
                    has_tm_partner = true;
                }
            }
            has_self && has_tm_partner
        });
        if bridged_to_tm_partner {
            continue;
        }
        let issue =
            super::one_d_and_topology::build_no_tm_in_membrane_intent_issue(summary.chain_id);
        if cropped_chain_ids.contains(&summary.chain_id) {
            pre_dedup_post_crop_sink.emit_issue(issue.clone());
        }
        raw_sink.emit_issue(issue);
    }
}

/// Emits deferred `ORGANELLE_TARGETING_CHECK_SKIPPED` records strictly BEFORE
/// `dedup_all_reconciled_post_crop_diagnostics` (`INV-AUDIT-WRITEONLY-SINK-1`,
/// `INV-W3C-HYGIENE-TOTALITY-3`).
///
/// When `opt_out_collapse_mask.defers_organelle_skip()` holds and every unique chain in the
/// complex skipped under `NoExperimental3dReference` (e.g., an all-AFDB multi-chain complex),
/// emits a single complex-scoped (`chain_id: None`) entry instead of `N` duplicate per-chain rows;
/// otherwise emits exact per-chain skips into `raw_sink` and `pre_dedup_post_crop_sink`.
pub(crate) fn emit_deferred_organelle_skipped_diagnostics(
    summaries: &[crate::ChainEvaluatedSummary],
    opt_out_collapse_mask: super::ComplexOptOutCollapseMask,
    cropped_chain_ids: &[u32],
    raw_sink: &mut DiagnosticSink,
    pre_dedup_post_crop_sink: &mut DiagnosticSink,
) {
    if !opt_out_collapse_mask.defers_organelle_skip() {
        return;
    }
    let unique: Vec<&crate::ChainEvaluatedSummary> = summaries
        .iter()
        .filter_map(|s| match s.as_evaluated_ref() {
            crate::EvaluatedChainRef::Unique(u) => Some(u),
            crate::EvaluatedChainRef::IdenticalCopy => None,
        })
        .collect();
    if unique.len() >= 2 && unique.iter().all(|s| s.organelle_skip.raw_skipped()) {
        raw_sink.emit_skipped_complex(
            AuditSkippedCode::OrganelleTargetingCheckSkipped,
            format!(
                "All {} unique chains: mature-PDB N-terminal overhang check skipped (no experimental PDB 3D reference >=80% id, >=40 aa).",
                unique.len()
            ),
        );
        return;
    }
    for s in unique {
        if s.organelle_skip.raw_skipped() {
            raw_sink.emit_skipped_chain(
                s.chain_id,
                AuditSkippedCode::OrganelleTargetingCheckSkipped,
                super::one_d_and_topology::ORGANELLE_NO_EXP_3D_SKIP_REASON,
            );
        }
        if s.organelle_skip.cropped_skipped() && cropped_chain_ids.contains(&s.chain_id) {
            pre_dedup_post_crop_sink.emit_skipped_chain(
                s.chain_id,
                AuditSkippedCode::OrganelleTargetingCheckSkipped,
                super::one_d_and_topology::ORGANELLE_NO_EXP_3D_SKIP_REASON,
            );
        }
    }
}
