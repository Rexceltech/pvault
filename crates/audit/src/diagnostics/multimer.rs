//! Stage-4 Multimer Pairing, Compartment Co-Localization, Cofactor, & PDB Novelty Emission
//! (`pvault_audit::diagnostics::multimer`, `INV-AUDIT-WRITEONLY-SINK-1`).

use super::codes::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use super::sink::DiagnosticSink;
use crate::dto::{
    AuditConflictDto, AuditObservationDto, CofactorAnnotationDto, ConstructNoveltyStatus,
    DiagnosticAction, SharedPdbAssemblyDto,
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
        ComplexPairingDiagOutcome::MonomerSkipped { chain_id } => {
            if let Some(cid) = *chain_id {
                sink.emit_skipped_chain(
                    cid,
                    AuditSkippedCode::MultimerPairingSkipped,
                    "Single-chain monomer construct; inter-chain taxonomic species pairing and operon proximity checks skipped.",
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
        ComplexPairingDiagOutcome::CompartmentConflictVerifiedPdb { chain_ids }
        | ComplexPairingDiagOutcome::CompartmentConflictError { chain_ids } => {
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
            CofactorClass::SmallMoleculeLigandOrInhibitor => {}
        }
    }
    b
}

struct CofactorBucketEmitSpec {
    code: AuditObservationCode,
    message: String,
    chain_ids: Vec<u32>,
    posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
}

fn emit_cofactor_bucket_observation(spec: CofactorBucketEmitSpec, sink: &mut DiagnosticSink) {
    let evidence = spec
        .posterior
        .as_ref()
        .map(pvault_core::biophysics::project_cofactor_diagnostic_evidence);
    sink.emit_observation(
        AuditObservationDto::for_complex(spec.code, spec.message)
            .with_chain_ids(spec.chain_ids)
            .with_opt_calibrated_evidence(evidence),
    );
}

/// Emits complex cofactor supplementation / buffer-stability / substrate / Fe-S / skipped
/// diagnostics from aggregated complex [`CofactorAnnotationDto`] records into `sink`.
pub(crate) fn emit_complex_cofactor_diagnostics(
    all_annotations: &[CofactorAnnotationDto],
    sink: &mut DiagnosticSink,
) {
    if all_annotations.is_empty() {
        sink.emit_skipped_complex(
            AuditSkippedCode::CofactorCheckSkipped,
            "No BioLiP2-filtered 3D holo ligand or sequence/UniProt metal/cofactor motif detected; cofactor supplementation check skipped (apo-compatible unless an unmodeled ligand is required).",
        );
        return;
    }
    emit_classified_cofactor_diagnostics(all_annotations, sink);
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
                posterior: buckets.fes_posterior,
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
                posterior: bucket.best_posterior,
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

/// Emits deferred multimer `NO_TM_IN_MEMBRANE_INTENT` conflicts post-Stage-3 (`INV-AUDIT-ADT-TRUST-7`),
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
        let conflict = super::one_d_and_topology::build_no_tm_in_membrane_intent_conflict(chain_id);
        raw_sink.emit_conflict(conflict);
    }
}

/// Unified `0..chain_summaries.len()` inputs for deferred multimer isoelectric crash and
/// complex co-lysis buffer band-exclusion evaluation (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-SEAM-5`,
/// `INV-W1-REDOX-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`).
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

fn evaluate_component_buffer_audit(
    summaries: &[crate::ChainEvaluatedSummary],
    active_classes: &[ActiveExpressedClass],
    comp_es: &[usize],
) -> (pvault_core::biophysics::IsoelectricBufferAuditDto, bool) {
    if comp_es.len() >= 2 {
        let mut g = 0u32;
        for &e in comp_es {
            g = if g == 0 {
                active_classes[e].valid_count
            } else {
                gcd_u32(g, active_classes[e].valid_count)
            };
        }
        let g = g.max(1);
        let inputs: Vec<pvault_core::biophysics::CovalentChainChargeInput> = comp_es
            .iter()
            .filter_map(|&e| {
                summaries[active_classes[e].rep_idx]
                    .covalent_charge_input
                    .map(|ci| ci.with_copy_weight((active_classes[e].valid_count / g).max(1)))
            })
            .collect();
        if inputs.len() == comp_es.len() {
            return (
                pvault_core::biophysics::evaluate_covalent_complex_buffer_audit(&inputs),
                true,
            );
        }
    }
    let rep_idx = active_classes[comp_es[0]].rep_idx;
    (summaries[rep_idx].buffer_audit, false)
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
            AuditObservationDto::for_complex(AuditObservationCode::ComplexBufferPhConflict, detail)
                .with_chain_ids(expanded_crashed_ids),
        );
    }
}

/// Emits deferred multimer `ISOELECTRIC_CRASH_PH74` (after oxidizing-intent covalent
/// disulfide-linked connected-component partitioning) and complex-level
/// `COMPLEX_BUFFER_PH_CONFLICT` observations (`INV-7`, `INV-SEAM-5`, `INV-W1-REDOX-SSOT-1`,
/// `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-W7-10`, bit-identical to `web/src/views/multimer/ph_window.ts`).
///
/// Returns `(rep_chain_idx0, covalent_component_buffer_audit)` pairs for every canonical non-stub
/// representative chain belonging to a multi-chain covalently disulfide-linked component so
/// `ChainViabilityDto::buffer_audit` reconciles to the active covalent complex (`INV-W7-10`)
/// while preserving monomer `cleavage_profile.mature_pi`.
pub(crate) fn emit_complex_isoelectric_and_buffer_diagnostics(
    spec: &ComplexBufferEvalInput<'_>,
    raw_sink: &mut DiagnosticSink,
) -> Vec<(usize, pvault_core::biophysics::IsoelectricBufferAuditDto)> {
    use std::collections::BTreeMap;

    if !spec.stoichiometry.is_multimer() {
        return Vec::new();
    }
    let (active_classes, components) = partition_active_covalent_components(spec);
    if components.is_empty() {
        return Vec::new();
    }

    let mut subunits: Vec<pvault_core::biophysics::ComplexSubunitPiInput> =
        Vec::with_capacity(components.len());
    let mut rep_to_members: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut reconciled_covalent_audits: Vec<(
        usize,
        pvault_core::biophysics::IsoelectricBufferAuditDto,
    )> = Vec::new();

    for comp_es in &components {
        let (comp_audit, is_covalent_multichain) =
            evaluate_component_buffer_audit(spec.chain_summaries, &active_classes, comp_es);
        let mut member_chain_ids: Vec<u32> = Vec::new();
        for &e in comp_es {
            extend_unique_sorted_chain_ids(
                &mut member_chain_ids,
                &active_classes[e].member_chain_ids,
            );
        }
        let rep_chain_id = member_chain_ids
            .first()
            .copied()
            .unwrap_or(active_classes[comp_es[0]].rep_chain_id);

        if is_covalent_multichain {
            for &e in comp_es {
                reconciled_covalent_audits.push((active_classes[e].rep_idx, comp_audit));
            }
            if comp_audit.crashes_1d_at_ph74() {
                raw_sink.emit_observation(
                    AuditObservationDto::for_complex(
                        AuditObservationCode::IsoelectricCrashPh74,
                        format!(
                            "Calculated covalent disulfide-linked complex isoelectric point (pI {:.2}, {} covalently linked subunits) lies within +/-0.50 pH units of physiological pH 7.40 (net charge {:+.1}); neutral PBS/Tris buffers carry elevated isoelectric precipitation risk.",
                            comp_audit.active_pi,
                            comp_es.len(),
                            comp_audit.net_charge_ph74,
                        ),
                    )
                    .with_chain_ids(member_chain_ids.clone()),
                );
            }
            rep_to_members.insert(rep_chain_id, member_chain_ids);
        } else {
            super::one_d_and_topology::append_isoelectric_crash_diagnostic_for_audit(
                rep_chain_id,
                &comp_audit,
                raw_sink,
            );
        }
        subunits.push(
            pvault_core::biophysics::ComplexSubunitPiInput::from_buffer_audit(
                rep_chain_id,
                comp_audit,
            ),
        );
    }

    emit_colysis_band_conflict_for_components(&subunits, &rep_to_members, raw_sink);
    reconciled_covalent_audits
}
