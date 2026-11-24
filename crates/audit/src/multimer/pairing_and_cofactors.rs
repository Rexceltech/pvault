//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, & Complex Cofactor Aggregation.

use super::{ComplexPairingEvaluation, MultimerPairingContext};
use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{
    ChainViabilityDto, CofactorAnnotationDto, ConstructDiagnosticItemDto, SharedPdbAssemblyDto,
};
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};
use pvault_core::types::SeqId;
use pvault_query::colabfold::{MultimerPairingSummary, SynthesizedPairedMsa};
use pvault_storage::backend::VaultStorage;

/// Minimum per-subunit 1D sequence identity (`>= 80%`) required for an experimental PDB
/// co-complex assembly to bridge conflicting macro-compartments (aligned bit-for-bit with
/// `coherence.rs` Rule 2).
const VERIFIED_COCOMPLEX_MIN_PCT_ID: u8 = 80;

fn emit_homomer_coevolution_skipped(
    chains: &[ChainViabilityDto],
    total_chain_count: usize,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let hints = chains
        .first()
        .map_or(&[][..], |c| c.compartment_hints.as_slice());
    let compartment_summary = if hints.is_empty() {
        format!(
            "Homo-oligomer ({total_chain_count} identical copies; cross-family taxonomic/operon co-evolution pairing not applicable)."
        )
    } else {
        format!(
            "Homo-oligomer ({total_chain_count} identical copies; single subunit localization: {}).",
            hints.join(", ")
        )
    };
    diagnostics.push(ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::MultimerCoEvolution,
        AuditDiagnosticCode::HomomerCoevolutionSkipped,
        format!(
            "All {total_chain_count} chains share an identical subunit sequence (homo-oligomer); cross-family taxonomic species pairing and operon co-evolution checks do not apply."
        ),
    ));
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary,
        paired_species_count: 0,
        operon_pair_count: 0,
    }
}

fn emit_monomer_pairing_skipped(
    chains: &[ChainViabilityDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    if let Some(first) = chains.first() {
        diagnostics.push(ConstructDiagnosticItemDto::for_chain(
            first,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::MultimerCoEvolution,
            None,
            AuditDiagnosticCode::MultimerPairingSkipped,
            "Single-chain monomer construct; inter-chain taxonomic species pairing, operon proximity, and compartment co-localization checks skipped.".to_owned(),
        ));
    }
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary:
            "Monomer target (inter-chain pairing and compartment cross-check not applicable)."
                .to_owned(),
        paired_species_count: 0,
        operon_pair_count: 0,
    }
}

fn format_zero_paired_species_prose(
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
) -> (String, String) {
    let unique_count = ctx.unique_subunit_count.max(1);
    let total_count = ctx.total_chain_count.max(unique_count);
    let scope_nouns = if unique_count < total_count {
        format!("{unique_count} unique subunit families ({total_count} total chains)")
    } else {
        format!("{unique_count} chains")
    };
    let vault_scope = ctx
        .vault_name
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map_or_else(
            || "taxonomic pairing index".to_owned(),
            |v| format!("taxonomic pairing index ({v})"),
        );
    let has_partial_subset = unique_count >= 3
        && summary.max_subset_chains_paired >= 2
        && usize::from(summary.max_subset_chains_paired) < unique_count;
    let unit_noun = if unique_count < total_count {
        "unique subunits"
    } else {
        "chains"
    };
    let message = if has_partial_subset {
        if ctx.is_uniref_vault {
            let reason = if ctx.has_paralog_competition {
                "competing paralogous subunits or lineage-restricted family members prevent full N-way co-occurrence"
            } else {
                "one or more lineage-restricted subunits lack simultaneous taxonomic co-occurrence"
            };
            format!(
                "0 shared species found across all {scope_nouns} in {vault_scope} (up to {}/{unique_count} {unit_noun} share a common species); {reason}.",
                summary.max_subset_chains_paired
            )
        } else {
            format!(
                "0 shared species found across all {scope_nouns} in {vault_scope} (up to {}/{unique_count} {unit_noun} share a common species); audit against a wider taxonomic vault (e.g., UniRef30) for full N-way pairing.",
                summary.max_subset_chains_paired
            )
        }
    } else if ctx.has_paralog_competition {
        format!(
            "0 shared species found across all {scope_nouns} simultaneously in {vault_scope}; competing paralogous subunits may represent alternative isoforms."
        )
    } else {
        format!(
            "0 shared species found across {scope_nouns} in {vault_scope}; {unit_noun} may not co-evolve in the same organism."
        )
    };

    let active_vault_clause = ctx
        .vault_name
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map_or_else(String::new, |v| format!(" in active vault '{v}'"));
    let remediation = match (ctx.is_uniref_vault, ctx.has_paralog_competition) {
        (true, true) => format!(
            "Partition competing paralogous isoforms{active_vault_clause} into separate stoichiometric sub-complexes, or verify lineage-restricted accessory subunit pairing."
        ),
        (true, false) => format!(
            "Verify that all chains co-assemble in a shared taxon{active_vault_clause} or audit core sub-complexes separately when lineage-specific accessory subunits are present."
        ),
        (false, true) => format!(
            "Partition competing paralogous isoforms{active_vault_clause} into separate stoichiometric sub-complexes, or audit against a wider taxonomic vault (e.g., UniRef30)."
        ),
        (false, false) => format!(
            "Verify that chains form a biological complex in a shared taxon{active_vault_clause} or audit against a wider taxonomic vault (e.g., UniRef30)."
        ),
    };
    (message, remediation)
}

struct CompartmentConflictSummary {
    intra_label: String,
    extra_label: String,
    chain_ids: Vec<u32>,
}

fn collect_compartment_conflict_summary(
    chains: &[ChainViabilityDto],
) -> Option<CompartmentConflictSummary> {
    let mut intra_ids = Vec::new();
    let mut extra_ids = Vec::new();
    for chain in chains {
        match classify_chain_conflict_compartment(chain) {
            ChainConflictCompartment::PureIntracellular => intra_ids.push(chain.chain_id),
            ChainConflictCompartment::PureExtracellular => extra_ids.push(chain.chain_id),
            ChainConflictCompartment::Abstain => {}
        }
    }
    if intra_ids.is_empty() || extra_ids.is_empty() {
        return None;
    }
    let intra_label = crate::diagnostics::complex_buffer::format_offending_chain_ids(&intra_ids);
    let extra_label = crate::diagnostics::complex_buffer::format_offending_chain_ids(&extra_ids);
    let mut chain_ids = intra_ids;
    chain_ids.extend(extra_ids);
    chain_ids.sort_unstable();
    chain_ids.dedup();
    Some(CompartmentConflictSummary {
        intra_label,
        extra_label,
        chain_ids,
    })
}

/// Returns the first experimental PDB co-complex ID bridging at least one `PureIntracellular`
/// and at least one `PureExtracellular` conflicting subunit with `pct_id_1d >= 80` per subunit,
/// matching `coherence.rs` Rule 2 with zero heap allocations.
fn find_verified_bridging_co_complex_pdb_id<'a>(
    chains: &[ChainViabilityDto],
    conflict_chain_ids: &[u32],
    assemblies: &'a [SharedPdbAssemblyDto],
) -> Option<&'a str> {
    for asm in assemblies {
        let mut has_verified_intra = false;
        let mut has_verified_extra = false;
        for m in &asm.subunit_mappings {
            if m.pct_id_1d < VERIFIED_COCOMPLEX_MIN_PCT_ID
                || conflict_chain_ids.binary_search(&m.query_chain_id).is_err()
            {
                continue;
            }
            if let Some(chain) = chains.iter().find(|c| c.chain_id == m.query_chain_id) {
                match classify_chain_conflict_compartment(chain) {
                    ChainConflictCompartment::PureIntracellular => has_verified_intra = true,
                    ChainConflictCompartment::PureExtracellular => has_verified_extra = true,
                    ChainConflictCompartment::Abstain => {}
                }
            }
            if has_verified_intra && has_verified_extra {
                return Some(asm.pdb_id.as_str());
            }
        }
    }
    None
}

fn emit_compartment_conflict_outcome(
    conflict: CompartmentConflictSummary,
    verified_pdb: Option<&str>,
    summary: MultimerPairingSummary,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if let Some(pdb_id) = verified_pdb {
        let msg = format!(
            "Compartment mismatch across chains (intracellular: {} vs. secreted/extracellular: {}), but experimental PDB co-complex '{}' (>= {VERIFIED_COCOMPLEX_MIN_PCT_ID}% subunit identity) proves physical complex formation.",
            conflict.intra_label, conflict.extra_label, pdb_id
        );
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                msg.clone(),
            )
            .with_chain_ids(conflict.chain_ids)
            .with_remediation(
                "Experimental PDB co-complex confirms physical binding; strip the secretory signal peptide/leader from the extracellular subunit if co-expressing both chains in a single cytosolic compartment (or purify separately and reconstitute in vitro).",
            ),
        );
        ComplexPairingEvaluation {
            compartment_conflict: false,
            compartment_summary: msg,
            paired_species_count,
            operon_pair_count,
        }
    } else {
        let msg = format!(
            "Compartment mismatch across chains (intracellular: {} vs. secreted/extracellular: {}); verify biological co-localization.",
            conflict.intra_label, conflict.extra_label
        );
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                msg.clone(),
            )
            .with_chain_ids(conflict.chain_ids)
            .with_remediation(
                "Verify that all chains co-localize in the same subcellular compartment or crop extracellular chains to interacting cytosolic domains.",
            ),
        );
        ComplexPairingEvaluation {
            compartment_conflict: true,
            compartment_summary: msg,
            paired_species_count,
            operon_pair_count,
        }
    }
}

fn emit_multimer_pairing_and_compartment_outcome(
    chains: &[ChainViabilityDto],
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if let Some(conflict) = collect_compartment_conflict_summary(chains) {
        let verified_pdb = find_verified_bridging_co_complex_pdb_id(
            chains,
            &conflict.chain_ids,
            ctx.shared_pdb_assemblies,
        );
        return emit_compartment_conflict_outcome(conflict, verified_pdb, summary, diagnostics);
    }
    if paired_species_count == 0 {
        let has_partial_subset = ctx.unique_subunit_count >= 3
            && summary.max_subset_chains_paired >= 2
            && usize::from(summary.max_subset_chains_paired) < ctx.unique_subunit_count;
        let (msg, remediation) = format_zero_paired_species_prose(summary, ctx);
        let severity = if has_partial_subset {
            ConstructDiagnosticSeverity::Info
        } else {
            ConstructDiagnosticSeverity::Warning
        };
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                severity,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerZeroPairedSpecies,
                msg.clone(),
            )
            .with_remediation(remediation),
        );
        return ComplexPairingEvaluation {
            compartment_conflict: false,
            compartment_summary: msg,
            paired_species_count: 0,
            operon_pair_count: 0,
        };
    }
    let msg = if ctx.unique_subunit_count < ctx.total_chain_count {
        format!(
            "{paired_species_count} species-paired ortholog rows across {} unique subunit families ({} total chains; {operon_pair_count} operon-proximal pairs, rank delta <= 10).",
            ctx.unique_subunit_count, ctx.total_chain_count
        )
    } else {
        format!(
            "{paired_species_count} species-paired ortholog rows ({operon_pair_count} operon-proximal pairs, rank delta <= 10)."
        )
    };
    diagnostics.push(ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Pass,
        ConstructDiagnosticCategory::MultimerCoEvolution,
        AuditDiagnosticCode::MultimerSpeciesPairing,
        msg.clone(),
    ));
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary: msg,
        paired_species_count,
        operon_pair_count,
    }
}

/// Closed macro-compartment classification for multimer co-localization conflict detection
/// (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainConflictCompartment {
    Abstain = 0,
    PureIntracellular = 1,
    PureExtracellular = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ChainConflictCompartment>>() == 1);

/// Classifies a chain into a pure conflict macro-compartment using curated/consensus
/// `compartment_hints` first, falling back to first-principles biophysical indicators
/// (`SP || >= 2 non-CXXC 3D disulfides` vs. `!SP && tm_helices == 0 && non_cxxc_disulfides == 0`)
/// strictly when `compartment_hints` is empty (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[must_use]
pub(crate) fn classify_chain_conflict_compartment(
    chain: &ChainViabilityDto,
) -> ChainConflictCompartment {
    if !chain.compartment_hints.is_empty() {
        return match crate::linkers_orthologs::CompartmentHintClass::classify(
            &chain.compartment_hints,
        ) {
            crate::linkers_orthologs::CompartmentHintClass::PureExtracellular => {
                ChainConflictCompartment::PureExtracellular
            }
            crate::linkers_orthologs::CompartmentHintClass::PureCytoplasmic
            | crate::linkers_orthologs::CompartmentHintClass::PureIntracellularOrganelle => {
                ChainConflictCompartment::PureIntracellular
            }
            crate::linkers_orthologs::CompartmentHintClass::Empty
            | crate::linkers_orthologs::CompartmentHintClass::MembraneOrSecretoryOrganelle
            | crate::linkers_orthologs::CompartmentHintClass::MixedOrUnknown => {
                ChainConflictCompartment::Abstain
            }
        };
    }

    if chain.tm_helices > 0 {
        return ChainConflictCompartment::Abstain;
    }
    let Some(surf) = chain.surface_audit.as_ref() else {
        // Without a 3D structure to verify disulfides, 0 observed 3D disulfides is missing data
        // rather than proof of an intracellular disulfide-free fold (`INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`).
        return if chain.has_signal_peptide {
            ChainConflictCompartment::PureExtracellular
        } else {
            ChainConflictCompartment::Abstain
        };
    };
    let non_cxxc_disulfides = surf
        .disulfide_pairs
        .iter()
        .filter(|pair| pair.res_j_1based.get().abs_diff(pair.res_i_1based.get()) >= 4)
        .count();
    let interchain_disulfides = usize::from(surf.interchain_disulfide_cysteines_count);
    let total_oxidizing_disulfides = non_cxxc_disulfides.saturating_add(interchain_disulfides);
    if chain.has_signal_peptide || total_oxidizing_disulfides >= 2 {
        ChainConflictCompartment::PureExtracellular
    } else if !chain.has_signal_peptide && chain.tm_helices == 0 && total_oxidizing_disulfides == 0
    {
        ChainConflictCompartment::PureIntracellular
    } else {
        ChainConflictCompartment::Abstain
    }
}

#[cfg(test)]
pub(crate) fn has_multimer_compartment_conflict(chains: &[ChainViabilityDto]) -> bool {
    let mut has_intracellular = false;
    let mut has_extracellular = false;
    for chain in chains {
        match classify_chain_conflict_compartment(chain) {
            ChainConflictCompartment::PureIntracellular => has_intracellular = true,
            ChainConflictCompartment::PureExtracellular => has_extracellular = true,
            ChainConflictCompartment::Abstain => {}
        }
    }
    has_intracellular && has_extracellular
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn is_uniref_or_metagenomic_vault(self, query_vault_name: Option<&str>) -> bool {
        if let Some(v) = query_vault_name {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                let lower = trimmed.to_ascii_lowercase();
                return lower.contains("uniref")
                    || lower.contains("env")
                    || lower.contains("mgnify")
                    || lower.contains("bfd");
            }
        }
        let meta = self.reader().metadata();
        for raw_sid in 1..=8_u32 {
            if let Some(sid) = SeqId::new(raw_sid)
                && let Ok(acc) = meta.get_accession(sid)
                && acc.starts_with("UniRef")
            {
                return true;
            }
        }
        false
    }

    pub(crate) fn evaluate_complex_pairing_and_compartments(
        self,
        chains: &[ChainViabilityDto],
        paired_msa: Option<&SynthesizedPairedMsa>,
        precomputed_paired_counts: Option<MultimerPairingSummary>,
        ctx: MultimerPairingContext<'_>,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> ComplexPairingEvaluation {
        if chains.len() <= 1 {
            return emit_monomer_pairing_skipped(chains, diagnostics);
        }
        if ctx.unique_subunit_count == 1 && ctx.total_chain_count >= 2 {
            return emit_homomer_coevolution_skipped(chains, ctx.total_chain_count, diagnostics);
        }
        let summary = precomputed_paired_counts.unwrap_or_else(|| {
            let (paired_species_count, operon_pair_count) =
                self.count_paired_and_operon_rows(paired_msa);
            let total_chains = u8::try_from(ctx.unique_subunit_count.max(1)).unwrap_or(u8::MAX);
            MultimerPairingSummary {
                paired_species_count,
                operon_pair_count,
                max_subset_chains_paired: if paired_species_count > 0 {
                    total_chains
                } else {
                    0
                },
                total_chains,
            }
        });
        emit_multimer_pairing_and_compartment_outcome(chains, summary, ctx, diagnostics)
    }

    fn count_paired_and_operon_rows(
        self,
        paired_msa: Option<&SynthesizedPairedMsa>,
    ) -> (usize, usize) {
        let Some(p) = paired_msa else {
            return (0, 0);
        };
        let meta = self.reader().metadata();
        let operon_cnt = (0..p.slab.len())
            .filter(|&row_idx| {
                let ids = p.slab.row_member_seq_ids(row_idx);
                ids.len() >= 2
                    && ids.windows(2).all(|w| {
                        let acc_a = meta.get_accession(w[0]).ok();
                        let acc_b = meta.get_accession(w[1]).ok();
                        let ra = pvault_query::colabfold::resolve_operon_numeric_id(
                            meta.accession_rank(w[0]),
                            acc_a.as_deref().unwrap_or(""),
                        );
                        let rb = pvault_query::colabfold::resolve_operon_numeric_id(
                            meta.accession_rank(w[1]),
                            acc_b.as_deref().unwrap_or(""),
                        );
                        ra.zip(rb).is_some_and(|(a, b)| a.abs_diff(b) <= 10)
                    })
            })
            .count();
        (p.slab.len(), operon_cnt)
    }

    pub(crate) fn emit_classified_cofactor_diagnostics(
        all_annotations: &[CofactorAnnotationDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        let buckets = partition_cofactor_buckets(all_annotations);

        if !buckets.fes_labels.is_empty() {
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::FeSClusterO2LabileWarn,
                    format!(
                        "O2-labile iron-sulfur / Radical SAM prosthetic cofactor(s) detected: {}.",
                        buckets.fes_labels.join(", ")
                    ),
                )
                .with_chain_ids(buckets.fes_chain_ids.clone())
                .with_remediation(
                    "Supplement expression media with Fe2+/S2- (ferric ammonium citrate + L-cysteine), co-express isc/suf Fe-S assembly operons, and purify under reducing/anaerobic conditions (never use oxidizing SHuffle/Origami strains).",
                ),
            );
        }
        if !buckets.prosthetic.is_empty() {
            let message = buckets.prosthetic.format_message(
                "Structurally coordinated prosthetic metal / redox cofactor(s) verified",
                "Prosthetic metal / redox cofactor candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::CofactorSupplementationHint,
                    message,
                )
                .with_chain_ids(buckets.prosthetic.chain_ids.clone())
                .with_remediation(
                    "Supplement expression media and lysis/purification buffers with the required prosthetic metal ions or tight redox cofactors (omit EDTA for metalloproteins).",
                ),
            );
        }
        if !buckets.folding.is_empty() {
            let message = buckets.folding.format_message(
                "3D-verified folding-essential ligand(s) detected",
                "Folding-essential ligand candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::CofactorBufferStabilityHint,
                    message,
                )
                .with_chain_ids(buckets.folding.chain_ids.clone())
                .with_remediation(
                    "Include required fold-stabilizing divalent cations (e.g., 1-5 mM Mg2+/Mn2+/Ca2+, omitting EDTA) or tight nucleotide stabilizers (e.g., GDP/GTP) in lysis and purification buffers.",
                ),
            );
        }
        if !buckets.substrate.is_empty() {
            let message = buckets.substrate.format_message(
                "3D-observed reversible catalytic substrate / co-substrate(s)",
                "Reversible catalytic substrate / co-substrate motif(s) (unverified in 3D)",
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::CofactorSubstrateNote,
                    message,
                )
                .with_chain_ids(buckets.substrate.chain_ids.clone())
                .with_remediation(
                    "Assay and co-crystallization reference only; reversible catalytic substrates do NOT require expression-media supplementation.",
                ),
            );
        }
        if buckets.has_only_small_molecule_ligands() {
            emit_small_molecule_ligand_diagnostic(&buckets.small_molecule, diagnostics);
        }
    }

    pub(crate) fn collect_complex_cofactors(
        chains: &[ChainViabilityDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> Vec<CofactorAnnotationDto> {
        let mut all_annotations: Vec<CofactorAnnotationDto> = Vec::new();
        for c in chains {
            for ann in &c.cofactors {
                let mut attributed = ann.clone();
                // P1-5: Clear chain-local `binding_span` strictly BEFORE canonical upsert so
                // complex-level `report.cofactors` never leaks cross-chain coordinates or emits
                // duplicate rows when two chains bind the same cofactor at disjoint spans.
                attributed.binding_span = None;
                attributed.chain_ids = vec![c.chain_id];
                crate::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical(
                    &mut all_annotations,
                    attributed,
                );
            }
        }
        if all_annotations.is_empty() {
            diagnostics.push(ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::CofactorCheckSkipped,
                "No BioLiP2-filtered 3D holo ligand or sequence/UniProt metal/cofactor motif detected; cofactor supplementation check skipped (apo-compatible unless an unmodeled ligand is required).".to_owned(),
            ));
            return all_annotations;
        }
        Self::emit_classified_cofactor_diagnostics(&all_annotations, diagnostics);
        all_annotations
    }
}

#[derive(Default)]
struct CofactorClassBucket<'a> {
    verified_labels: Vec<&'a str>,
    candidate_labels: Vec<&'a str>,
    chain_ids: Vec<u32>,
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
    fn push(&mut self, label: &'a str, verified_3d: bool, chain_ids: &[u32]) {
        if verified_3d {
            self.verified_labels.push(label);
        } else {
            self.candidate_labels.push(label);
        }
        extend_unique_sorted_chain_ids(&mut self.chain_ids, chain_ids);
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.verified_labels.is_empty() && self.candidate_labels.is_empty()
    }

    fn format_message(&self, verified_prefix: &str, candidate_prefix: &str) -> String {
        match (
            self.verified_labels.is_empty(),
            self.candidate_labels.is_empty(),
        ) {
            (false, true) => format!("{verified_prefix}: {}.", self.verified_labels.join(", ")),
            (true, false) => format!("{candidate_prefix}: {}.", self.candidate_labels.join(", ")),
            (false, false) => format!(
                "{verified_prefix}: {}; additional unverified 1D candidate(s): {}.",
                self.verified_labels.join(", "),
                self.candidate_labels.join(", ")
            ),
            (true, true) => String::new(),
        }
    }
}

#[derive(Default)]
struct ClassifiedCofactorBuckets<'a> {
    fes_labels: Vec<&'a str>,
    fes_chain_ids: Vec<u32>,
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

fn emit_small_molecule_ligand_diagnostic(
    small_molecule: &CofactorClassBucket<'_>,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let message = if !small_molecule.verified_labels.is_empty()
        && small_molecule.candidate_labels.is_empty()
    {
        format!(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket: {}. Pocket residues are protected from surface mutagenesis.",
            small_molecule.verified_labels.join(", ")
        )
    } else if small_molecule.verified_labels.is_empty() {
        format!(
            "Sequence/annotation small-molecule ligand or enzyme hint(s) without 3D holo verification: {}.",
            small_molecule.candidate_labels.join(", ")
        )
    } else {
        format!(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket: {} (pocket residues protected from surface mutagenesis); additional unverified 1D annotation hint(s): {}.",
            small_molecule.verified_labels.join(", "),
            small_molecule.candidate_labels.join(", ")
        )
    };
    diagnostics.push(
        ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditDiagnosticCode::CofactorSmallMoleculeLigandNote,
            message,
        )
        .with_chain_ids(small_molecule.chain_ids.clone())
        .with_remediation(
            "Reference only; non-cofactor small-molecule ligands, synthetic inhibitors, or sequence enzyme annotations do NOT require expression-media supplementation.",
        ),
    );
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
                    b.fes_labels.push(&ann.label);
                    extend_unique_sorted_chain_ids(&mut b.fes_chain_ids, &ann.chain_ids);
                } else {
                    b.prosthetic
                        .push(&ann.label, ann.verified_3d, &ann.chain_ids);
                }
            }
            CofactorClass::FoldingEssentialLigand => {
                b.folding.push(&ann.label, ann.verified_3d, &ann.chain_ids);
            }
            CofactorClass::ReversibleCatalyticSubstrate => {
                b.substrate
                    .push(&ann.label, ann.verified_3d, &ann.chain_ids);
            }
            CofactorClass::SmallMoleculeLigandOrInhibitor => {
                b.small_molecule
                    .push(&ann.label, ann.verified_3d, &ann.chain_ids);
            }
        }
    }
    b
}

/// Returns `true` when a cofactor label denotes an O2-labile Fe-S cluster that triggers
/// `FE_S_CLUSTER_O2_LABILE_WARN` (`INV-SEAM-7` single source of truth).
#[inline]
#[must_use]
pub fn is_o2_labile_fes_hint(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("radical sam")
        || lower.contains("4fe-4s")
        || lower.contains("3fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("rieske")
        || matches!(raw.trim(), "SF4" | "F4S" | "FES" | "F3S")
}
