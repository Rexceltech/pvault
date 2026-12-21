//! Stage-5 PDB Novelty Evaluation, BIOMT Assembly Canonicalization, & Bipartite Subunit Matching.

use super::templates::{enumerate_stem_prefix_chains, select_top_homomer_expansion_stems};
use super::{
    MonomerAssemblyOutcome, ParalogCompetitionFinding, PdbNoveltyEvaluation,
    passes_monomer_pdb_novelty_floor,
};
use crate::chain_eval::frames::{
    EvaluatedChainKind, PreparedChainState, is_low_complexity_sequence,
    is_unmodeled_or_low_complexity_p3d_chain_packed,
};
use crate::dto::canonical_f32_bits;
use crate::dto::{ConstructNoveltyStatus, PdbSubunitMappingDto, SharedPdbAssemblyDto};
use crate::sibling_assembly::{
    EntityCandidateChains, MAX_UNMAPPED_HETEROMER_CONTACT_CHAINS, ResolvedAssemblyChain,
    SiblingMatchContext, State0CaCache, chains_belong_to_same_polymer_entity,
    select_physically_connected_assembly_chains_with_heteromer_veto,
};
use crate::solved_tier::{MonomerFullCoverageTier, SolvedTemplateTier, TemplateCoverageMetrics};
use pvault_core::types::{
    ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, ExperimentalResolution,
    MAX_ASSEMBLY1_OPS_PER_ENTRY, P3dChainId, RawAssemblyOp, RawChainAssemblyMeta, Residue,
    SeqHash64,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::service::colabfold::{
    hit_raw_accession_source, normalize_colabfold_template_id, split_colabfold_template_and_chain,
};
use pvault_query::service::structure3d::{
    MonomerAssemblyPreference, MonomerAuthorityTier, TemplateIdentityTier,
    TemplatePostIdentityTieKey, TemplateRankKey, TemplateRankingPolicy,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader};
use pvault_storage::taxonomy::TaxPvtaxView;
use std::collections::{BTreeMap, BTreeSet};

/// Minimum query coverage (`50%`) separating majority-coverage monomer novelty entries (which rank
/// in strict lockstep with accuracy-first [`TemplateRankKey`]) from partial-domain novelty entries
/// (`< 50%`), which rank by `(identity_tier, cov_query DESC, tm_score DESC)` ahead of resolution.
const MONOMER_NOVELTY_MAJORITY_COV_FLOOR_PCT: u8 = 50;

#[derive(Copy, Clone, Eq, PartialEq, PartialOrd, Ord)]
enum MonomerNoveltyTierKey {
    /// Full/majority-coverage hits (`cov_query >= 50%`): strict lockstep with `TemplateRankKey`
    /// and [`MonomerFullCoverageTier`] (`INV-W9-SOLVED-TIER-BIDIR-4`, `INV-W15A-EXACT-100-SOLVED-3`).
    MajorityCoverage {
        coverage_tier: MonomerFullCoverageTier,
        authority: MonomerAuthorityTier,
        tie: TemplatePostIdentityTieKey,
    },
    /// Partial-domain novelty hits (`cov_query < 50%`): rank by `(identity_tier, cov_query DESC,
    /// tm_score DESC)` ahead of resolution/accuracy tier so broader structural domain matches
    /// (e.g., NMR `6SNJ` 24% cov, TM 0.772) outrank smaller fragments (`7VQQ` 17% cov, TM 0.751).
    PartialDomain {
        identity_tier: TemplateIdentityTier,
        neg_cov_query: core::cmp::Reverse<u8>,
        neg_tm_milli: u16,
        neg_pct_id_1d: core::cmp::Reverse<u8>,
        authority: MonomerAuthorityTier,
        tie: TemplatePostIdentityTieKey,
    },
}

#[derive(Copy, Clone, Eq, PartialEq, PartialOrd, Ord)]
struct MonomerNoveltyRank {
    tier: MonomerNoveltyTierKey,
    orig_idx: usize,
}

#[inline]
fn hit_neg_tm_milli(tm_score: Option<f32>) -> u16 {
    let Some(tm) = tm_score.filter(|v| v.is_finite()) else {
        return u16::MAX;
    };
    let milli = u16::try_from(tm_milli_i32(tm).clamp(0, 1000)).unwrap_or(1000);
    1000u16.saturating_sub(milli)
}

/// Ranks eligible experimental monomer hits in strict lockstep with Phase-A [`TemplateRankKey`]
/// and Phase-B `MonomerNoveltyHitRankKey` for majority-coverage hits (`cov_query >= 50%`), while
/// ordering partial-domain novelty entries (`cov_query < 50%`) by `(identity_tier, cov_query DESC,
/// tm_score DESC)` ahead of sub-tier resolution (`INV-PR1-TEMPLATE-AUTHORITY-1`,
/// `INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
pub(crate) fn rank_monomer_pdb_novelty_hit_indices(
    hits: &[P3dStructuralSearchHitDto],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_opt: Option<&TaxPvtaxView>,
    monomer_pref: MonomerAssemblyPreference,
    query_low_complexity: bool,
) -> Vec<usize> {
    if query_low_complexity {
        return Vec::new();
    }
    let view_opt = p3d_opt.map(StructureVaultReader::index_view);
    let policy_opt = p3d_opt.map(|p3d_reader| TemplateRankingPolicy {
        p3d_reader,
        tax_reader: tax_opt,
        monomer_pref,
    });
    let mut ranked: Vec<MonomerNoveltyRank> = Vec::with_capacity(hits.len());
    for (orig_idx, hit) in hits.iter().enumerate() {
        if !passes_monomer_pdb_novelty_floor(hit) {
            continue;
        }
        let cid_opt = P3dChainId::new(hit.chain_id);
        if let Some(p3d) = p3d_opt
            && let Some(cid) = cid_opt
            && is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid)
        {
            continue;
        }
        let rk = TemplateRankKey::from_novelty_structural_hit(hit, view_opt.as_ref(), policy_opt);
        let tier = if hit.cov_query >= MONOMER_NOVELTY_MAJORITY_COV_FLOOR_PCT {
            MonomerNoveltyTierKey::MajorityCoverage {
                coverage_tier: MonomerFullCoverageTier::classify_experimental(
                    TemplateCoverageMetrics::from_p3d_hit(hit),
                ),
                authority: rk.monomer_authority_tier(),
                tie: rk.post_identity_tie_key(),
            }
        } else {
            MonomerNoveltyTierKey::PartialDomain {
                identity_tier: rk.authority.pre_species.identity_tier,
                neg_cov_query: core::cmp::Reverse(hit.cov_query),
                neg_tm_milli: hit_neg_tm_milli(hit.tm_score),
                neg_pct_id_1d: core::cmp::Reverse(TemplateCoverageMetrics::exact_hit_pct_id_1d(
                    hit,
                )),
                authority: rk.monomer_authority_tier(),
                tie: rk.post_identity_tie_key(),
            }
        };
        ranked.push(MonomerNoveltyRank { tier, orig_idx });
    }
    ranked.sort_unstable();
    ranked.into_iter().map(|r| r.orig_idx).collect()
}

/// Formats a structured homologous multi-chain PDB complex novelty note with exact `min..max%`
/// coverage range whenever subunit coverages differ (`INV-TRUST-PDB-COV-PARITY-1`), retiring
/// post-hoc `replacen` string surgery.
#[must_use]
pub(crate) fn format_homolog_complex_novelty_note(
    shared_count: usize,
    top: &SharedPdbAssemblyDto,
    denom_clause: &str,
) -> String {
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
    let cov_clause = if top.subunit_mappings.len() >= 2 && min_cov < max_cov {
        format!("{min_cov}..{max_cov}% query coverage")
    } else {
        format!("{}% query coverage", top.max_cov_query)
    };
    format!(
        "{shared_count} homologous multi-chain PDB complex(es) found (top: {} spanning {denom_clause} at {}% max identity, {cov_clause}).",
        top.pdb_id, top.max_pct_id_1d
    )
}

/// Minimum composite multi-domain experimental PDB coverage (`80%`) across `>= 2` high-identity
/// (`>= 85%`) domains required to replace the single-chain "unmodeled domains/regions remain
/// novel" monomer novelty note (`P1-5`, `INV-W6-NOVELTY-SSOT-3`).
const COMPOSITE_PDB_NOVELTY_COV_FLOOR_PCT: u8 = 80;

/// Single post-Stage-2 novelty reconciler SSOT (`INV-W6-NOVELTY-SSOT-3`), replacing split
/// `reconcile_homolog_complex_novelty_after_chains` and `downgrade_truncated_monomer_novelty`:
/// 1. Multimer `HomologComplexKnown`: refreshes exact `min..max%` subunit coverage note.
/// 2. Monomer with truncated globular domain: downgrades `AlreadySolved` / `NovelMonomer` to
///    `HomologTemplateKnown` (when an experimental PDB template exists) or `None` (AFDB-only),
///    clearing `monomer_assembly_outcome`.
/// 3. Monomer `NovelMonomer` with a severed Pfam `.pdom` domain (`< 50%` HMM profile length):
///    downgrades to `None` so truncated fragments never claim `"novel_monomer"`.
/// 4. Monomer `HomologTemplateKnown` with verified `>= 80%` composite PDB coverage across `>= 2`
///    high-identity experimental domains (`gfp_linker_ubq`): rewrites `novelty_note` to report
///    composite multi-domain PDB coverage without contradicting `MULTIDOMAIN_COMPOSITE_3D_PROJECTION`.
///
/// Phase 1 of [`reconcile_post_stage2_novelty`] (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`):
/// restores exact pre-rebase `cargo_chain`-frame `cov_query` across all `shared_pdb_assemblies`
/// for any valid chain whose pre-novelty optimistic SP strip was withheld by Stage 1 (e.g., `Lpp`
/// `Sec/SPII`, `mTP`/`cTP`, or `SPase I` cleavage block), snapping strictly the single mapping
/// matching an experimental `primary_template_accession` to `primary_exp_surface_cov_pct`,
/// deterministically recomputing `max_cov_query`, re-classifying `SolvedTemplateTier`, and
/// regenerating `novelty_note`.
fn restore_withheld_optimistic_sp_novelty_coverage(
    stoichiometry: crate::ComplexStoichiometryKind,
    valid_summaries: &[crate::ChainEvaluatedSummary],
    novelty_eval: &mut PdbNoveltyEvaluation,
) {
    if !valid_summaries
        .iter()
        .any(|s| s.novelty_reconcile.withheld_optimistic_sp.is_some())
        || novelty_eval.shared_pdb_assemblies.is_empty()
    {
        return;
    }
    let mut any_changed = false;
    for asm in &mut novelty_eval.shared_pdb_assemblies {
        let mut asm_changed = false;
        for mapping in &mut asm.subunit_mappings {
            let Some(summary) = valid_summaries
                .iter()
                .find(|s| s.chain_id == mapping.query_chain_id)
            else {
                continue;
            };
            let Some(withheld) = summary.novelty_reconcile.withheld_optimistic_sp else {
                continue;
            };
            let snapped_primary = withheld.primary_exp_surface_cov_pct.filter(|_| {
                summary
                    .primary_template_accession
                    .as_deref()
                    .is_some_and(|acc| mapping.template_accession.eq_ignore_ascii_case(acc))
            });
            let restored_cov = snapped_primary.or_else(|| {
                let resolved = novelty_eval
                    .resolved_assembly_chains
                    .get(&(asm.pdb_id.clone(), mapping.pdb_chain.clone()))?;
                novelty_eval
                    .unrebased_cargo_cov_query
                    .get(&(mapping.query_chain_id, resolved.source_cid))
                    .copied()
            });
            if let Some(cov) = restored_cov
                && cov != mapping.cov_query
            {
                mapping.cov_query = cov;
                asm_changed = true;
            }
        }
        if asm_changed {
            asm.max_cov_query = asm
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .max()
                .unwrap_or(0);
            any_changed = true;
        }
    }
    if !any_changed {
        return;
    }
    resort_restored_novelty_assemblies(
        stoichiometry,
        valid_summaries.len(),
        &mut novelty_eval.shared_pdb_assemblies,
    );
    reclassify_restored_novelty_top_assembly(stoichiometry, valid_summaries, novelty_eval);
}

/// Stably re-sorts `shared_pdb_assemblies` after restoring pre-rebase `cargo_chain` query coverage
/// so full-length precursor crystals at index `>= 1` promote ahead of higher-resolution mature-only
/// crystals whose restored coverage dropped below `AlreadySolved` or majority coverage, while
/// preserving Stage-5 `TemplateRankKey` / resolution tie-break order within equal tiers.
fn resort_restored_novelty_assemblies(
    stoichiometry: crate::ComplexStoichiometryKind,
    num_valid: usize,
    assemblies: &mut [SharedPdbAssemblyDto],
) {
    if assemblies.len() <= 1 {
        return;
    }
    if stoichiometry.is_multimer() {
        assemblies.sort_by_key(|a| {
            let min_pct_id_1d = a
                .subunit_mappings
                .iter()
                .map(|m| m.pct_id_1d)
                .min()
                .unwrap_or(0);
            let min_cov_query = a
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .min()
                .unwrap_or(0);
            let min_cov_target = a
                .subunit_mappings
                .iter()
                .map(|m| m.cov_target)
                .min()
                .unwrap_or(0);
            let cov_tier = if a.subunit_mappings.len() == num_valid {
                MonomerFullCoverageTier::classify_experimental(TemplateCoverageMetrics::new(
                    min_pct_id_1d,
                    min_cov_query,
                    min_cov_target,
                ))
            } else {
                MonomerFullCoverageTier::OtherHomolog
            };
            (
                cov_tier,
                core::cmp::Reverse(a.subunit_mappings.len()),
                core::cmp::Reverse(min_cov_query),
            )
        });
    } else {
        assemblies.sort_by_key(|a| {
            let cov_target = a.subunit_mappings.first().map_or(0, |m| m.cov_target);
            let tier = MonomerFullCoverageTier::classify_experimental(
                TemplateCoverageMetrics::new(a.max_pct_id_1d, a.max_cov_query, cov_target),
            );
            let is_majority = a.max_cov_query >= MONOMER_NOVELTY_MAJORITY_COV_FLOOR_PCT;
            let partial_cov_tie = if is_majority { 0 } else { a.max_cov_query };
            (
                core::cmp::Reverse(is_majority),
                tier,
                core::cmp::Reverse(partial_cov_tie),
            )
        });
    }
}

fn reclassify_restored_novelty_top_assembly(
    stoichiometry: crate::ComplexStoichiometryKind,
    valid_summaries: &[crate::ChainEvaluatedSummary],
    novelty_eval: &mut PdbNoveltyEvaluation,
) {
    use crate::solved_tier::{SolvedTemplateTier, TemplateCoverageMetrics};

    let Some(top) = novelty_eval.shared_pdb_assemblies.first() else {
        return;
    };
    if stoichiometry.is_multimer() {
        let num_valid = valid_summaries.len();
        let min_pct_id_1d = top
            .subunit_mappings
            .iter()
            .map(|m| m.pct_id_1d)
            .min()
            .unwrap_or(0);
        let min_cov_query = top
            .subunit_mappings
            .iter()
            .map(|m| m.cov_query)
            .min()
            .unwrap_or(0);
        let min_cov_target = top
            .subunit_mappings
            .iter()
            .map(|m| m.cov_target)
            .min()
            .unwrap_or(0);
        if top.subunit_mappings.len() == num_valid
            && SolvedTemplateTier::classify_experimental(TemplateCoverageMetrics::new(
                min_pct_id_1d,
                min_cov_query,
                min_cov_target,
            ))
            .is_already_solved()
        {
            let id_prefix = if min_pct_id_1d == 100 { "" } else { ">= " };
            let cov_prefix = if min_cov_query == 100 { "" } else { ">= " };
            novelty_eval.novelty_status = ConstructNoveltyStatus::AlreadySolved;
            novelty_eval.novelty_note = format!(
                "Experimental PDB co-complex {} already spans all {num_valid} chains at {id_prefix}{min_pct_id_1d}% sequence identity ({cov_prefix}{min_cov_query}% query coverage).",
                top.pdb_id
            );
        } else {
            let denom = novelty_eval
                .homolog_denom_clause
                .clone()
                .unwrap_or_else(|| format!("{}/{num_valid} chains", top.subunit_mappings.len()));
            novelty_eval.novelty_status = ConstructNoveltyStatus::HomologComplexKnown;
            novelty_eval.novelty_note = format_homolog_complex_novelty_note(
                novelty_eval.shared_pdb_assemblies.len(),
                top,
                &denom,
            );
            novelty_eval.homolog_denom_clause = Some(denom);
        }
    } else {
        let cov_target = top.subunit_mappings.first().map_or(0, |m| m.cov_target);
        if SolvedTemplateTier::classify_experimental(TemplateCoverageMetrics::new(
            top.max_pct_id_1d,
            top.max_cov_query,
            cov_target,
        ))
        .is_already_solved()
        {
            novelty_eval.novelty_status = ConstructNoveltyStatus::AlreadySolved;
            novelty_eval.novelty_note = format!(
                "Experimental PDB structure {} already covers monomer at {}% sequence identity ({}% query coverage).",
                top.pdb_id, top.max_pct_id_1d, top.max_cov_query
            );
        } else {
            novelty_eval.novelty_status = ConstructNoveltyStatus::HomologTemplateKnown;
            novelty_eval.novelty_note = if top.max_pct_id_1d >= 85 {
                format!(
                    "Experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                    top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                )
            } else {
                format!(
                    "Homologous experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                    top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                )
            };
        }
    }
}

/// Phase 2 of [`reconcile_post_stage2_novelty`] (`INV-W6-NOVELTY-SSOT-3`,
/// `INV-W14B-PARENT-3D-ANCHOR-SSOT-1`, `INV-W14B-HOST-LEADER-NO-CLEAVE-4`):
/// downgrades `AlreadySolved` uniformly across monomers and multimers in strict precedence order:
/// 1. Excised active site / disulfide partner,
/// 2. Mutated construct relative to explicit WT parent,
/// 3. Host-incompatible uncleaved canonical secretory leader.
fn try_downgrade_already_solved(
    stoichiometry: crate::ComplexStoichiometryKind,
    valid_summaries: &[crate::ChainEvaluatedSummary],
    novelty_eval: &mut PdbNoveltyEvaluation,
) -> bool {
    if novelty_eval.novelty_status != ConstructNoveltyStatus::AlreadySolved {
        return false;
    }
    let tpl_label = novelty_eval.shared_pdb_assemblies.first().map_or_else(
        || "experimental PDB template".to_owned(),
        |a| format!("PDB {}", a.pdb_id),
    );
    let note = if valid_summaries
        .iter()
        .any(|s| s.has_excised_active_site_or_disulfide)
    {
        format!(
            "Construct disrupts a conserved active-site/metal-coordinating residue or disulfide partner present in {tpl_label}; downgraded from AlreadySolved to homologous reference template."
        )
    } else if valid_summaries.iter().any(|s| {
        s.novelty_reconcile.downgrade_reason
            == Some(crate::AlreadySolvedDowngradeReason::MutatedExplicitParent)
    }) {
        format!(
            "Construct differs from its explicit WT parent reference and is anchored onto the WT structural template ({tpl_label}); downgraded from AlreadySolved to homologous reference template."
        )
    } else if valid_summaries.iter().any(|s| {
        s.novelty_reconcile.downgrade_reason
            == Some(crate::AlreadySolvedDowngradeReason::HostIncompatibleLeader)
    }) {
        format!(
            "Construct retains an uncleaved host-incompatible canonical secretory leader; mature crystal {tpl_label} does not represent the expressed uncleaved preprotein, so novelty was downgraded from AlreadySolved to homologous reference template."
        )
    } else if valid_summaries.iter().any(|s| {
        s.novelty_reconcile.downgrade_reason
            == Some(crate::AlreadySolvedDowngradeReason::AmbiguousResidues)
    }) {
        format!(
            "Construct contains ambiguous IUPAC residue(s) (B/Z/J/X); cannot certify exact 100% identity to {tpl_label}, so novelty was downgraded from AlreadySolved to homologous reference template."
        )
    } else {
        return false;
    };
    novelty_eval.novelty_status = if stoichiometry.is_multimer() {
        ConstructNoveltyStatus::HomologComplexKnown
    } else {
        ConstructNoveltyStatus::HomologTemplateKnown
    };
    novelty_eval.novelty_note = note;
    true
}

fn reconcile_truncated_monomer_novelty(
    trunc_summary: &crate::ChainEvaluatedSummary,
    valid_summaries: &[crate::ChainEvaluatedSummary],
    novelty_eval: &mut PdbNoveltyEvaluation,
) {
    let has_exp_pdb = !novelty_eval.shared_pdb_assemblies.is_empty()
        || valid_summaries.first().is_some_and(|s| {
            s.primary_template_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        });
    let top_asm = novelty_eval.shared_pdb_assemblies.first();
    let tpl_label = top_asm
        .map(|a| format!("PDB {}", a.pdb_id))
        .or_else(|| {
            valid_summaries.first().and_then(|s| {
                let acc = s.primary_template_accession.as_deref()?;
                let src_tag = s
                    .primary_template_source
                    .map_or("template", pvault_core::types::StructureSource::as_str);
                Some(format!("{src_tag} {acc}"))
            })
        })
        .unwrap_or_else(|| "experimental PDB template".to_owned());
    // INV-W11-CLEAVED-PDB-GUARD-4: bind cleaved/split-PDB prose strictly to length-shortened
    // truncations and the exact template named by `tpl_label`, never mislabeling intact
    // crystals on `InteriorSseDeletion` constructs.
    let named_tpl_is_cleaved = match trunc_summary.severe_globular_truncation {
        crate::SevereGlobularTruncationSummary::None
        | crate::SevereGlobularTruncationSummary::InteriorSseDeletion => false,
        crate::SevereGlobularTruncationSummary::LengthShortenedFullLengthTemplate => top_asm
            .is_some_and(|top| {
                top.subunit_mappings
                    .first()
                    .is_some_and(|m| m.cov_target >= 85)
            }),
        crate::SevereGlobularTruncationSummary::LengthShortenedCleavedTemplate => {
            if let Some(top) = top_asm {
                let top_high_cov = top
                    .subunit_mappings
                    .first()
                    .is_some_and(|m| m.cov_target >= 85);
                let primary_matches_top = trunc_summary
                    .primary_template_accession
                    .as_deref()
                    .is_some_and(|acc| {
                        top.subunit_mappings
                            .iter()
                            .any(|m| m.template_accession.eq_ignore_ascii_case(acc))
                            || acc
                                .get(..4)
                                .is_some_and(|p| p.eq_ignore_ascii_case(&top.pdb_id))
                    });
                top_high_cov || primary_matches_top
            } else {
                true
            }
        }
    };
    novelty_eval.monomer_assembly_outcome = MonomerAssemblyOutcome::None;
    if has_exp_pdb {
        novelty_eval.novelty_status = ConstructNoveltyStatus::HomologTemplateKnown;
        novelty_eval.novelty_note = if named_tpl_is_cleaved {
            format!(
                "Truncated globular construct aligns to cleaved/split fragment {tpl_label}, which does not represent the intact full-length reference fold."
            )
        } else {
            format!(
                "Truncated globular construct aligns to full-length {tpl_label}, which covers the intact reference fold rather than this severed fragment."
            )
        };
    } else {
        novelty_eval.novelty_status = ConstructNoveltyStatus::None;
        novelty_eval.novelty_note = if named_tpl_is_cleaved {
            format!(
                "Truncated globular construct aligns to cleaved/split fragment {tpl_label}; severed fragment is not classified as a novel monomer."
            )
        } else {
            format!(
                "Truncated globular construct aligns to full-length {tpl_label}; severed fragment is not classified as a novel monomer."
            )
        };
    }
}

pub(crate) fn reconcile_post_stage2_novelty(
    stoichiometry: crate::ComplexStoichiometryKind,
    valid_summaries: &[crate::ChainEvaluatedSummary],
    novelty_eval: &mut PdbNoveltyEvaluation,
) {
    // Phase 1: Restore true pre-rebase `cargo_chain` coverage strictly before any early returns.
    restore_withheld_optimistic_sp_novelty_coverage(stoichiometry, valid_summaries, novelty_eval);

    // Phase 2: Uniform `AlreadySolved` downgrades across monomers and multimers.
    if try_downgrade_already_solved(stoichiometry, valid_summaries, novelty_eval) {
        return;
    }

    // Phase 3: Remaining multimer/monomer reconcilers.

    if stoichiometry.is_multimer() {
        if novelty_eval.novelty_status == ConstructNoveltyStatus::HomologComplexKnown
            && let Some(denom_clause) = novelty_eval.homolog_denom_clause.as_deref()
            && let Some(top_asm) = novelty_eval.shared_pdb_assemblies.first()
        {
            novelty_eval.novelty_note = format_homolog_complex_novelty_note(
                novelty_eval.shared_pdb_assemblies.len(),
                top_asm,
                denom_clause,
            );
        }
        return;
    }

    if let Some(trunc_summary) = valid_summaries
        .iter()
        .find(|s| s.severe_globular_truncation.is_severe())
        && matches!(
            novelty_eval.novelty_status,
            ConstructNoveltyStatus::AlreadySolved | ConstructNoveltyStatus::NovelMonomer
        )
    {
        reconcile_truncated_monomer_novelty(trunc_summary, valid_summaries, novelty_eval);
        return;
    }

    if novelty_eval.novelty_status == ConstructNoveltyStatus::NovelMonomer
        && let Some(summary) = valid_summaries.first()
        && summary.seq_len < 30
    {
        novelty_eval.novelty_status = ConstructNoveltyStatus::None;
        novelty_eval.monomer_assembly_outcome = MonomerAssemblyOutcome::None;
        novelty_eval.novelty_note = if summary.has_homologous_cluster {
            format!(
                "Short peptide ({} aa, < 30 aa 3D template eligibility threshold) matched a vault sequence cluster without a 3D template and is not classified as a novel monomer.",
                summary.seq_len,
            )
        } else {
            format!(
                "Short peptide ({} aa, < 30 aa 3D template eligibility threshold) is not classified as a novel monomer.",
                summary.seq_len,
            )
        };
        return;
    }

    if novelty_eval.novelty_status == ConstructNoveltyStatus::NovelMonomer
        && let Some(pfam_label) = valid_summaries.iter().find_map(|s| {
            s.truncated_pfam_label
                .as_ref()
                .and_then(crate::TruncatedPfamLabel::below_half_label)
        })
    {
        novelty_eval.novelty_status = ConstructNoveltyStatus::None;
        novelty_eval.monomer_assembly_outcome = MonomerAssemblyOutcome::None;
        novelty_eval.novelty_note = format!(
            "Construct covers < 50% of canonical Pfam domain {pfam_label}; severed domain fragment is not classified as a novel monomer."
        );
        return;
    }

    if novelty_eval.novelty_status == ConstructNoveltyStatus::HomologTemplateKnown
        && let Some(summary) = valid_summaries.first()
        && summary.composite_pdb_domain_count >= 2
        && summary.composite_pdb_coverage_pct >= COMPOSITE_PDB_NOVELTY_COV_FLOOR_PCT
        && let Some(top) = novelty_eval.shared_pdb_assemblies.first()
    {
        novelty_eval.novelty_note = format!(
            "No single experimental PDB chain spans the full fusion (top single-chain PDB template {} covers {}% at {}% sequence identity), but {} independent high-identity experimental PDB domains collectively cover {}% of the construct; only the inter-domain linker/orientation remains unmodeled.",
            top.pdb_id,
            top.max_cov_query,
            top.max_pct_id_1d,
            summary.composite_pdb_domain_count,
            summary.composite_pdb_coverage_pct,
        );
    }
}

/// SSOT verified co-complex minimum 1D identity (`80%`, `INV-AUDIT-ADT-TRUST-7`, `INV-W10-8`)
/// shared across compartment rescue, membrane co-complex bridging, and interface burial.
use super::VERIFIED_COCOMPLEX_MIN_PCT_ID as VERIFIED_MEMBRANE_COCOMPLEX_MIN_PCT_ID;

/// Returns canonical 1-based chain IDs of unique 0-TM soluble chains in a `Membrane`-intent
/// multimer that are NOT bridged to a TM-positive partner by a verified PDB co-complex
/// (`pct_id_1d >= 80%` on both subunits; `INV-AUDIT-ADT-TRUST-7`).
#[must_use]
pub(crate) fn find_unbridged_membrane_soluble_chains(
    summaries: &[crate::ChainEvaluatedSummary],
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
) -> Vec<u32> {
    let is_tm_positive = |cid: u32| -> bool {
        summaries
            .iter()
            .find(|s| s.chain_id == cid)
            .is_some_and(|s| s.biology.topology != crate::chain_eval::ChainTopologyClass::Globular)
    };
    let mut unbridged = Vec::new();
    for raw_summary in summaries {
        let crate::EvaluatedChainRef::Unique(summary) = raw_summary.as_evaluated_ref() else {
            continue;
        };
        if summary.biology.topology != crate::chain_eval::ChainTopologyClass::Globular {
            continue;
        }
        let bridged = shared_pdb_assemblies.iter().any(|asm| {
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
        if !bridged {
            unbridged.push(summary.chain_id);
        }
    }
    unbridged
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Evaluates Stage-5 PDB novelty strictly over the non-short-circuited valid protein chain
    /// subset while preserving each valid chain's original 1-based `chain_id` across
    /// `PdbSubunitMappingDto.query_chain_id`, `PARALOGOUS_SUBUNIT_COMPETITION`, and monomer
    /// assembly diagnostics (`INV-AUDIT-SHORT-CIRCUIT-5`).
    pub(crate) fn evaluate_stage5_pdb_novelty_for_valid_chains(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        tax_opt: Option<&TaxPvtaxView>,
        prepared: &[PreparedChainState],
    ) -> PdbNoveltyEvaluation {
        let valid_indices: Vec<usize> = (0..parsed_chains.len())
            .filter(|&idx| {
                prepared
                    .get(idx)
                    .is_none_or(PreparedChainState::is_valid_protein)
            })
            .collect();
        if valid_indices.is_empty() {
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::None,
                novelty_note: String::new(),
                homolog_denom_clause: None,
                shared_pdb_assemblies: Vec::new(),
                resolved_assembly_chains: BTreeMap::new(),
                unrebased_cargo_cov_query: BTreeMap::new(),
                paralog_competitions: Vec::new(),
                monomer_assembly_outcome: MonomerAssemblyOutcome::None,
            };
        }
        let all_short_peptide = valid_indices.iter().all(|&idx| {
            prepared
                .get(idx)
                .and_then(PreparedChainState::evaluated_kind)
                == Some(EvaluatedChainKind::ShortPeptide1d)
        });
        if all_short_peptide {
            let note = format!(
                "All {} protein chain(s) are shorter than the {}-aa syncmer seed threshold on a large unfiltered vault; experimental PDB structural novelty search skipped.",
                valid_indices.len(),
                pvault_core::search::SYNCMER_BYPASS_QUERY_LEN,
            );
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::None,
                novelty_note: note.clone(),
                homolog_denom_clause: None,
                shared_pdb_assemblies: Vec::new(),
                resolved_assembly_chains: BTreeMap::new(),
                unrebased_cargo_cov_query: BTreeMap::new(),
                paralog_competitions: Vec::new(),
                monomer_assembly_outcome: MonomerAssemblyOutcome::AllShortPeptideSkipped { note },
            };
        }
        if valid_indices.len() == parsed_chains.len() {
            let total_submitted_chains = parsed_chains.len().max(per_chain_hits.num_chains());
            return Self::evaluate_stage5_pdb_novelty_with_chain_ids(
                parsed_chains,
                per_chain_hits,
                p3d_opt,
                tax_opt,
                None,
                total_submitted_chains,
            );
        }
        let sub_chains: Vec<ParsedFastaChain> = valid_indices
            .iter()
            .map(|&idx| parsed_chains[idx].clone())
            .collect();
        let orig_chain_ids: Vec<u32> = valid_indices
            .iter()
            .map(|&orig_idx| u32::try_from(orig_idx.saturating_add(1)).unwrap_or(1))
            .collect();
        let mut sub_hits =
            pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(
                valid_indices.len(),
            );
        for &idx in &valid_indices {
            sub_hits.push_chain_hits(per_chain_hits.hits_for_chain(idx).to_vec());
        }
        Self::evaluate_stage5_pdb_novelty_with_chain_ids(
            &sub_chains,
            &sub_hits,
            p3d_opt,
            tax_opt,
            Some(&orig_chain_ids),
            parsed_chains.len(),
        )
    }

    pub(crate) fn evaluate_stage5_pdb_novelty_with_chain_ids(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        tax_opt: Option<&TaxPvtaxView>,
        orig_chain_ids: Option<&[u32]>,
        total_submitted_chains: usize,
    ) -> PdbNoveltyEvaluation {
        let num_chains = parsed_chains.len().max(per_chain_hits.num_chains());
        let submitted_total = total_submitted_chains.max(num_chains);
        if num_chains <= 1 {
            let monomer_chain_id = resolve_orig_chain_id(orig_chain_ids, 0);
            return Self::evaluate_monomer_pdb_novelty(
                parsed_chains,
                per_chain_hits.hits_for_chain(0),
                p3d_opt,
                tax_opt,
                monomer_chain_id,
                submitted_total,
            );
        }
        let outcome = collect_bipartite_shared_pdb_assemblies(
            parsed_chains,
            per_chain_hits,
            p3d_opt,
            orig_chain_ids,
        );
        Self::classify_multimer_pdb_novelty(outcome, num_chains, submitted_total)
    }

    fn classify_multimer_pdb_novelty(
        outcome: BipartiteAssembliesOutcome,
        num_chains: usize,
        submitted_total: usize,
    ) -> PdbNoveltyEvaluation {
        let BipartiteAssembliesOutcome {
            shared,
            resolved_assembly_chains,
            paralog_competitions,
        } = outcome;
        let Some(top) = shared.first() else {
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelComplex,
                novelty_note:
                    "No shared experimental PDB assembly spans multiple query chains (novel quaternary interface candidate)."
                        .to_owned(),
                homolog_denom_clause: None,
                shared_pdb_assemblies: shared,
                resolved_assembly_chains,
                unrebased_cargo_cov_query: BTreeMap::new(),
                paralog_competitions,
                monomer_assembly_outcome: MonomerAssemblyOutcome::None,
            };
        };
        let min_pct_id_1d = top
            .subunit_mappings
            .iter()
            .map(|m| m.pct_id_1d)
            .min()
            .unwrap_or(0);
        let min_cov_query = top
            .subunit_mappings
            .iter()
            .map(|m| m.cov_query)
            .min()
            .unwrap_or(0);
        let min_cov_target = top
            .subunit_mappings
            .iter()
            .map(|m| m.cov_target)
            .min()
            .unwrap_or(0);
        let is_already_solved = top.subunit_mappings.len() == num_chains
            && SolvedTemplateTier::classify_experimental(TemplateCoverageMetrics::new(
                min_pct_id_1d,
                min_cov_query,
                min_cov_target,
            ))
            .is_already_solved();
        if is_already_solved {
            let id_prefix = if min_pct_id_1d == 100 { "" } else { ">= " };
            let cov_prefix = if min_cov_query == 100 { "" } else { ">= " };
            let span_clause = if num_chains == submitted_total {
                format!("all {num_chains} chains")
            } else {
                format!(
                    "all {num_chains} valid protein chains ({num_chains}/{submitted_total} submitted chains)"
                )
            };
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::AlreadySolved,
                novelty_note: format!(
                    "Experimental PDB co-complex {} already spans {span_clause} at {id_prefix}{min_pct_id_1d}% sequence identity ({cov_prefix}{min_cov_query}% query coverage).",
                    top.pdb_id
                ),
                homolog_denom_clause: None,
                shared_pdb_assemblies: shared,
                resolved_assembly_chains,
                unrebased_cargo_cov_query: BTreeMap::new(),
                paralog_competitions,
                monomer_assembly_outcome: MonomerAssemblyOutcome::None,
            };
        }
        let denom_clause = if num_chains == submitted_total {
            format!("{}/{num_chains} chains", top.subunit_mappings.len())
        } else {
            format!(
                "{}/{num_chains} valid protein chains ({}/{submitted_total} submitted chains)",
                top.subunit_mappings.len(),
                top.subunit_mappings.len()
            )
        };
        let novelty_note = format_homolog_complex_novelty_note(shared.len(), top, &denom_clause);
        PdbNoveltyEvaluation {
            novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
            novelty_note,
            homolog_denom_clause: Some(denom_clause),
            shared_pdb_assemblies: shared,
            resolved_assembly_chains,
            unrebased_cargo_cov_query: BTreeMap::new(),
            paralog_competitions,
            monomer_assembly_outcome: MonomerAssemblyOutcome::None,
        }
    }

    fn classify_monomer_pdb_novelty(
        assemblies: Vec<SharedPdbAssemblyDto>,
        resolved_assembly_chains: BTreeMap<(String, String), ResolvedAssemblyChain>,
        total_submitted_chains: usize,
    ) -> PdbNoveltyEvaluation {
        let Some(top) = assemblies.first() else {
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelMonomer,
                novelty_note: "No close experimental PDB template found in .p3d structure vault."
                    .to_owned(),
                homolog_denom_clause: None,
                shared_pdb_assemblies: assemblies,
                resolved_assembly_chains,
                unrebased_cargo_cov_query: BTreeMap::new(),
                paralog_competitions: Vec::new(),
                monomer_assembly_outcome: MonomerAssemblyOutcome::None,
            };
        };
        let cov_target = top.subunit_mappings.first().map_or(0, |m| m.cov_target);
        if SolvedTemplateTier::classify_experimental(TemplateCoverageMetrics::new(
            top.max_pct_id_1d,
            top.max_cov_query,
            cov_target,
        ))
        .is_already_solved()
        {
            let novelty_note = if total_submitted_chains > 1 {
                format!(
                    "Experimental PDB structure {} already covers the 1 valid protein chain (1/{total_submitted_chains} submitted chains) at {}% sequence identity ({}% query coverage).",
                    top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                )
            } else {
                format!(
                    "Experimental PDB structure {} already covers monomer at {}% sequence identity ({}% query coverage).",
                    top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                )
            };
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::AlreadySolved,
                novelty_note,
                homolog_denom_clause: None,
                shared_pdb_assemblies: assemblies,
                resolved_assembly_chains,
                unrebased_cargo_cov_query: BTreeMap::new(),
                paralog_competitions: Vec::new(),
                monomer_assembly_outcome: MonomerAssemblyOutcome::None,
            };
        }
        let novelty_note = if top.max_pct_id_1d >= 85 {
            format!(
                "Experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                top.pdb_id, top.max_pct_id_1d, top.max_cov_query
            )
        } else {
            format!(
                "Homologous experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                top.pdb_id, top.max_pct_id_1d, top.max_cov_query
            )
        };
        PdbNoveltyEvaluation {
            novelty_status: ConstructNoveltyStatus::HomologTemplateKnown,
            novelty_note,
            homolog_denom_clause: None,
            shared_pdb_assemblies: assemblies,
            resolved_assembly_chains,
            unrebased_cargo_cov_query: BTreeMap::new(),
            paralog_competitions: Vec::new(),
            monomer_assembly_outcome: MonomerAssemblyOutcome::None,
        }
    }

    fn evaluate_monomer_pdb_novelty(
        parsed_chains: &[ParsedFastaChain],
        hits: &[P3dStructuralSearchHitDto],
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        tax_opt: Option<&TaxPvtaxView>,
        monomer_chain_id: u32,
        total_submitted_chains: usize,
    ) -> PdbNoveltyEvaluation {
        let query_low_complexity = parsed_chains
            .first()
            .is_some_and(|c| is_low_complexity_sequence(&c.residues));
        let mut assemblies = Vec::new();
        let mut resolved_assembly_chains: BTreeMap<(String, String), ResolvedAssemblyChain> =
            BTreeMap::new();
        for orig_idx in rank_monomer_pdb_novelty_hit_indices(
            hits,
            p3d_opt,
            tax_opt,
            MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
            query_low_complexity,
        ) {
            let hit = &hits[orig_idx];
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            let norm_stem =
                normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
            if norm_stem.len() != 4 || stem.len() != 4 {
                continue;
            }
            let pdb_id = norm_stem.to_ascii_uppercase();
            if assemblies
                .iter()
                .any(|a: &SharedPdbAssemblyDto| a.pdb_id == pdb_id)
            {
                continue;
            }
            let cid_opt = P3dChainId::new(hit.chain_id);
            if let Some(cid) = cid_opt {
                resolved_assembly_chains.insert(
                    (pdb_id.clone(), pdb_chain.clone()),
                    ResolvedAssemblyChain::stored(cid),
                );
            }
            let resolution_angstroms = cid_opt
                .and_then(|cid| {
                    p3d_opt.and_then(|p3d| {
                        let view = p3d.index_view();
                        let soa = view.soa_3d();
                        let idx = cid.get() as usize;
                        (idx < soa.num_chains())
                            .then(|| soa.resolution(idx))
                            .flatten()
                    })
                })
                .or_else(|| {
                    hit.resolution_angstroms
                        .and_then(ExperimentalResolution::from_angstroms)
                })
                .map(ExperimentalResolution::angstroms);
            let hit_tm = hit.tm_score.filter(|v| v.is_finite());
            let exact_pct_id_1d = TemplateCoverageMetrics::exact_hit_pct_id_1d(hit);
            assemblies.push(SharedPdbAssemblyDto {
                pdb_id,
                subunit_mappings: vec![PdbSubunitMappingDto {
                    query_chain_id: monomer_chain_id,
                    pdb_chain,
                    template_accession: hit.accession.clone(),
                    pct_id_1d: exact_pct_id_1d,
                    cov_query: hit.cov_query,
                    cov_target: hit.cov_target,
                    tm_score: hit_tm,
                }],
                max_pct_id_1d: exact_pct_id_1d,
                max_cov_query: hit.cov_query,
                max_tm_score: hit_tm,
                resolution_angstroms,
            });
            if assemblies.len() >= 3 {
                break;
            }
        }
        Self::classify_monomer_pdb_novelty(
            assemblies,
            resolved_assembly_chains,
            total_submitted_chains,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PolymerEntityKey {
    SeqHash { seq_hash64: u64, span_len: u16 },
    PdbChain(String),
}

pub(super) struct QueryEquivalenceClass {
    canonical_key: (u64, Vec<Residue>),
    pub(super) chain_indices: Vec<usize>,
}

#[derive(Clone)]
pub(super) struct HitAlignmentSummary {
    pdb_chain: String,
    pub(super) pct_id_1d: u8,
    pub(super) cov_query: u8,
    pub(super) cov_target: u8,
    pub(super) tm_score: Option<f32>,
    pub(super) resolution_x100: u16,
    pub(super) target_span: pvault_core::types::ModelAtomSpan1,
}

impl HitAlignmentSummary {
    fn rank_key(&self) -> (u8, u8, u8, i32) {
        (
            self.pct_id_1d,
            self.cov_query,
            self.cov_target,
            self.tm_score.map_or(-1, tm_milli_i32),
        )
    }

    /// Returns `true` iff this alignment covers a genuine subunit-scale portion of the query
    /// (`cov_query >= 50%`) with either high structural similarity (`tm_score >= 0.60`) or
    /// paralogous sequence identity (`pct_id_1d >= 35%`). Requiring `cov_query >= 50%` on both
    /// branches prevents target-length-normalized isolated-domain crystals (e.g. SMAD MH2 domains
    /// with `TM_target >= 0.85` but `cov_query ~ 34–46%`) from triggering false paralog competition.
    fn is_strong_paralog_match(&self) -> bool {
        self.cov_query >= 50 && (self.tm_score.is_some_and(|tm| tm >= 0.60) || self.pct_id_1d >= 35)
    }

    /// Returns `true` iff two query chains map to overlapping residue intervals (`>= 30%` of the
    /// shorter mapped alignment interval) on the same PDB polymer chain (`P0-6`), preventing
    /// disjoint crystallization-fusion partners (e.g., `ADRB2` + `T4L` on `4WTV_A`/`2RH1_A`) from
    /// firing false `PARALOGOUS_SUBUNIT_COMPETITION`.
    fn has_paralog_template_interval_overlap(&self, other: &Self) -> bool {
        let s_a = usize::from(self.target_span.start_1based());
        let e_a = usize::from(self.target_span.end_1based());
        let s_b = usize::from(other.target_span.start_1based());
        let e_b = usize::from(other.target_span.end_1based());
        let shorter = self.target_span.len().min(other.target_span.len());
        let ov_s = s_a.max(s_b);
        let ov_e = e_a.min(e_b);
        let ov_len = if ov_e >= ov_s { ov_e - ov_s + 1 } else { 0 };
        ov_len.saturating_mul(10) >= shorter.saturating_mul(3)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped tm_score in 0.0..=1.0 scaled by 1000.0 fits in 0..=1000 (i32)"
)]
#[inline]
pub(super) fn tm_milli_i32(tm_score: f32) -> i32 {
    if tm_score.is_finite() {
        (tm_score.clamp(0.0, 1.0) * 1000.0).round() as i32
    } else {
        0
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "finite clamped tm_score in 0.0..=1.0 scaled by 1_000_000.0 is non-negative and <= 1_000_000 (fits u32)"
)]
#[inline]
fn tm_micro_u32(tm_score: f32) -> u32 {
    if tm_score.is_finite() {
        (tm_score.clamp(0.0, 1.0) * 1_000_000.0).round() as u32
    } else {
        0
    }
}

/// Maps missing/NMR resolution (`0`) to `u16::MAX` so valid crystallographic resolutions
/// (`1..=u16::MAX - 1`) always sort ahead of unannotated/NMR entries in ascending order
/// (`INV-W3C-SHARED-PDB-RANK-2`).
#[inline]
pub(super) const fn effective_resolution_x100(raw_res_x100: u16) -> u16 {
    if raw_res_x100 == 0 {
        u16::MAX
    } else {
        raw_res_x100
    }
}

#[inline]
fn resolve_orig_chain_id(orig_chain_ids: Option<&[u32]>, sub_idx: usize) -> u32 {
    orig_chain_ids
        .and_then(|ids| ids.get(sub_idx).copied())
        .unwrap_or_else(|| u32::try_from(sub_idx.saturating_add(1)).unwrap_or(1))
}

#[derive(Clone, Debug)]
struct StemChainRecord {
    resolved: Option<ResolvedAssemblyChain>,
    accession: String,
    proximity_rank: u16,
}

pub(super) struct StemPolymerEntity {
    pdb_chains: BTreeMap<String, StemChainRecord>,
    pub(super) class_best: BTreeMap<usize, HitAlignmentSummary>,
    chain_best: BTreeMap<usize, HitAlignmentSummary>,
}

impl StemPolymerEntity {
    fn new() -> Self {
        Self {
            pdb_chains: BTreeMap::new(),
            class_best: BTreeMap::new(),
            chain_best: BTreeMap::new(),
        }
    }

    fn canonical_seed(&self) -> (String, Option<P3dChainId>) {
        self.pdb_chains
            .iter()
            .find_map(|(ch, rec)| {
                rec.resolved
                    .filter(|rc| rc.se3_op.is_none())
                    .map(|rc| (ch.clone(), Some(rc.source_cid)))
            })
            .or_else(|| {
                self.pdb_chains
                    .iter()
                    .find_map(|(ch, rec)| rec.resolved.map(|rc| (ch.clone(), Some(rc.source_cid))))
            })
            .or_else(|| self.pdb_chains.keys().next().map(|ch| (ch.clone(), None)))
            .unwrap_or_default()
    }

    fn merge_from(&mut self, other: Self) {
        for (pdb_chain, rec) in other.pdb_chains {
            self.pdb_chains
                .entry(pdb_chain)
                .and_modify(|cur| {
                    if cur.resolved.is_none()
                        || (cur.resolved.is_some_and(|rc| rc.se3_op.is_some())
                            && rec.resolved.is_some_and(|rc| rc.se3_op.is_none()))
                    {
                        cur.resolved = rec.resolved;
                        cur.proximity_rank = rec.proximity_rank;
                    }
                })
                .or_insert(rec);
        }
        for (u, summary) in other.class_best {
            upsert_best_hit_entry(&mut self.class_best, u, summary);
        }
        for (c_idx, summary) in other.chain_best {
            upsert_best_hit_entry(&mut self.chain_best, c_idx, summary);
        }
    }
}

struct ParalogWitness {
    is_multichain_assembly: bool,
    min_pct_id: u8,
    min_cov: u8,
    min_tm_milli: i32,
    pdb_id: String,
    pdb_chain: String,
    copy_count: usize,
}

impl ParalogWitness {
    fn is_better_than(&self, other: &Self) -> bool {
        let lhs = (
            self.is_multichain_assembly,
            self.min_pct_id,
            self.min_cov,
            self.min_tm_milli,
        );
        let rhs = (
            other.is_multichain_assembly,
            other.min_pct_id,
            other.min_cov,
            other.min_tm_milli,
        );
        lhs > rhs || (lhs == rhs && self.pdb_id < other.pdb_id)
    }
}

pub(super) fn build_query_equivalence_classes_for_indices(
    parsed_chains: &[ParsedFastaChain],
    indices: impl IntoIterator<Item = usize>,
) -> Vec<QueryEquivalenceClass> {
    let mut classes: Vec<QueryEquivalenceClass> = Vec::new();
    for idx in indices {
        if let Some(pc) = parsed_chains.get(idx) {
            let canon = crate::sibling_assembly::canonical_cargo_core_key(&pc.residues);
            if let Some(existing) = classes
                .iter_mut()
                .find(|c| c.canonical_key.1.as_slice() == canon)
            {
                existing.chain_indices.push(idx);
            } else {
                let hash = SeqHash64::compute(canon).get();
                classes.push(QueryEquivalenceClass {
                    canonical_key: (hash, canon.to_vec()),
                    chain_indices: vec![idx],
                });
            }
        } else {
            let synthetic_key = u64::try_from(idx + 1).unwrap_or(1);
            classes.push(QueryEquivalenceClass {
                canonical_key: (synthetic_key, Vec::new()),
                chain_indices: vec![idx],
            });
        }
    }
    classes.sort_by(|a, b| a.canonical_key.cmp(&b.canonical_key));
    classes
}

fn build_query_equivalence_classes(
    parsed_chains: &[ParsedFastaChain],
    num_chains: usize,
) -> (Vec<QueryEquivalenceClass>, Vec<usize>) {
    let classes = build_query_equivalence_classes_for_indices(parsed_chains, 0..num_chains);
    let mut chain_to_class = vec![0usize; num_chains];
    for (u, cls) in classes.iter().enumerate() {
        for &c_idx in &cls.chain_indices {
            if let Some(slot) = chain_to_class.get_mut(c_idx) {
                *slot = u;
            }
        }
    }
    (classes, chain_to_class)
}

fn resolve_hit_entity_key(
    hit: &P3dStructuralSearchHitDto,
    pdb_chain: &str,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    stem_entities: &mut BTreeMap<PolymerEntityKey, StemPolymerEntity>,
) -> PolymerEntityKey {
    let cid_opt = P3dChainId::new(hit.chain_id);
    let key = if let Some(p3d) = p3d_opt
        && let Some(cid) = cid_opt
        && let Some(entry) = p3d.index_view().chain_entry(cid)
        && entry.span_len > 0
        && SeqHash64::from_raw(entry.seq_hash64).is_some()
    {
        PolymerEntityKey::SeqHash {
            seq_hash64: entry.seq_hash64,
            span_len: entry.span_len,
        }
    } else {
        PolymerEntityKey::PdbChain(pdb_chain.to_owned())
    };
    let ent = stem_entities
        .entry(key.clone())
        .or_insert_with(StemPolymerEntity::new);
    let resolved_opt = cid_opt.map(ResolvedAssemblyChain::stored);
    ent.pdb_chains
        .entry(pdb_chain.to_owned())
        .and_modify(|cur| {
            if cur.resolved.is_none() {
                cur.resolved = resolved_opt;
            }
        })
        .or_insert_with(|| StemChainRecord {
            resolved: resolved_opt,
            accession: hit.accession.clone(),
            proximity_rank: 0,
        });
    key
}

#[derive(Copy, Clone)]
struct AdmittedAssemblyOp {
    op_idx: usize,
    source_cid: P3dChainId,
    op: RawAssemblyOp,
}

fn allocate_unique_mate_label(
    base_chain: &str,
    raw_label: &str,
    existing: &BTreeMap<String, StemChainRecord>,
    next_suffix: &mut u32,
) -> String {
    if !raw_label.is_empty() && !existing.contains_key(raw_label) {
        return raw_label.to_owned();
    }
    loop {
        let cand = format!("{base_chain}#{}", *next_suffix);
        *next_suffix = next_suffix.saturating_add(1);
        if !existing.contains_key(&cand) {
            return cand;
        }
    }
}

fn insert_admitted_op_into_rebuilt(
    pdb_id: &str,
    fallback_base_chain: &str,
    admitted: AdmittedAssemblyOp,
    rebuilt: &mut BTreeMap<String, StemChainRecord>,
    next_suffix: &mut u32,
) {
    let mate_label = allocate_unique_mate_label(
        fallback_base_chain,
        admitted.op.mate_chain_label_str(),
        rebuilt,
        next_suffix,
    );
    let proximity_rank = u16::try_from(admitted.op_idx).unwrap_or(u16::MAX);
    let resolved = if admitted.op.is_exact_identity() {
        ResolvedAssemblyChain::stored(admitted.source_cid)
    } else {
        ResolvedAssemblyChain::virtual_mate(admitted.source_cid, admitted.op)
    };
    rebuilt.insert(
        mate_label.clone(),
        StemChainRecord {
            resolved: Some(resolved),
            accession: format!("{pdb_id}_{mate_label}"),
            proximity_rank,
        },
    );
}

fn collect_entity_stored_seeds(
    ent: &StemPolymerEntity,
) -> Vec<(String, P3dChainId, StemChainRecord)> {
    ent.pdb_chains
        .iter()
        .filter_map(|(ch, rec)| {
            rec.resolved
                .filter(|rc| rc.se3_op.is_none())
                .map(|rc| (ch.clone(), rc.source_cid, rec.clone()))
        })
        .collect()
}

/// Bitwise $SE(3)$ operator identity key (`-0.0` canonicalized to `+0.0`, `NaN` canonicalized)
/// preventing both 4-byte `mate_chain_label` truncation collisions (`AAA#2`/`AAA#3`) and
/// duplicate-op ghost chains prior to materialization (`INV-W2B-BIOMT-STOICH-RANK-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalSe3OpKey {
    source_chain_id: u32,
    rot_bits: [u32; 9],
    trans_bits: [u32; 3],
}

impl CanonicalSe3OpKey {
    #[inline]
    const fn from_op(op: &RawAssemblyOp) -> Self {
        Self {
            source_chain_id: op.source_chain_id,
            rot_bits: [
                canonical_f32_bits(op.rot_3x3[0]),
                canonical_f32_bits(op.rot_3x3[1]),
                canonical_f32_bits(op.rot_3x3[2]),
                canonical_f32_bits(op.rot_3x3[3]),
                canonical_f32_bits(op.rot_3x3[4]),
                canonical_f32_bits(op.rot_3x3[5]),
                canonical_f32_bits(op.rot_3x3[6]),
                canonical_f32_bits(op.rot_3x3[7]),
                canonical_f32_bits(op.rot_3x3[8]),
            ],
            trans_bits: [
                canonical_f32_bits(op.trans[0]),
                canonical_f32_bits(op.trans[1]),
                canonical_f32_bits(op.trans[2]),
            ],
        }
    }
}

#[inline]
fn is_valid_biomt_assembly1_op(op: &RawAssemblyOp) -> bool {
    (op.flags & ASM_OP_BIOMT_ASSEMBLY1) != 0 && op.is_valid_proper_se3()
}

fn bucket_entry_assembly1_ops_by_entity(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    entry_id: u32,
    all_seeds: &[Vec<(String, P3dChainId, StemChainRecord)>],
    entity_cids: &[BTreeSet<P3dChainId>],
    match_ctx: &mut SiblingMatchContext,
) -> Vec<Vec<AdmittedAssemblyOp>> {
    let ops = p3d.assembly_ops_for_entry(entry_id);
    let capped_len = ops.len().min(MAX_ASSEMBLY1_OPS_PER_ENTRY);
    let mut buckets: Vec<Vec<AdmittedAssemblyOp>> = vec![Vec::new(); all_seeds.len()];
    let mut seen_keys: Vec<(usize, CanonicalSe3OpKey)> = Vec::with_capacity(capped_len);
    for (op_idx, op) in ops.iter().take(MAX_ASSEMBLY1_OPS_PER_ENTRY).enumerate() {
        if !is_valid_biomt_assembly1_op(op) {
            continue;
        }
        let Some(op_src_cid) = P3dChainId::new(op.source_chain_id) else {
            continue;
        };
        let matched_ent = entity_cids
            .iter()
            .position(|cids| cids.contains(&op_src_cid))
            .or_else(|| {
                all_seeds.iter().position(|seeds| {
                    seeds.first().is_some_and(|&(_, seed_cid, _)| {
                        chains_belong_to_same_polymer_entity(p3d, seed_cid, op_src_cid, match_ctx)
                    })
                })
            });
        if let Some(target_ent) = matched_ent {
            let dedup_key = (target_ent, CanonicalSe3OpKey::from_op(op));
            if seen_keys.contains(&dedup_key) {
                continue;
            }
            seen_keys.push(dedup_key);
            buckets[target_ent].push(AdmittedAssemblyOp {
                op_idx,
                source_cid: op_src_cid,
                op: *op,
            });
        }
    }
    buckets
}

fn rebuild_stem_entities_in_single_assembly1_frame(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    merged: &mut [StemPolymerEntity],
    match_ctx: &mut SiblingMatchContext,
) -> bool {
    let all_seeds: Vec<Vec<(String, P3dChainId, StemChainRecord)>> =
        merged.iter().map(collect_entity_stored_seeds).collect();
    let entity_cids: Vec<BTreeSet<P3dChainId>> = all_seeds
        .iter()
        .map(|seeds| seeds.iter().map(|&(_, cid, _)| cid).collect())
        .collect();

    // Resolve the single shared `PV3DASM2` entry carrying valid `ASM_OP_BIOMT_ASSEMBLY1` ops so
    // all matched polymer entities share one canonical Assembly 1 world frame (`INV-ASM-ENTRY-4`).
    let shared_entry_id = all_seeds.iter().find_map(|seeds| {
        seeds.iter().find_map(|(_, cid, _)| {
            let eid = p3d.assembly_entry_id(*cid)?;
            p3d.assembly_ops_for_entry(eid)
                .iter()
                .take(MAX_ASSEMBLY1_OPS_PER_ENTRY)
                .any(is_valid_biomt_assembly1_op)
                .then_some(eid)
        })
    });

    let Some(entry_id) = shared_entry_id else {
        return false;
    };

    let buckets =
        bucket_entry_assembly1_ops_by_entity(p3d, entry_id, &all_seeds, &entity_cids, match_ctx);

    for (ent_idx, (ent, seeds)) in merged.iter_mut().zip(&all_seeds).enumerate() {
        if seeds.is_empty() || buckets[ent_idx].is_empty() {
            // Retain stored `in_assembly1` seeds when an entity was truncated beyond 128 ops.
            continue;
        }
        let fallback_base = seeds[0].0.as_str();
        let mut rebuilt: BTreeMap<String, StemChainRecord> = BTreeMap::new();
        let mut next_suffix = 2u32;
        for admitted in &buckets[ent_idx] {
            insert_admitted_op_into_rebuilt(
                pdb_id,
                fallback_base,
                *admitted,
                &mut rebuilt,
                &mut next_suffix,
            );
        }
        ent.pdb_chains = rebuilt;
    }
    true
}

fn expand_entity_legacy_asu_ops(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    ent: &mut StemPolymerEntity,
) {
    let stored_seeds = collect_entity_stored_seeds(ent);
    // Legacy / unannotated `.pdb` path: each stored chain owns only its own Kabsch-deduplicated ASU mates.
    for (base_chain, base_cid, _) in stored_seeds {
        let ops = p3d.assembly_ops_for_chain(base_cid);
        let mut next_suffix = 2u32;
        for (op_idx, op) in ops.iter().enumerate() {
            if (op.flags & ASM_OP_ASU_IDENTICAL) == 0 || !op.is_valid_proper_se3() {
                continue;
            }
            let op_src_cid = P3dChainId::new(op.source_chain_id).unwrap_or(base_cid);
            if op_src_cid != base_cid || op.is_exact_identity() {
                continue;
            }
            let mate_label = allocate_unique_mate_label(
                &base_chain,
                op.mate_chain_label_str(),
                &ent.pdb_chains,
                &mut next_suffix,
            );
            let proximity_rank = u16::try_from(op_idx.saturating_add(1)).unwrap_or(u16::MAX);
            ent.pdb_chains.insert(
                mate_label.clone(),
                StemChainRecord {
                    resolved: Some(ResolvedAssemblyChain::virtual_mate(op_src_cid, *op)),
                    accession: format!("{pdb_id}_{mate_label}"),
                    proximity_rank,
                },
            );
        }
    }
}

fn canonicalize_and_optionally_expand_stem_entities(
    pdb_id: &str,
    stem_entities: BTreeMap<PolymerEntityKey, StemPolymerEntity>,
    expand_siblings: bool,
    has_homomer_class: bool,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    match_ctx: &mut SiblingMatchContext,
) -> Vec<StemPolymerEntity> {
    let mut sorted: Vec<StemPolymerEntity> = stem_entities.into_values().collect();
    sorted.sort_by_key(StemPolymerEntity::canonical_seed);
    let Some(p3d) = p3d_opt else {
        return sorted;
    };

    let any_hit_excluded_from_assembly1 = sorted.iter().any(|ent| {
        ent.pdb_chains.values().any(|rec| {
            rec.resolved.is_some_and(|rc| {
                rc.se3_op.is_none()
                    && p3d
                        .chain_assembly_meta(rc.source_cid)
                        .is_some_and(|m| m.has_assembly1_meta() && !m.in_assembly1())
            })
        })
    });

    if expand_siblings || any_hit_excluded_from_assembly1 {
        let candidates = enumerate_stem_prefix_chains(p3d, pdb_id);
        for ent in &mut sorted {
            let Some(seed_cid) = ent.canonical_seed().1 else {
                continue;
            };
            for (sib_chain, sib_cid, sib_acc) in &candidates {
                if ent.pdb_chains.contains_key(sib_chain) {
                    continue;
                }
                if chains_belong_to_same_polymer_entity(p3d, seed_cid, *sib_cid, match_ctx) {
                    ent.pdb_chains.insert(
                        sib_chain.clone(),
                        StemChainRecord {
                            resolved: Some(ResolvedAssemblyChain::stored(*sib_cid)),
                            accession: sib_acc.clone(),
                            proximity_rank: 0,
                        },
                    );
                }
            }
        }
        sorted.sort_by_key(StemPolymerEntity::canonical_seed);
    }

    let mut merged: Vec<StemPolymerEntity> = if sorted.len() < 2 {
        sorted
    } else {
        let mut acc: Vec<StemPolymerEntity> = Vec::with_capacity(sorted.len());
        for ent in sorted {
            let ent_seed = ent.canonical_seed().1;
            let target_idx = ent_seed.and_then(|cid_b| {
                acc.iter().position(|prev| {
                    prev.canonical_seed().1.is_some_and(|cid_a| {
                        chains_belong_to_same_polymer_entity(p3d, cid_a, cid_b, match_ctx)
                    })
                })
            });
            if let Some(idx) = target_idx {
                acc[idx].merge_from(ent);
            } else {
                acc.push(ent);
            }
        }
        acc
    };

    let stem_has_assembly1_meta = merged.iter().any(|ent| {
        ent.pdb_chains.values().any(|rec| {
            rec.resolved.is_some_and(|rc| {
                rc.se3_op.is_none()
                    && p3d
                        .chain_assembly_meta(rc.source_cid)
                        .is_some_and(RawChainAssemblyMeta::has_assembly1_meta)
            })
        })
    });

    if stem_has_assembly1_meta {
        for ent in &mut merged {
            ent.pdb_chains.retain(|_, rec| {
                let Some(rc) = rec.resolved else {
                    return true;
                };
                if rc.se3_op.is_some() {
                    return true;
                }
                p3d.chain_assembly_meta(rc.source_cid)
                    .is_none_or(|m| !m.has_assembly1_meta() || m.in_assembly1())
            });
        }
        merged.retain(|ent| !ent.pdb_chains.is_empty());
    }

    let should_expand_ops = has_homomer_class
        || merged.len() >= 2
        || merged.first().is_some_and(|e| e.class_best.len() >= 2);
    if should_expand_ops {
        let rebuilt_biomt =
            rebuild_stem_entities_in_single_assembly1_frame(p3d, pdb_id, &mut merged, match_ctx);
        if !rebuilt_biomt && !stem_has_assembly1_meta {
            for ent in &mut merged {
                expand_entity_legacy_asu_ops(p3d, pdb_id, ent);
            }
        }
    }

    merged
}

fn upsert_best_hit_entry(
    map: &mut BTreeMap<usize, HitAlignmentSummary>,
    key: usize,
    cand: HitAlignmentSummary,
) {
    match map.entry(key) {
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert(cand);
        }
        std::collections::btree_map::Entry::Occupied(mut o) => {
            if cand.rank_key() > o.get().rank_key() {
                o.insert(cand);
            }
        }
    }
}

fn ingest_hits_by_stem(
    parsed_chains: &[ParsedFastaChain],
    per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
    chain_to_class: &[usize],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) -> BTreeMap<String, BTreeMap<PolymerEntityKey, StemPolymerEntity>> {
    let mut by_stem: BTreeMap<String, BTreeMap<PolymerEntityKey, StemPolymerEntity>> =
        BTreeMap::new();
    for chain_idx in 0..per_chain_hits.num_chains() {
        if parsed_chains
            .get(chain_idx)
            .is_some_and(|c| is_low_complexity_sequence(&c.residues))
        {
            continue;
        }
        let u = chain_to_class.get(chain_idx).copied().unwrap_or(0);
        for hit in per_chain_hits.hits_for_chain(chain_idx) {
            if hit.cov_query < super::MIN_PDB_NOVELTY_COV_QUERY {
                continue;
            }
            if let Some(p3d) = p3d_opt
                && let Some(cid) = P3dChainId::new(hit.chain_id)
                && is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid)
            {
                continue;
            }
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let pdb_id = stem.to_ascii_uppercase();
            let stem_entities = by_stem.entry(pdb_id).or_default();
            let key = resolve_hit_entity_key(hit, &pdb_chain, p3d_opt, stem_entities);
            let Some(ent) = stem_entities.get_mut(&key) else {
                continue;
            };
            let summary = HitAlignmentSummary {
                pdb_chain,
                pct_id_1d: TemplateCoverageMetrics::exact_hit_pct_id_1d(hit),
                cov_query: hit.cov_query,
                cov_target: hit.cov_target,
                tm_score: hit.tm_score.filter(|v| v.is_finite()),
                resolution_x100: hit
                    .resolution_angstroms
                    .and_then(ExperimentalResolution::from_angstroms)
                    .map_or(0, |r| r.hundredths().min(u16::MAX - 1)),
                target_span: hit.target_span,
            };
            upsert_best_hit_entry(&mut ent.class_best, u, summary.clone());
            upsert_best_hit_entry(&mut ent.chain_best, chain_idx, summary);
        }
    }
    by_stem
}

fn collect_unmapped_assembly1_chains_for_homomer(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    mapped_ent: &StemPolymerEntity,
    match_ctx: &mut SiblingMatchContext,
) -> Vec<ResolvedAssemblyChain> {
    let mapped_cids: BTreeSet<P3dChainId> = mapped_ent
        .pdb_chains
        .values()
        .filter_map(|rec| rec.resolved.map(|rc| rc.source_cid))
        .collect();
    let seed_cid = mapped_cids.iter().next().copied();
    let shared_entry_id = mapped_cids.iter().find_map(|&cid| {
        let eid = p3d.assembly_entry_id(cid)?;
        p3d.assembly_ops_for_entry(eid)
            .iter()
            .take(MAX_ASSEMBLY1_OPS_PER_ENTRY)
            .any(is_valid_biomt_assembly1_op)
            .then_some(eid)
    });

    if let Some(entry_id) = shared_entry_id {
        let ops = p3d.assembly_ops_for_entry(entry_id);
        let mut seen_keys: Vec<CanonicalSe3OpKey> = Vec::new();
        let mut rows: Vec<(String, usize, ResolvedAssemblyChain)> = Vec::new();
        for (op_idx, op) in ops.iter().take(MAX_ASSEMBLY1_OPS_PER_ENTRY).enumerate() {
            if !is_valid_biomt_assembly1_op(op) {
                continue;
            }
            let Some(src_cid) = P3dChainId::new(op.source_chain_id) else {
                continue;
            };
            if mapped_cids.contains(&src_cid)
                || seed_cid.is_some_and(|seed| {
                    chains_belong_to_same_polymer_entity(p3d, seed, src_cid, match_ctx)
                })
            {
                continue;
            }
            let key = CanonicalSe3OpKey::from_op(op);
            if seen_keys.contains(&key) {
                continue;
            }
            seen_keys.push(key);
            let raw_label = op.mate_chain_label_str();
            let label = if raw_label.is_empty() {
                pvault_core::types::SeqId::new(src_cid.get())
                    .and_then(|sid| p3d.metadata().get_accession(sid).ok())
                    .map_or_else(String::new, |acc| {
                        split_colabfold_template_and_chain(&acc, src_cid.get()).1
                    })
            } else {
                raw_label.to_owned()
            };
            let resolved = if op.is_exact_identity() {
                ResolvedAssemblyChain::stored(src_cid)
            } else {
                ResolvedAssemblyChain::virtual_mate(src_cid, *op)
            };
            rows.push((label, op_idx, resolved));
        }
        rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        return rows
            .into_iter()
            .take(MAX_UNMAPPED_HETEROMER_CONTACT_CHAINS)
            .map(|(_, _, rc)| rc)
            .collect();
    }

    let mut candidates = enumerate_stem_prefix_chains(p3d, pdb_id);
    candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.get().cmp(&b.1.get())));
    let mut out = Vec::with_capacity(MAX_UNMAPPED_HETEROMER_CONTACT_CHAINS);
    for (_, cid, _) in candidates {
        if out.len() >= MAX_UNMAPPED_HETEROMER_CONTACT_CHAINS {
            break;
        }
        if p3d
            .chain_assembly_meta(cid)
            .is_some_and(|m| m.has_assembly1_meta() && !m.in_assembly1())
        {
            continue;
        }
        if mapped_cids.contains(&cid)
            || seed_cid
                .is_some_and(|seed| chains_belong_to_same_polymer_entity(p3d, seed, cid, match_ctx))
        {
            continue;
        }
        out.push(ResolvedAssemblyChain::stored(cid));
    }
    out
}

fn filter_homomer_crystal_packing_chains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
    ca_cache: &mut State0CaCache,
    match_ctx: &mut SiblingMatchContext,
) -> Option<BTreeMap<usize, BTreeSet<String>>> {
    let total_mappable: usize = assignment
        .iter()
        .filter_map(|&(u, e)| {
            Some(
                classes
                    .get(u)?
                    .chain_indices
                    .len()
                    .min(entities.get(e)?.pdb_chains.len()),
            )
        })
        .sum();
    if total_mappable < 2 {
        return None;
    }
    let needs_guard = assignment.iter().any(|&(u, e)| {
        let ent = entities.get(e);
        let is_homomer_slot = classes.get(u).is_some_and(|c| c.chain_indices.len() >= 2)
            && ent.is_some_and(|ent| ent.pdb_chains.len() >= 2);
        let has_virtual_se3_mate = ent.is_some_and(|ent| {
            ent.pdb_chains
                .values()
                .any(|r| r.resolved.is_some_and(|rc| rc.se3_op.is_some()))
        });
        is_homomer_slot || has_virtual_se3_mate
    });
    if !needs_guard {
        return None;
    }
    let candidates: Vec<EntityCandidateChains<'_>> = assignment
        .iter()
        .filter_map(|&(u, e)| {
            let cls = classes.get(u)?;
            let ent = entities.get(e)?;
            let mut ordered: Vec<(&str, u16, Option<ResolvedAssemblyChain>)> = ent
                .pdb_chains
                .iter()
                .map(|(ch, rec)| (ch.as_str(), rec.proximity_rank, rec.resolved))
                .collect();
            ordered.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
            let chains = ordered.into_iter().map(|(ch, _, rc)| (ch, rc)).collect();
            Some(EntityCandidateChains {
                entity_idx: e,
                required_copies: cls.chain_indices.len(),
                chains,
            })
        })
        .collect();
    let is_pure_homomer_query =
        classes.len() == 1 && assignment.len() == 1 && classes[0].chain_indices.len() >= 2;
    let mapped_ent_for_veto = is_pure_homomer_query
        .then(|| assignment.first().and_then(|&(_, e)| entities.get(e)))
        .flatten();
    Some(
        select_physically_connected_assembly_chains_with_heteromer_veto(
            p3d,
            &candidates,
            ca_cache,
            mapped_ent_for_veto.is_some(),
            || {
                mapped_ent_for_veto.map_or_else(Vec::new, |mapped_ent| {
                    collect_unmapped_assembly1_chains_for_homomer(
                        p3d, pdb_id, mapped_ent, match_ctx,
                    )
                })
            },
        ),
    )
}

struct BipartiteAssembliesOutcome {
    shared: Vec<SharedPdbAssemblyDto>,
    resolved_assembly_chains: BTreeMap<(String, String), ResolvedAssemblyChain>,
    paralog_competitions: Vec<ParalogCompetitionFinding>,
}

/// Maximum number of shared multi-chain PDB assemblies emitted on wire DTOs (`INV-W3C-SHARED-PDB-RANK-2`).
pub(crate) const MAX_WIRE_SHARED_PDB_ASSEMBLIES: usize = 8;

/// Cohesive output of `materialize_stem_subunit_mappings` preserving exact bidirectional target
/// coverage and fallback resolution without altering wire `PdbSubunitMappingDto`.
struct MaterializedStemMappings {
    mappings: Vec<PdbSubunitMappingDto>,
    min_cov_target: u8,
    fallback_resolution_x100: u16,
}

struct RankedSharedAssembly {
    dto: SharedPdbAssemblyDto,
    min_id: u8,
    min_cov_query: u8,
    min_cov_target: u8,
    all_subunits_have_tm: bool,
    sum_cov_weighted_tm: u64,
    sum_tm_micro: u64,
    sum_cov_query: u32,
    effective_resolution_x100: u16,
}

impl RankedSharedAssembly {
    /// Bidirectional full-coverage ranking tier (`ExactSolved100 < HighIdFullCoverage95 < OtherHomolog`)
    /// so full-length `95–99%`-ID native complexes still outrank partial/fusion-chimera entries
    /// (`cov_target < 80%`) while `AlreadySolved` classification remains strictly exact `100%`
    /// (`INV-W9-SOLVED-TIER-BIDIR-4`, `INV-W15A-EXACT-100-SOLVED-3`).
    #[inline]
    const fn coverage_ranking_tier(&self) -> MonomerFullCoverageTier {
        MonomerFullCoverageTier::classify_experimental(TemplateCoverageMetrics::new(
            self.min_id,
            self.min_cov_query,
            self.min_cov_target,
        ))
    }
}

fn record_resolved_mappings_and_resolution(
    pdb_id: &str,
    entities: &[StemPolymerEntity],
    mappings: &[PdbSubunitMappingDto],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    fallback_resolution_x100: u16,
    resolved_chains: &mut BTreeMap<(String, String), ResolvedAssemblyChain>,
) -> u16 {
    let view_opt = p3d_opt.map(StructureVaultReader::index_view);
    let mut best_eff_res = u16::MAX;
    for mapping in mappings {
        let resolved_opt = entities.iter().find_map(|ent| {
            ent.pdb_chains
                .get(&mapping.pdb_chain)
                .and_then(|r| r.resolved)
        });
        if let Some(rc) = resolved_opt {
            resolved_chains.insert((pdb_id.to_owned(), mapping.pdb_chain.clone()), rc);
            if let Some(view) = view_opt.as_ref() {
                let soa = view.soa_3d();
                let idx = rc.source_cid.get() as usize;
                if idx < soa.num_chains() {
                    let eff = effective_resolution_x100(soa.resolution_hundredths_at(idx));
                    best_eff_res = best_eff_res.min(eff);
                }
            }
        }
    }
    if best_eff_res == u16::MAX {
        effective_resolution_x100(fallback_resolution_x100)
    } else {
        best_eff_res
    }
}

fn build_ranked_shared_assembly(
    pdb_id: String,
    entities: &[StemPolymerEntity],
    materialized: MaterializedStemMappings,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    resolved_chains: &mut BTreeMap<(String, String), ResolvedAssemblyChain>,
) -> RankedSharedAssembly {
    let MaterializedStemMappings {
        mappings,
        min_cov_target,
        fallback_resolution_x100,
    } = materialized;
    let effective_resolution_x100 = record_resolved_mappings_and_resolution(
        &pdb_id,
        entities,
        &mappings,
        p3d_opt,
        fallback_resolution_x100,
        resolved_chains,
    );
    let min_id = mappings.iter().map(|m| m.pct_id_1d).min().unwrap_or(0);
    let min_cov_query = mappings.iter().map(|m| m.cov_query).min().unwrap_or(0);
    let max_pct_id_1d = mappings.iter().map(|m| m.pct_id_1d).max().unwrap_or(0);
    let max_cov_query = mappings.iter().map(|m| m.cov_query).max().unwrap_or(0);
    let max_tm_score = mappings
        .iter()
        .filter_map(|m| m.tm_score.filter(|v| v.is_finite()))
        .reduce(f32::max);
    let all_subunits_have_tm = !mappings.is_empty()
        && mappings
            .iter()
            .all(|m| m.tm_score.is_some_and(f32::is_finite));
    let sum_cov_weighted_tm: u64 = mappings
        .iter()
        .filter_map(|m| {
            m.tm_score
                .map(|tm| u64::from(tm_micro_u32(tm)).saturating_mul(u64::from(m.cov_query)))
        })
        .sum();
    let sum_tm_micro: u64 = mappings
        .iter()
        .filter_map(|m| m.tm_score.map(|tm| u64::from(tm_micro_u32(tm))))
        .sum();
    let sum_cov_query: u32 = mappings.iter().map(|m| u32::from(m.cov_query)).sum();
    let resolution_angstroms = (effective_resolution_x100 != u16::MAX)
        .then(|| ExperimentalResolution::from_hundredths(effective_resolution_x100))
        .flatten()
        .map(ExperimentalResolution::angstroms);
    RankedSharedAssembly {
        dto: SharedPdbAssemblyDto {
            pdb_id,
            subunit_mappings: mappings,
            max_pct_id_1d,
            max_cov_query,
            max_tm_score,
            resolution_angstroms,
        },
        min_id,
        min_cov_query,
        min_cov_target,
        all_subunits_have_tm,
        sum_cov_weighted_tm,
        sum_tm_micro,
        sum_cov_query,
        effective_resolution_x100,
    }
}

/// Pure-homomer paralog identity prefilter (`INV-W15B-PURE-HOMOMER-PARALOG-GUARD-6`; Levy et al.,
/// *Nature* 2008): rejects `< VERIFIED_COCOMPLEX_MIN_PCT_ID` (`80%`) stems prior to SE(3) expansion.
#[inline]
fn stem_passes_pure_homomer_id_prefilter(
    is_pure_homomer_query: bool,
    stem_entities: &BTreeMap<PolymerEntityKey, StemPolymerEntity>,
) -> bool {
    !is_pure_homomer_query
        || stem_entities.values().any(|ent| {
            ent.class_best
                .values()
                .any(|s| s.pct_id_1d >= super::VERIFIED_COCOMPLEX_MIN_PCT_ID)
        })
}

fn collect_bipartite_shared_pdb_assemblies(
    parsed_chains: &[ParsedFastaChain],
    per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    orig_chain_ids: Option<&[u32]>,
) -> BipartiteAssembliesOutcome {
    let num_chains = parsed_chains.len().max(per_chain_hits.num_chains());
    let (classes, chain_to_class) = build_query_equivalence_classes(parsed_chains, num_chains);
    let by_stem = ingest_hits_by_stem(parsed_chains, per_chain_hits, &chain_to_class, p3d_opt);
    let has_homomer_class = classes.iter().any(|c| c.chain_indices.len() >= 2);
    let is_pure_homomer_query = classes.len() == 1 && classes[0].chain_indices.len() >= 2;
    let expand_stems = if has_homomer_class && p3d_opt.is_some() {
        select_top_homomer_expansion_stems(&by_stem)
    } else {
        BTreeSet::new()
    };

    let mut match_ctx = SiblingMatchContext::default();
    let mut ca_cache = State0CaCache::default();
    let mut ranked_shared: Vec<RankedSharedAssembly> = Vec::new();
    let mut resolved_chains: BTreeMap<(String, String), ResolvedAssemblyChain> = BTreeMap::new();
    let mut paralog_witnesses: BTreeMap<(usize, usize), ParalogWitness> = BTreeMap::new();
    let mut coassembled_distinct_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    for (pdb_id, stem_entities) in by_stem {
        if !stem_passes_pure_homomer_id_prefilter(is_pure_homomer_query, &stem_entities) {
            continue;
        }
        let do_expand = expand_stems.contains(&pdb_id);
        let entities = canonicalize_and_optionally_expand_stem_entities(
            &pdb_id,
            stem_entities,
            do_expand,
            has_homomer_class,
            p3d_opt,
            &mut match_ctx,
        );
        let assignment = solve_entity_class_bipartite_matching(&classes, &entities);
        let allowed_opt = p3d_opt.and_then(|p3d| {
            filter_homomer_crystal_packing_chains(
                p3d,
                &pdb_id,
                &classes,
                &entities,
                &assignment,
                &mut ca_cache,
                &mut match_ctx,
            )
        });
        let materialized = materialize_stem_subunit_mappings(
            &classes,
            &entities,
            &assignment,
            allowed_opt.as_ref(),
            orig_chain_ids,
        );
        let is_multichain = materialized.mappings.len() >= 2
            && (!is_pure_homomer_query
                || materialized
                    .mappings
                    .iter()
                    .all(|m| m.pct_id_1d >= super::VERIFIED_COCOMPLEX_MIN_PCT_ID));
        if is_multichain {
            record_coassembled_distinct_pairs(
                &classes,
                &entities,
                &assignment,
                &materialized.mappings,
                orig_chain_ids,
                &mut coassembled_distinct_pairs,
            );
        }
        record_paralog_competition_witnesses(
            ParalogWitnessCtx {
                pdb_id: &pdb_id,
                classes: &classes,
                entities: &entities,
                assignment: &assignment,
                materialized_mappings: &materialized.mappings,
                orig_chain_ids,
                is_multichain_assembly: is_multichain,
                p3d_opt,
            },
            &mut paralog_witnesses,
        );
        if is_multichain {
            ranked_shared.push(build_ranked_shared_assembly(
                pdb_id,
                &entities,
                materialized,
                p3d_opt,
                &mut resolved_chains,
            ));
        }
    }

    paralog_witnesses.retain(|pair, _| !coassembled_distinct_pairs.contains(pair));

    let shared = sort_ranked_shared_assemblies(ranked_shared);

    let paralog_competitions = build_paralog_competition_findings(
        parsed_chains,
        &classes,
        paralog_witnesses,
        orig_chain_ids,
    );
    BipartiteAssembliesOutcome {
        shared,
        resolved_assembly_chains: resolved_chains,
        paralog_competitions,
    }
}

/// Deterministically sorts all shared multi-chain PDB assemblies without truncating so internal
/// Stage-5 consumers (`interfaces.rs`, pairing, membrane-bridging) see the complete ranked
/// universe (`INV-W3C-SHARED-PDB-RANK-2`).
///
/// Partitions assemblies into disjoint `(subunit_count, coverage_ranking_tier)` cohorts and
/// applies a symmetric cohort-invariant total order: when every assembly in a cohort has verified
/// Kabsch `tm_score` on all mapped subunits, `sum_cov_weighted_tm` / `sum_tm_micro` lead; when
/// any assembly in the cohort lacks superposition (`tm_score: None`), coverage completeness and
/// resolution lead so a stray partial `Some(0.346)` hit can never outrank an unsuperposed
/// higher-coverage / higher-resolution complex.
fn sort_ranked_shared_assemblies(
    mut ranked: Vec<RankedSharedAssembly>,
) -> Vec<SharedPdbAssemblyDto> {
    let mut cohort_all_verified_tm: BTreeMap<(usize, MonomerFullCoverageTier), bool> =
        BTreeMap::new();
    for item in &ranked {
        let cohort = (
            item.dto.subunit_mappings.len(),
            item.coverage_ranking_tier(),
        );
        cohort_all_verified_tm
            .entry(cohort)
            .and_modify(|all_tm| *all_tm &= item.all_subunits_have_tm)
            .or_insert(item.all_subunits_have_tm);
    }
    ranked.sort_by(|a, b| {
        let cohort_a = (a.dto.subunit_mappings.len(), a.coverage_ranking_tier());
        let cohort_b = (b.dto.subunit_mappings.len(), b.coverage_ranking_tier());
        b.dto
            .subunit_mappings
            .len()
            .cmp(&a.dto.subunit_mappings.len())
            .then_with(|| a.coverage_ranking_tier().cmp(&b.coverage_ranking_tier()))
            .then_with(|| {
                debug_assert_eq!(cohort_a, cohort_b);
                let use_tm_primary = cohort_all_verified_tm
                    .get(&cohort_a)
                    .copied()
                    .unwrap_or(false);
                if use_tm_primary {
                    b.sum_cov_weighted_tm
                        .cmp(&a.sum_cov_weighted_tm)
                        .then_with(|| b.sum_tm_micro.cmp(&a.sum_tm_micro))
                        .then_with(|| b.sum_cov_query.cmp(&a.sum_cov_query))
                        .then_with(|| b.min_cov_query.cmp(&a.min_cov_query))
                        .then_with(|| {
                            a.effective_resolution_x100
                                .cmp(&b.effective_resolution_x100)
                        })
                        .then_with(|| b.min_id.cmp(&a.min_id))
                        .then_with(|| b.dto.max_pct_id_1d.cmp(&a.dto.max_pct_id_1d))
                        .then_with(|| a.dto.pdb_id.cmp(&b.dto.pdb_id))
                } else {
                    b.sum_cov_query
                        .cmp(&a.sum_cov_query)
                        .then_with(|| b.min_cov_query.cmp(&a.min_cov_query))
                        .then_with(|| {
                            a.effective_resolution_x100
                                .cmp(&b.effective_resolution_x100)
                        })
                        .then_with(|| b.min_id.cmp(&a.min_id))
                        .then_with(|| b.dto.max_pct_id_1d.cmp(&a.dto.max_pct_id_1d))
                        .then_with(|| b.sum_cov_weighted_tm.cmp(&a.sum_cov_weighted_tm))
                        .then_with(|| b.sum_tm_micro.cmp(&a.sum_tm_micro))
                        .then_with(|| a.dto.pdb_id.cmp(&b.dto.pdb_id))
                }
            })
    });
    ranked.into_iter().map(|r| r.dto).collect()
}

/// Builds the canonical sorted, deduplicated query-chain subset key covered by a shared assembly.
pub(crate) fn assembly_covered_chain_subset(asm: &SharedPdbAssemblyDto) -> Vec<u32> {
    let mut subset: Vec<u32> = asm
        .subunit_mappings
        .iter()
        .map(|m| m.query_chain_id)
        .collect();
    subset.sort_unstable();
    subset.dedup();
    subset
}

/// Coverage-binned diversity signature (`(query_chain_id, cov_query / 5)` sorted by `query_chain_id`)
/// preventing redundant crystal series at identical partial coverage (e.g., 51%-cov series) from
/// crowding out higher- or differently-covering assemblies in the top wire slice.
fn assembly_coverage_signature(asm: &SharedPdbAssemblyDto) -> Vec<(u32, u8)> {
    let mut sig: Vec<(u32, u8)> = asm
        .subunit_mappings
        .iter()
        .map(|m| (m.query_chain_id, m.cov_query / 5))
        .collect();
    sig.sort_unstable();
    sig.dedup_by_key(|(cid, _)| *cid);
    sig
}

/// Selects up to `max_wire` assemblies for wire DTO emission via deterministic three-pass
/// subset- and coverage-diverse selection (`INV-W3C-SHARED-PDB-RANK-2`):
/// 1. Pass 1 reserves the highest-ranked assembly for each distinct covered query-chain subset.
/// 2. Pass 2 reserves the highest-ranked remaining assembly for each distinct per-chain coverage
///    bin (`cov_query / 5`) so redundant same-series structures do not crowd out distinct spans.
/// 3. Pass 3 backfills remaining slots up to `max_wire` in global rank order.
///
/// The output preserves strict global rank order (guaranteeing `wire[0] == ranked[0]`).
#[must_use]
pub(crate) fn select_subset_diverse_wire_assemblies(
    ranked: Vec<SharedPdbAssemblyDto>,
    max_wire: usize,
) -> Vec<SharedPdbAssemblyDto> {
    if ranked.len() <= max_wire {
        return ranked;
    }
    let mut selected = vec![false; ranked.len()];
    let mut selected_count = 0usize;
    let mut seen_subsets: BTreeSet<Vec<u32>> = BTreeSet::new();
    let mut seen_cov_sigs: BTreeSet<Vec<(u32, u8)>> = BTreeSet::new();
    for (idx, asm) in ranked.iter().enumerate() {
        if selected_count >= max_wire {
            break;
        }
        if seen_subsets.insert(assembly_covered_chain_subset(asm)) {
            selected[idx] = true;
            selected_count += 1;
            seen_cov_sigs.insert(assembly_coverage_signature(asm));
        }
    }
    for (idx, asm) in ranked.iter().enumerate() {
        if selected_count >= max_wire {
            break;
        }
        if !selected[idx] && seen_cov_sigs.insert(assembly_coverage_signature(asm)) {
            selected[idx] = true;
            selected_count += 1;
        }
    }
    for is_sel in &mut selected {
        if selected_count >= max_wire {
            break;
        }
        if !*is_sel {
            *is_sel = true;
            selected_count += 1;
        }
    }
    ranked
        .into_iter()
        .zip(selected)
        .filter_map(|(asm, keep)| keep.then_some(asm))
        .collect()
}

fn compute_class_entity_weight(
    cls: &QueryEquivalenceClass,
    ent: &StemPolymerEntity,
    u: usize,
) -> i64 {
    let Some(edge) = ent.class_best.get(&u) else {
        return 0;
    };
    let copies = cls.chain_indices.len().min(ent.pdb_chains.len());
    if copies == 0 {
        return 0;
    }
    let copies_i64 = i64::try_from(copies).unwrap_or(16);
    copies_i64 * 1_000_000_000
        + i64::from(edge.pct_id_1d) * 100_000
        + i64::from(edge.cov_query) * 1_000
        + i64::from(edge.tm_score.map_or(0, tm_milli_i32))
}

/// Exact integer Kuhn-Munkres (`Hungarian`) maximum-weight bipartite matching over
/// `M` canonical query equivalence classes (`M <= 16`) and `K` PDB polymer entities.
fn solve_entity_class_bipartite_matching(
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
) -> Vec<(usize, usize)> {
    let num_classes = classes.len();
    let num_entities = entities.len();
    if num_classes == 0 || num_entities == 0 {
        return Vec::new();
    }
    let dim = num_classes.max(num_entities);
    let mut weights = vec![0_i64; dim * dim];
    for (cls_idx, cls) in classes.iter().enumerate() {
        let row_off = cls_idx * dim;
        for (ent_idx, ent) in entities.iter().enumerate() {
            weights[row_off + ent_idx] = compute_class_entity_weight(cls, ent, cls_idx);
        }
    }

    // Standard 1-indexed O(dim^3) Hungarian maximization converted to minimization via `-weight`.
    let mut u_pot = vec![0_i64; dim + 1];
    let mut v_pot = vec![0_i64; dim + 1];
    let mut p_col = vec![0_usize; dim + 1];
    let mut way = vec![0_usize; dim + 1];
    let mut min_v = vec![0_i64; dim + 1];
    let mut used = vec![false; dim + 1];

    for row_idx in 1..=dim {
        p_col[0] = row_idx;
        let mut j0 = 0_usize;
        min_v.fill(i64::MAX / 4);
        used.fill(false);
        loop {
            used[j0] = true;
            let i0 = p_col[j0];
            let row_off = (i0 - 1) * dim;
            let mut delta = i64::MAX / 4;
            let mut j1 = 0_usize;
            for col_idx in 1..=dim {
                if used[col_idx] {
                    continue;
                }
                let cost = -weights[row_off + (col_idx - 1)];
                let cur = cost - u_pot[i0] - v_pot[col_idx];
                if cur < min_v[col_idx] {
                    min_v[col_idx] = cur;
                    way[col_idx] = j0;
                }
                if min_v[col_idx] < delta {
                    delta = min_v[col_idx];
                    j1 = col_idx;
                }
            }
            for col_idx in 0..=dim {
                if used[col_idx] {
                    u_pot[p_col[col_idx]] += delta;
                    v_pot[col_idx] -= delta;
                } else {
                    min_v[col_idx] -= delta;
                }
            }
            j0 = j1;
            if p_col[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p_col[j0] = p_col[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs = Vec::new();
    for (col_idx, &row) in p_col.iter().enumerate().take(num_entities + 1).skip(1) {
        if (1..=num_classes).contains(&row) {
            let cls_idx = row - 1;
            let ent_idx = col_idx - 1;
            if weights[cls_idx * dim + ent_idx] > 0 {
                pairs.push((cls_idx, ent_idx));
            }
        }
    }
    pairs.sort_unstable_by_key(|&(cls_idx, ent_idx)| (cls_idx, ent_idx));
    pairs
}

fn materialize_stem_subunit_mappings(
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
    allowed_chains: Option<&BTreeMap<usize, BTreeSet<String>>>,
    orig_chain_ids: Option<&[u32]>,
) -> MaterializedStemMappings {
    let mut mappings = Vec::new();
    let mut min_cov_target = u8::MAX;
    let mut best_fallback_eff_res = u16::MAX;
    let mut push_mapping =
        |q_idx: usize, pdb_chain: &str, rec: &StemChainRecord, hit: &HitAlignmentSummary| {
            min_cov_target = min_cov_target.min(hit.cov_target);
            best_fallback_eff_res =
                best_fallback_eff_res.min(effective_resolution_x100(hit.resolution_x100));
            mappings.push(PdbSubunitMappingDto {
                query_chain_id: resolve_orig_chain_id(orig_chain_ids, q_idx),
                pdb_chain: pdb_chain.to_owned(),
                template_accession: rec.accession.clone(),
                pct_id_1d: hit.pct_id_1d,
                cov_query: hit.cov_query,
                cov_target: hit.cov_target,
                tm_score: hit.tm_score,
            });
        };
    for &(u, e) in assignment {
        let (Some(cls), Some(ent)) = (classes.get(u), entities.get(e)) else {
            continue;
        };
        let Some(class_edge) = ent.class_best.get(&u) else {
            continue;
        };
        let allowed_set = allowed_chains.map(|m| m.get(&e));
        let mut filtered_chains: Vec<(&String, &StemChainRecord)> = ent
            .pdb_chains
            .iter()
            .filter(|(ch, _)| match allowed_set {
                None => true,
                Some(Some(set)) => set.contains(ch.as_str()),
                Some(None) => false,
            })
            .collect();
        filtered_chains.sort_unstable_by(|a, b| {
            a.1.proximity_rank
                .cmp(&b.1.proximity_rank)
                .then_with(|| a.0.cmp(b.0))
        });
        let copies = cls.chain_indices.len().min(filtered_chains.len());
        if copies == 0 {
            continue;
        }
        if copies == 1
            && let Some(rec) = ent.pdb_chains.get(&class_edge.pdb_chain)
            && allowed_set.is_none_or(|opt| opt.is_some_and(|s| s.contains(&class_edge.pdb_chain)))
        {
            let q_idx = cls.chain_indices[0];
            let hit = ent.chain_best.get(&q_idx).unwrap_or(class_edge);
            push_mapping(q_idx, &class_edge.pdb_chain, rec, hit);
            continue;
        }
        for (&q_idx, (pdb_chain, rec)) in cls.chain_indices.iter().zip(filtered_chains).take(copies)
        {
            let hit = ent.chain_best.get(&q_idx).unwrap_or(class_edge);
            push_mapping(q_idx, pdb_chain, rec, hit);
        }
    }
    mappings.sort_by_key(|m| m.query_chain_id);
    MaterializedStemMappings {
        min_cov_target: if mappings.is_empty() {
            0
        } else {
            min_cov_target
        },
        fallback_resolution_x100: if best_fallback_eff_res == u16::MAX {
            0
        } else {
            best_fallback_eff_res
        },
        mappings,
    }
}

fn record_coassembled_distinct_pairs(
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
    mappings: &[PdbSubunitMappingDto],
    orig_chain_ids: Option<&[u32]>,
    coassembled_distinct_pairs: &mut BTreeSet<(usize, usize)>,
) {
    let strong_materialized: Vec<(usize, usize)> = assignment
        .iter()
        .copied()
        .filter(|&(u, e)| {
            let Some(cls) = classes.get(u) else {
                return false;
            };
            let Some(edge) = entities.get(e).and_then(|ent| ent.class_best.get(&u)) else {
                return false;
            };
            if edge.pct_id_1d < 70 || edge.cov_query < 50 {
                return false;
            }
            cls.chain_indices.iter().any(|&q_idx| {
                let q_id = resolve_orig_chain_id(orig_chain_ids, q_idx);
                mappings.iter().any(|m| m.query_chain_id == q_id)
            })
        })
        .collect();
    for (idx_a, &(u, e_u)) in strong_materialized.iter().enumerate() {
        for &(v, e_v) in &strong_materialized[(idx_a + 1)..] {
            if u != v && e_u != e_v {
                coassembled_distinct_pairs.insert(if u < v { (u, v) } else { (v, u) });
            }
        }
    }
}

/// Verifies exact residue-level overlap (`>= 30%` of the shorter mapped set) on a shared `.p3d`
/// polymer chain when two query classes pass the O(1) bounding-box interval check (`P0-6`),
/// preventing inserted crystallization-fusion chimeras (e.g., T4L inserted inside ADRB2 ICL3 in
/// `2RH1_A`/`4WTV_A`, where ADRB2's bounding box encloses T4L with 0 shared template residues)
/// from firing false `PARALOGOUS_SUBUNIT_COMPETITION`.
fn has_exact_paralog_template_residue_overlap(
    seq_u: &[Residue],
    seq_v: &[Residue],
    template_residues: &[Residue],
) -> bool {
    if seq_u.is_empty() || seq_v.is_empty() || template_residues.is_empty() {
        return false;
    }
    let proj_u = pvault_core::types::FrameProjection::<
        pvault_core::types::Construct,
        pvault_core::types::ModelAtom,
    >::build(seq_u, template_residues);
    let proj_v = pvault_core::types::FrameProjection::<
        pvault_core::types::Construct,
        pvault_core::types::ModelAtom,
    >::build(seq_v, template_residues);
    let mut mapped_u = 0usize;
    let mut mapped_v = 0usize;
    let mut shared = 0usize;
    for t_idx in 0..template_residues.len() {
        let has_u = proj_u.project_back_raw_0based(t_idx).is_some();
        let has_v = proj_v.project_back_raw_0based(t_idx).is_some();
        if has_u {
            mapped_u += 1;
        }
        if has_v {
            mapped_v += 1;
        }
        if has_u && has_v {
            shared += 1;
        }
    }
    let shorter = mapped_u.min(mapped_v);
    shorter > 0 && shared.saturating_mul(10) >= shorter.saturating_mul(3)
}

#[derive(Copy, Clone)]
struct ParalogWitnessCtx<'a> {
    pdb_id: &'a str,
    classes: &'a [QueryEquivalenceClass],
    entities: &'a [StemPolymerEntity],
    assignment: &'a [(usize, usize)],
    materialized_mappings: &'a [PdbSubunitMappingDto],
    orig_chain_ids: Option<&'a [u32]>,
    is_multichain_assembly: bool,
    p3d_opt: Option<&'a StructureVaultReader<LocalP3dMmapStorage>>,
}

fn record_paralog_competition_witnesses(
    ctx: ParalogWitnessCtx<'_>,
    witnesses: &mut BTreeMap<(usize, usize), ParalogWitness>,
) {
    for &(u, e) in ctx.assignment {
        let Some(ent) = ctx.entities.get(e) else {
            continue;
        };
        let Some(edge_u) = ent.class_best.get(&u) else {
            continue;
        };
        if !edge_u.is_strong_paralog_match() {
            continue;
        }
        let materialized_pdb_chain = ctx.classes.get(u).and_then(|cls_u| {
            cls_u.chain_indices.iter().find_map(|&q_idx| {
                let q_id = resolve_orig_chain_id(ctx.orig_chain_ids, q_idx);
                ctx.materialized_mappings
                    .iter()
                    .find(|m| m.query_chain_id == q_id)
                    .map(|m| m.pdb_chain.as_str())
            })
        });
        let mut unpacked_template: Option<Option<Vec<Residue>>> = None;
        for (&v, edge_v) in &ent.class_best {
            if v == u
                || !edge_v.is_strong_paralog_match()
                || !edge_u.has_paralog_template_interval_overlap(edge_v)
            {
                continue;
            }
            // INV-D1-PARALOG-BIPARTITE-3: if paralogous class `v` is already assigned to its
            // own distinct polymer entity `e_v != e` in this same PDB complex (e.g., Hb alpha/beta
            // or Fab VH/VL), it is a co-assembling heteromer partner rather than a competing isoform.
            if ctx
                .assignment
                .iter()
                .any(|&(c, ent_idx)| c == v && ent_idx != e)
            {
                continue;
            }
            // P0-6: verify exact template-residue overlap when `.p3d` template sequence is
            // available so chimeric insertion fusions (`ADRB2-T4L` in `2RH1_A`/`4WTV_A`) never
            // collide on bounding-box enclosure.
            if let Some(p3d) = ctx.p3d_opt {
                let tmpl_opt = unpacked_template.get_or_insert_with(|| {
                    ent.canonical_seed()
                        .1
                        .and_then(|cid| p3d.unpack_chain_residues(cid).ok())
                });
                if let (Some(tmpl), Some(cls_u), Some(cls_v)) =
                    (tmpl_opt.as_deref(), ctx.classes.get(u), ctx.classes.get(v))
                    && !has_exact_paralog_template_residue_overlap(
                        &cls_u.canonical_key.1,
                        &cls_v.canonical_key.1,
                        tmpl,
                    )
                {
                    continue;
                }
            }
            let pair = if u < v { (u, v) } else { (v, u) };
            let cand = ParalogWitness {
                is_multichain_assembly: ctx.is_multichain_assembly,
                min_pct_id: edge_u.pct_id_1d.min(edge_v.pct_id_1d),
                min_cov: edge_u.cov_query.min(edge_v.cov_query),
                min_tm_milli: edge_u
                    .tm_score
                    .map_or(0, tm_milli_i32)
                    .min(edge_v.tm_score.map_or(0, tm_milli_i32)),
                pdb_id: ctx.pdb_id.to_owned(),
                pdb_chain: materialized_pdb_chain
                    .unwrap_or(edge_u.pdb_chain.as_str())
                    .to_owned(),
                copy_count: ent.pdb_chains.len().max(1),
            };
            match witnesses.get(&pair) {
                Some(prev) if !cand.is_better_than(prev) => {}
                _ => {
                    witnesses.insert(pair, cand);
                }
            }
        }
    }
}

fn build_paralog_competition_findings(
    parsed_chains: &[ParsedFastaChain],
    classes: &[QueryEquivalenceClass],
    witnesses: BTreeMap<(usize, usize), ParalogWitness>,
    orig_chain_ids: Option<&[u32]>,
) -> Vec<ParalogCompetitionFinding> {
    let mut rows: Vec<((u32, u32), ParalogCompetitionFinding)> = Vec::new();
    for ((u_a, u_b), wit) in witnesses {
        let (Some(cls_a), Some(cls_b)) = (classes.get(u_a), classes.get(u_b)) else {
            continue;
        };
        let (Some(&idx_a), Some(&idx_b)) =
            (cls_a.chain_indices.first(), cls_b.chain_indices.first())
        else {
            continue;
        };
        let id_a = resolve_orig_chain_id(orig_chain_ids, idx_a);
        let id_b = resolve_orig_chain_id(orig_chain_ids, idx_b);
        let ((id_lo, lo_idx), (id_hi, hi_idx)) = if id_a <= id_b {
            ((id_a, idx_a), (id_b, idx_b))
        } else {
            ((id_b, idx_b), (id_a, idx_a))
        };
        let hdr_lo = parsed_chains
            .get(lo_idx)
            .map_or("chain", |c| c.header.as_str());
        let hdr_hi = parsed_chains
            .get(hi_idx)
            .map_or("chain", |c| c.header.as_str());
        let mut paralog_chain_ids: Vec<u32> = cls_a
            .chain_indices
            .iter()
            .chain(cls_b.chain_indices.iter())
            .map(|&ci| resolve_orig_chain_id(orig_chain_ids, ci))
            .collect();
        paralog_chain_ids.sort_unstable();
        paralog_chain_ids.dedup();
        rows.push((
            (id_lo, id_hi),
            ParalogCompetitionFinding {
                id_lo,
                id_hi,
                hdr_lo: hdr_lo.to_owned(),
                hdr_hi: hdr_hi.to_owned(),
                pdb_id: wit.pdb_id,
                pdb_chain: wit.pdb_chain,
                copy_count: wit.copy_count,
                chain_ids: paralog_chain_ids,
            },
        ));
    }
    rows.sort_by_key(|&(pair_ids, _)| pair_ids);
    rows.into_iter().map(|(_, f)| f).collect()
}
