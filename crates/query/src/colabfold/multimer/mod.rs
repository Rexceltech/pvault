//! Taxonomic/operon multimer pairing (`pair.a3m`) and in-memory POSIX USTAR `.tar.gz` archive builder.

mod clade_purity;
mod pairing;
mod pmi_decode;
pub(crate) use pmi_decode::{PairedDedupOutcome, UngappedChainArena};
mod tarball;

#[cfg(test)]
mod tests;

use super::{
    ChainQuery, ColabFoldChainPlan, MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_QUERY_RESIDUES,
    PairedMsaQuery, PairedMsaSlab, PairedMsaSynthesisOptions, SynthesizedPairedMsa,
};
use crate::reader::search::TransitiveClusterHit;
use pvault_core::search::QueryPssmProfile;
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;

pub use clade_purity::{
    CladeProjectionCache, MAX_DISCORDANT_OUTLIER_CLADE_SPECIES, MajorCladeAnchor,
    is_synthetic_or_vector_tax_id,
};
pub use pairing::{
    DEFAULT_OPERON_MAX_RANK_DELTA, MultimerChainTaxInput, MultimerPairingSummary,
    MultimerPairingWithTaxa, collect_paired_species_summary_and_taxa_from_hits,
    count_paired_species_and_operons_from_hits, extract_accession_numeric_id,
    resolve_operon_numeric_id,
};
pub use tarball::{TarArchiveEntry, build_colabfold_tar_gz};

/// Maximum number of disjoint operon-proximal paralog tuples extracted per species (`TaxId`).
const MAX_OPERON_TUPLES_PER_SPECIES: usize = 8;

/// Maximum number of candidate paralog tuples buffered per ambiguous multi-paralog species
/// (1 permutation-invariant primary tuple + up to 4 symmetrically allocated alternative tuples).
const MAX_CANDIDATE_TUPLES_PER_SPECIES: usize = 5;

/// Maximum number of runner-up candidates buffered per varying unique chain per species
/// (at most 3 distinct pre-decode candidates per chain: primary + 2 runner-ups).
const MAX_ALT_CANDIDATES_PER_CHAIN: usize = 2;

/// Maximum number of conserved anchor columns per chain used for inter-chain PMI scoring.
const MAX_ANCHOR_COLS_PER_CHAIN: usize = 16;

/// Minimum number of unambiguous/operon seed rows required to activate inter-chain PMI scoring.
/// Minimum paired seed rows required to train the inter-chain co-evolutionary PMI model (`B2`).
/// Below `64` rows, 400-cell amino-acid contingency tables are severely underdetermined and
/// `InterChainPmiModel` cleanly abstains.
const MIN_PMI_SEED_ROWS: usize = 64;

/// Synthesizes a taxonomic/operon-paired multimer alignment (`pair.a3m`) across $M \ge 2$ chains
/// by intersecting organism `TaxId`s in Section 4 (`MetadataIndex`) and selecting the winning
/// ortholog tuple per species *before* decoding any Section 5 rANS records.
pub(super) fn synthesize_paired_msa_impl<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &PairedMsaQuery<'_>,
    options: PairedMsaSynthesisOptions,
) -> anyhow::Result<SynthesizedPairedMsa> {
    synthesize_paired_msa_with_precomputed(reader, query, options, None, &[])
}

pub(crate) fn synthesize_paired_msa_with_precomputed<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &PairedMsaQuery<'_>,
    options: PairedMsaSynthesisOptions,
    precomputed_hits: Option<&[&[TransitiveClusterHit]]>,
    precomputed_pssms: &[Option<&QueryPssmProfile>],
) -> anyhow::Result<SynthesizedPairedMsa> {
    let chains = query.chains;
    if chains.len() < 2 {
        anyhow::bail!("Paired MSA synthesis requires at least 2 chains");
    }
    if chains.len() > MAX_COLABFOLD_CHAINS {
        anyhow::bail!(
            "Chain count ({}) exceeds maximum ({MAX_COLABFOLD_CHAINS})",
            chains.len()
        );
    }

    let total_len: usize = chains.iter().map(|c| c.residues.len()).sum();
    if total_len == 0 || total_len > MAX_COLABFOLD_QUERY_RESIDUES {
        anyhow::bail!(
            "Total multimer residue length ({total_len}) out of bounds (1..={MAX_COLABFOLD_QUERY_RESIDUES})"
        );
    }

    let chain_plan = ColabFoldChainPlan::from_chain_queries(chains);
    let cardinality_header = build_multimer_cardinality_header(chains);
    let chain_query_rows = build_multimer_padded_query_rows(chains, total_len);
    let chain_unpadded_queries: Vec<Vec<u8>> = chains
        .iter()
        .map(|c| c.residues.iter().map(|r| r.to_ascii_upper()).collect())
        .collect();
    let disjoint_query_ids = chain_plan.disjoint_q_ids();
    let chain_unique_seq_indices = chain_plan.chain_unique_seq_indices();

    let view = reader.index_view();
    let meta_index = reader.metadata();

    // Stage 1: Gather pre-decode candidates strictly once per unique sequence into flat 1D CSRs + PSSMs.
    let (unique_tax_csrs, owned_pssms) = pairing::build_unique_tax_csrs_and_pssms(
        reader,
        &view,
        meta_index,
        query,
        &chain_plan,
        precomputed_hits,
        precomputed_pssms,
    );
    let unique_pssm_refs: Vec<Option<&QueryPssmProfile>> = chain_plan
        .unique_rep_chain_indices()
        .iter()
        .enumerate()
        .map(|(u_idx, &rep_idx)| {
            precomputed_pssms
                .get(rep_idx)
                .copied()
                .flatten()
                .or_else(|| owned_pssms.get(u_idx).and_then(Option::as_ref))
        })
        .collect();

    // Stage 2: Intersect TaxIds across unique sequence groups via monotonic CSR cursors + sub-order LCA climb.
    let grouping = pairing::ChainGroupingPlan::from_chain_plan_with_queries(&chain_plan, chains);
    let (mut winning, mut ambiguous, _max_subset) = pairing::intersect_species_paralog_tuples(
        &unique_tax_csrs,
        meta_index,
        &grouping,
        query.strategy,
        options.pair_coverage,
    );

    // Prioritize higher chain coverage (`present_chains` desc), then mean_pct_id desc, then TaxId asc.
    // Enforce a single joint Stage-2 decode budget (`winning + ambiguous <= stage2_total_budget <= 65,536`):
    // under `Filtered`, grant `2x` pre-overlap/pre-dedup headroom capped at `MAX_COLABFOLD_NOFILTER_MSA_ROWS`
    // (matching unpaired `decode_budget`) while reserving `winning` seeds for `InterChainPmiModel`.
    let max_mode_rows = options.filter_mode.max_msa_rows() as usize;
    let cap = (query.max_paired_rows.get() as usize).min(max_mode_rows);
    let max_nofilter_rows = super::MAX_COLABFOLD_NOFILTER_MSA_ROWS as usize;
    let stage2_total_budget = match options.filter_mode {
        super::ColabFoldFilterMode::Filtered => cap.saturating_mul(2).min(max_nofilter_rows),
        super::ColabFoldFilterMode::NoFilter => cap.min(max_nofilter_rows),
    };
    sort_and_cap_stage2_species(&mut winning, &mut ambiguous, stage2_total_budget);

    if winning.is_empty() && ambiguous.is_empty() {
        let num_chains_u16 = u16::try_from(chains.len()).unwrap_or(0);
        return Ok(SynthesizedPairedMsa {
            cardinality_header,
            chain_query_rows,
            chain_unpadded_queries,
            disjoint_query_ids,
            chain_unique_seq_indices,
            slab: PairedMsaSlab::with_num_chains(num_chains_u16),
        });
    }

    // Stage 3: Fetch and align only the needed (unique_seq_idx, cluster_id) pairs and decode winning + PMI-disambiguated rows!
    let slab = pmi_decode::decode_winning_paired_rows(
        reader,
        &pmi_decode::PairedStage3DecodeSpec {
            chains,
            chain_plan: &chain_plan,
            unique_tax_csrs: &unique_tax_csrs,
            unique_pssms: &unique_pssm_refs,
            winning: &winning,
            ambiguous: &ambiguous,
            header_format: query.header_format,
            filter_mode: options.filter_mode,
            cap,
        },
    )?;

    Ok(SynthesizedPairedMsa {
        cardinality_header,
        chain_query_rows,
        chain_unpadded_queries,
        disjoint_query_ids,
        chain_unique_seq_indices,
        slab,
    })
}

fn sort_and_cap_stage2_species(
    winning: &mut pairing::WinningParalogSet,
    ambiguous: &mut pairing::AmbiguousSpeciesCsr,
    total_budget: usize,
) {
    winning.species.sort_unstable_by(|a, b| {
        b.present_chains
            .cmp(&a.present_chains)
            .then_with(|| b.mean_pct_id.cmp(&a.mean_pct_id))
            .then_with(|| a.tax_id.cmp(&b.tax_id))
            .then_with(|| a.tuple_idx.cmp(&b.tuple_idx))
    });
    ambiguous.species.sort_unstable_by(|a, b| {
        b.present_chains
            .cmp(&a.present_chains)
            .then_with(|| b.best_mean_pct_id.cmp(&a.best_mean_pct_id))
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    });
    if winning
        .species
        .len()
        .saturating_add(ambiguous.species.len())
        <= total_budget
    {
        return;
    }

    // Reserve up to `2 * MIN_PMI_SEED_ROWS` (128) unambiguous/operon `winning` species when the
    // budget permits so high-identity `ambiguous` species never starve `InterChainPmiModel` below
    // `MIN_PMI_SEED_ROWS` (64) on >65,536-species paralog-rich superfamilies.
    let pmi_seed_reserve_cap = MIN_PMI_SEED_ROWS.saturating_mul(2);
    let mut win_keep = if total_budget >= pmi_seed_reserve_cap {
        winning.species.len().min(pmi_seed_reserve_cap)
    } else {
        0
    };
    let mut amb_keep = 0usize;

    while win_keep.saturating_add(amb_keep) < total_budget {
        match (
            winning.species.get(win_keep),
            ambiguous.species.get(amb_keep),
        ) {
            (Some(w), Some(a)) => {
                let ord = w
                    .present_chains
                    .cmp(&a.present_chains)
                    .then_with(|| w.mean_pct_id.cmp(&a.best_mean_pct_id))
                    .then_with(|| a.tax_id.cmp(&w.tax_id));
                if ord.is_ge() {
                    win_keep += 1;
                } else {
                    amb_keep += 1;
                }
            }
            (Some(_), None) => {
                let rem = total_budget - win_keep - amb_keep;
                win_keep = winning.species.len().min(win_keep.saturating_add(rem));
                break;
            }
            (None, Some(_)) => {
                let rem = total_budget - win_keep - amb_keep;
                amb_keep = ambiguous.species.len().min(amb_keep.saturating_add(rem));
                break;
            }
            (None, None) => break,
        }
    }
    winning.species.truncate(win_keep);
    ambiguous.species.truncate(amb_keep);
}

#[inline]
pub(in crate::colabfold) fn write_u32_decimal_into(mut val: u32, out: &mut Vec<u8>) {
    if val == 0 {
        out.push(b'0');
        return;
    }
    let mut digits = [0u8; 10];
    let mut n = 0usize;
    while val > 0 {
        digits[n] = b'0' + u8::try_from(val % 10).unwrap_or(0);
        val /= 10;
        n += 1;
    }
    for i in (0..n).rev() {
        out.push(digits[i]);
    }
}

fn build_multimer_cardinality_header(chains: &[ChainQuery<'_>]) -> String {
    let lengths: Vec<String> = chains
        .iter()
        .map(|c| c.residues.len().to_string())
        .collect();
    let ones: Vec<&str> = chains.iter().map(|_| "1").collect();
    format!("#{}\t{}", lengths.join(","), ones.join(","))
}

fn build_multimer_padded_query_rows(
    chains: &[ChainQuery<'_>],
    total_len: usize,
) -> Vec<(String, Vec<u8>)> {
    let mut rows = Vec::with_capacity(chains.len());
    let mut prefix_pad = 0usize;
    for (idx, chain) in chains.iter().enumerate() {
        let len = chain.residues.len();
        let suffix_pad = total_len.saturating_sub(prefix_pad + len);
        let mut padded = Vec::with_capacity(total_len);
        padded.resize(prefix_pad, b'-');
        for &r in chain.residues {
            padded.push(r.to_ascii_upper());
        }
        padded.resize(total_len, b'-');
        debug_assert_eq!(padded.len(), prefix_pad + len + suffix_pad);
        let first_token = chain.header.split_whitespace().next().unwrap_or("");
        let hdr = if first_token.is_empty() {
            format!("{}", 101 + idx)
        } else {
            first_token.to_owned()
        };
        rows.push((hdr, padded));
        prefix_pad += len;
    }
    rows
}
