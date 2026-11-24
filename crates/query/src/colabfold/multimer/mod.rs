//! Taxonomic/operon multimer pairing (`pair.a3m`) and in-memory POSIX USTAR `.tar.gz` archive builder.

mod clade_purity;
mod pairing;
mod pmi_decode;
mod tarball;

#[cfg(test)]
mod tests;

use super::{
    ChainQuery, MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_MSA_ROWS, MAX_COLABFOLD_QUERY_RESIDUES,
    PairedMsaQuery, PairedMsaSlab, SynthesizedPairedMsa, resolve_disjoint_header_tokens,
};
use crate::reader::search::TransitiveClusterHit;
use pvault_core::search::QueryPssmProfile;
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;

pub use clade_purity::{
    ChainTaxonCladeProfile, CladeCountEntry, CladeProjectionCache, CrossChainDiscordanceMatrix,
    MAX_DISCORDANT_OUTLIER_CLADE_SPECIES, MAX_ISOLATED_OUTLIER_CLADE_SPECIES,
    MIN_CLADE_PROFILE_SPECIES, MajorCladeAnchor, OUTLIER_CLADE_FRACTION_INV,
    TAX_ID_OTHER_SEQUENCES_ROOT, TAX_ID_SYNTHETIC_CONSTRUCT, TAX_ID_UNIDENTIFIED,
    TaxonCladeSupport, is_scalar_synthetic_or_unidentified_tax_id, is_sub_order_lca_tax_id,
    is_synthetic_or_vector_tax_id,
};
pub use pairing::{
    MultimerChainTaxInput, MultimerPairingSummary, MultimerPairingWithTaxa,
    collect_paired_species_summary_and_taxa_from_hits, count_paired_species_and_operons_from_hits,
    extract_accession_numeric_id, resolve_operon_numeric_id,
};
pub use tarball::{TarArchiveEntry, build_colabfold_tar_gz};

/// Maximum number of disjoint operon-proximal paralog tuples extracted per species (`TaxId`).
const MAX_OPERON_TUPLES_PER_SPECIES: usize = 8;

/// Maximum number of candidate paralog tuples buffered per ambiguous multi-paralog species.
const MAX_CANDIDATE_TUPLES_PER_SPECIES: usize = 4;

/// Maximum number of conserved anchor columns per chain used for inter-chain PMI scoring.
const MAX_ANCHOR_COLS_PER_CHAIN: usize = 16;

/// Minimum number of unambiguous/operon seed rows required to activate inter-chain PMI scoring.
const MIN_PMI_SEED_ROWS: usize = 4;

/// Synthesizes a taxonomic/operon-paired multimer alignment (`pair.a3m`) across $M \ge 2$ chains
/// by intersecting organism `TaxId`s in Section 4 (`MetadataIndex`) and selecting the winning
/// ortholog tuple per species *before* decoding any Section 5 rANS records.
pub(super) fn synthesize_paired_msa_impl<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &PairedMsaQuery<'_>,
) -> anyhow::Result<SynthesizedPairedMsa> {
    synthesize_paired_msa_with_precomputed(reader, query, None, &[])
}

pub(crate) fn synthesize_paired_msa_with_precomputed<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &PairedMsaQuery<'_>,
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

    let cardinality_header = build_multimer_cardinality_header(chains);
    let chain_query_rows = build_multimer_padded_query_rows(chains, total_len);
    let chain_unpadded_queries: Vec<Vec<u8>> = chains
        .iter()
        .map(|c| c.residues.iter().map(|r| r.to_ascii_upper()).collect())
        .collect();
    let disjoint_query_ids =
        resolve_disjoint_header_tokens(chains.iter().map(|c| c.header), chains.len());

    let view = reader.index_view();
    let meta_index = reader.metadata();

    // Stage 1: Gather pre-decode candidates into a flat 1D CSR grouped by TaxId + per-chain PSSMs.
    let (per_chain_tax_csr, owned_pssms) = pairing::build_per_chain_tax_csrs_and_pssms(
        reader,
        &view,
        meta_index,
        query,
        precomputed_hits,
        precomputed_pssms,
    );
    let chain_pssm_refs: Vec<Option<&QueryPssmProfile>> = (0..chains.len())
        .map(|idx| {
            precomputed_pssms
                .get(idx)
                .copied()
                .flatten()
                .or_else(|| owned_pssms.get(idx).and_then(Option::as_ref))
        })
        .collect();

    // Stage 2: Intersect TaxIds present in all M chains via monotonic CSR cursors + sub-order LCA climb.
    let (mut winning, mut ambiguous, _max_subset) = pairing::intersect_species_paralog_tuples(
        &per_chain_tax_csr,
        meta_index,
        chains.len(),
        query.strategy,
    );

    // Sort winning species tuples by descending mean_pct_id, then ascending TaxId, then tuple_idx for determinism.
    winning.species.sort_unstable_by(|a, b| {
        b.mean_pct_id
            .cmp(&a.mean_pct_id)
            .then_with(|| a.tax_id.cmp(&b.tax_id))
            .then_with(|| a.tuple_idx.cmp(&b.tuple_idx))
    });
    ambiguous.species.sort_unstable_by(|a, b| {
        b.best_mean_pct_id
            .cmp(&a.best_mean_pct_id)
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    });
    let cap = query.max_paired_rows.get().min(MAX_COLABFOLD_MSA_ROWS) as usize;
    winning.species.truncate(cap);
    ambiguous.species.truncate(cap);

    if winning.is_empty() && ambiguous.is_empty() {
        let num_chains_u16 = u16::try_from(chains.len()).unwrap_or(0);
        return Ok(SynthesizedPairedMsa {
            cardinality_header,
            chain_query_rows,
            chain_unpadded_queries,
            disjoint_query_ids,
            slab: PairedMsaSlab::with_num_chains(num_chains_u16),
        });
    }

    // Stage 3: Fetch and align only the needed (chain_idx, cluster_id) pairs and decode winning + PMI-disambiguated rows!
    let slab = pmi_decode::decode_winning_paired_rows(
        reader,
        &pmi_decode::PairedStage3DecodeSpec {
            chains,
            per_chain_tax_csr: &per_chain_tax_csr,
            chain_pssms: &chain_pssm_refs,
            winning: &winning,
            ambiguous: &ambiguous,
            header_format: query.header_format,
            cap,
        },
    )?;

    Ok(SynthesizedPairedMsa {
        cardinality_header,
        chain_query_rows,
        chain_unpadded_queries,
        disjoint_query_ids,
        slab,
    })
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
