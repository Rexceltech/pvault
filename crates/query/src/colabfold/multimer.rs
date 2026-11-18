//! Taxonomic/operon multimer pairing (`pair.a3m`) and in-memory POSIX USTAR `.tar.gz` archive builder.

use super::{
    ChainQuery, DEFAULT_MAX_CLUSTERS, DirectPssmRealignSpec, MAX_COLABFOLD_CHAINS,
    MAX_COLABFOLD_MSA_ROWS, MAX_COLABFOLD_QUERY_RESIDUES, MAX_PAIRING_CHAINS, PairedMsaQuery,
    PairedMsaSlab, ParalogPairingStrategy, SynthesizedPairedMsa, build_cluster_expansion_pssm,
    clip_a3m_terminal_target_overhangs_in_place, compute_projected_indel_profile,
    front_load_diverse_projected_indices, realign_projected_member_if_beneficial,
    resolve_disjoint_header_tokens,
};
use crate::reader::search::{HomologSearchParams, TransitiveClusterHit, VaultSearchExt};
use crate::reader::{CentroidProfile, MsaHeaderFormat, TransitiveQueryContext, VaultReader};
use bytes::Bytes;
use flate2::Compression;
use flate2::write::GzEncoder;
use pvault_core::search::{
    CompositionBiasMode, QueryPssmProfile, ScoringMode, align_query_to_centroid,
    compute_local_composition_bias,
};
use pvault_core::types::{
    ClusterId, EmittedRowSpan, Percentage, RawClusterMeta, Residue, SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Maximum number of disjoint operon-proximal paralog tuples extracted per species (`TaxId`).
const MAX_OPERON_TUPLES_PER_SPECIES: usize = 8;

/// Maximum number of candidate paralog tuples buffered per ambiguous multi-paralog species.
const MAX_CANDIDATE_TUPLES_PER_SPECIES: usize = 4;

/// Maximum number of conserved anchor columns per chain used for inter-chain PMI scoring.
const MAX_ANCHOR_COLS_PER_CHAIN: usize = 16;

/// Minimum number of unambiguous/operon seed rows required to activate inter-chain PMI scoring.
const MIN_PMI_SEED_ROWS: usize = 4;

/// Candidate homolog metadata gathered before rANS decoding during multimer pairing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ChainTaxCandidate {
    seq_id: SeqId,
    cluster_id: ClusterId,
    pct_id: u8,
    has_operon_id: bool,
    acc_rank: u64,
}

#[inline]
fn decode_uniprot_mixed_radix_stem(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.len() == 10
        && bytes[0].is_ascii_alphabetic()
        && bytes[9].is_ascii_digit()
        && bytes.iter().all(u8::is_ascii_alphanumeric)
    {
        let mut val = u64::from(bytes[0].to_ascii_uppercase() - b'A');
        for &b in &bytes[1..9] {
            let d = match b {
                b'0'..=b'9' => u64::from(b - b'0'),
                b'A'..=b'Z' => u64::from(b - b'A' + 10),
                b'a'..=b'z' => u64::from(b - b'a' + 10),
                _ => return None,
            };
            val = val.checked_mul(36)?.checked_add(d)?;
        }
        let last_digit = u64::from(bytes[9] - b'0');
        return val.checked_mul(10)?.checked_add(last_digit);
    }

    if bytes.len() == 6
        && bytes[0].is_ascii_alphabetic()
        && bytes[5].is_ascii_digit()
        && bytes.iter().all(u8::is_ascii_alphanumeric)
    {
        let lead = u64::from(bytes[0].to_ascii_uppercase() - b'A');
        if bytes[1..6].iter().all(u8::is_ascii_digit) {
            let num = s[1..6].parse::<u64>().ok()?;
            return Some(lead * 100_000 + num);
        }
        let mut val = lead;
        for &b in &bytes[1..5] {
            let d = match b {
                b'0'..=b'9' => u64::from(b - b'0'),
                b'A'..=b'Z' => u64::from(b - b'A' + 10),
                b'a'..=b'z' => u64::from(b - b'a' + 10),
                _ => return None,
            };
            val = val.checked_mul(36)?.checked_add(d)?;
        }
        let last_digit = u64::from(bytes[5] - b'0');
        return val.checked_mul(10)?.checked_add(last_digit);
    }
    None
}

/// Extracts a chromosomal/operon serial integer from a raw protein accession (`MUL-2`).
///
/// 1. Strips `/start-end` domain coordinates and `.version` suffixes first.
/// 2. Strips `sp|<ACC>|<ID>` / `tr|<ACC>|<ID>` pipes and known database prefixes (`UniRef100_`,
///    `UniRef90_`, `UniRef50_`, `WP_`, `NP_`, `YP_`, `XP_`, `ZP_`, `AP_`, `UPI`) before stripping
///    `_SPECIES` mnemonics.
/// 3. Decodes 10-character and 6-character `UniProt` accession stems using **`UniProt` mixed-radix**
///    (`prefix_base36 * 10 + terminal_digit_base10`, or base-10 when the 5-char suffix of a 6-char
///    accession is purely numeric), guaranteeing exact $\Delta = 1$ across consecutive accessions
///    (`A0A023GPI8` $\to$ `A0A023GPI9` $\to$ `A0A023GPJ0` and `P12349` $\to$ `P12350`).
#[must_use]
pub fn extract_accession_numeric_id(accession: &str) -> Option<u64> {
    let mut s = accession.trim().split_ascii_whitespace().next()?;
    if s.is_empty() {
        return None;
    }

    if let Some((head, _)) = s.split_once('/') {
        s = head;
    }
    if let Some((head, ver)) = s.rsplit_once('.')
        && !ver.is_empty()
        && ver.bytes().all(|b| b.is_ascii_digit())
    {
        s = head;
    }

    if (s.len() > 3) && (s[..3].eq_ignore_ascii_case("sp|") || s[..3].eq_ignore_ascii_case("tr|")) {
        let rest = &s[3..];
        s = rest.split_once('|').map_or(rest, |(acc, _)| acc);
    } else if let Some((_, after_pipe)) = s.rsplit_once('|')
        && !after_pipe.is_empty()
    {
        s = after_pipe;
    }

    for prefix in [
        "UniRef100_",
        "UniRef90_",
        "UniRef50_",
        "WP_",
        "NP_",
        "YP_",
        "XP_",
        "ZP_",
        "AP_",
        "UPI",
    ] {
        if s.len() > prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
            s = &s[prefix.len()..];
            break;
        }
    }

    if let Some((head, tail)) = s.rsplit_once('_') {
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            return tail.parse::<u64>().ok();
        }
        if !head.is_empty() {
            s = head;
        }
    }

    if s.is_empty() {
        return None;
    }

    if s.bytes().all(|b| b.is_ascii_digit()) {
        return s.parse::<u64>().ok();
    }

    if let Some(uniprot_id) = decode_uniprot_mixed_radix_stem(s) {
        return Some(uniprot_id);
    }

    let bytes = s.as_bytes();
    let digit_start = bytes
        .iter()
        .rposition(|b| !b.is_ascii_digit())
        .map_or(0, |idx| idx + 1);
    let digit_slice = &s[digit_start..];
    if digit_slice.len() >= 3 {
        return digit_slice.parse::<u64>().ok();
    }
    None
}

/// Resolves the numeric operon proximity key for a sequence (`MUL-1`), prioritizing
/// [`extract_accession_numeric_id`] and falling back to `accession_rank` only when the
/// accession string contains no parseable serial number.
#[inline]
#[must_use]
pub fn resolve_operon_numeric_id(accession_rank: Option<u32>, accession: &str) -> Option<u64> {
    if let Some(serial) = extract_accession_numeric_id(accession) {
        return Some(serial);
    }
    accession_rank.map(u64::from)
}

/// Shared per-chain input descriptor consumed identically by pre-flight `audit_construct`
/// and `ColabFold` `synthesize_paired_msa` (`INV-WAVE3-MULTIMER-LCA-EULER-6`).
#[derive(Copy, Clone, Debug)]
pub struct MultimerChainTaxInput<'a> {
    pub header: &'a str,
    pub query_len: u16,
    pub hits: &'a [TransitiveClusterHit],
}

/// Summary of species-paired ortholog rows, operon-proximal tuples, and partial-subcomplex coverage.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MultimerPairingSummary {
    pub paired_species_count: usize,
    pub operon_pair_count: usize,
    pub max_subset_chains_paired: u8,
    pub total_chains: u8,
}

/// Deduplicated sub-order (`Family..=SpeciesSubgroup`) LCA candidate sorted by `tax_id`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct NarrowCladeLcaEntry {
    tax_id: TaxId,
    cand: ChainTaxCandidate,
}

/// Flat 1D CSR table mapping sorted `TaxId`s for a single polypeptide chain to contiguous
/// [`ChainTaxCandidate`] slices (`offsets[i]..offsets[i + 1]`), alongside sorted sub-order
/// [`NarrowCladeLcaEntry`] records and Stage-1 `ClusterId -> SequenceDelta` alignments.
struct ChainTaxCsr {
    tax_ids: Vec<TaxId>,
    offsets: Vec<u32>,
    candidates: Vec<ChainTaxCandidate>,
    lca_by_tax_id: Vec<NarrowCladeLcaEntry>,
    header_seed_species: Option<TaxId>,
    cluster_deltas: HashMap<ClusterId, SequenceDelta>,
}

impl ChainTaxCsr {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "candidate count per chain is bounded by cluster count * cluster size (<= u32::MAX)"
    )]
    fn from_pairs(
        mut pairs: Vec<(TaxId, ChainTaxCandidate)>,
        mut lca_entries: Vec<NarrowCladeLcaEntry>,
        header_seed_species: Option<TaxId>,
        cluster_deltas: HashMap<ClusterId, SequenceDelta>,
    ) -> Self {
        lca_entries.sort_unstable_by(|a, b| {
            a.tax_id
                .cmp(&b.tax_id)
                .then_with(|| b.cand.pct_id.cmp(&a.cand.pct_id))
                .then_with(|| a.cand.seq_id.cmp(&b.cand.seq_id))
        });
        lca_entries.dedup_by_key(|e| e.tax_id);

        if pairs.is_empty() {
            return Self {
                tax_ids: Vec::new(),
                offsets: vec![0],
                candidates: Vec::new(),
                lca_by_tax_id: lca_entries,
                header_seed_species,
                cluster_deltas,
            };
        }
        pairs.sort_by_key(|&(tid, _)| tid);
        let mut tax_ids = Vec::new();
        let mut offsets = Vec::new();
        let mut candidates = Vec::with_capacity(pairs.len());

        let mut cur_tax: Option<TaxId> = None;
        for (tid, cand) in pairs {
            if cur_tax != Some(tid) {
                offsets.push(candidates.len() as u32);
                tax_ids.push(tid);
                cur_tax = Some(tid);
            }
            candidates.push(cand);
        }
        offsets.push(candidates.len() as u32);
        Self {
            tax_ids,
            offsets,
            candidates,
            lca_by_tax_id: lca_entries,
            header_seed_species,
            cluster_deltas,
        }
    }

    #[inline]
    fn candidates_at(&self, tax_idx: usize) -> &[ChainTaxCandidate] {
        let start = self.offsets[tax_idx] as usize;
        let end = self.offsets[tax_idx + 1] as usize;
        &self.candidates[start..end]
    }

    #[inline]
    fn lookup_from(&self, tax_id: TaxId, cursor: &mut usize) -> Option<&[ChainTaxCandidate]> {
        while *cursor < self.tax_ids.len() && self.tax_ids[*cursor] < tax_id {
            *cursor += 1;
        }
        if *cursor < self.tax_ids.len() && self.tax_ids[*cursor] == tax_id {
            Some(self.candidates_at(*cursor))
        } else {
            None
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct WinningSpeciesMeta {
    tax_id: TaxId,
    mean_pct_id: u8,
    tuple_idx: u32,
}

/// Flat strided 1D arena holding the winning `M`-chain [`ChainTaxCandidate`] tuples across species.
struct WinningParalogSet {
    num_chains: usize,
    species: Vec<WinningSpeciesMeta>,
    candidates_arena: Vec<ChainTaxCandidate>,
}

impl WinningParalogSet {
    fn new(num_chains: usize) -> Self {
        Self {
            num_chains,
            species: Vec::new(),
            candidates_arena: Vec::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "species count is bounded by distinct TaxIds in the vault (<= u32::MAX)"
    )]
    fn push_tuple(&mut self, tax_id: TaxId, mean_pct_id: u8, tuple: &[ChainTaxCandidate]) {
        debug_assert_eq!(tuple.len(), self.num_chains);
        let tuple_idx = self.species.len() as u32;
        self.species.push(WinningSpeciesMeta {
            tax_id,
            mean_pct_id,
            tuple_idx,
        });
        self.candidates_arena.extend_from_slice(tuple);
    }

    #[inline]
    fn tuple_slice(&self, tuple_idx: u32) -> &[ChainTaxCandidate] {
        let start = (tuple_idx as usize) * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

#[derive(Copy, Clone, Debug)]
struct AmbiguousSpeciesMeta {
    tax_id: TaxId,
    best_mean_pct_id: u8,
    species_idx: u32,
}

/// Flat 1D CSR arena buffering up to [`MAX_CANDIDATE_TUPLES_PER_SPECIES`] candidate tuples per
/// ambiguous multi-paralog species for Stage-3 inter-chain PMI disambiguation (`INV-MULTIMER-FLAT-CSR-3`).
struct AmbiguousSpeciesCsr {
    num_chains: usize,
    species: Vec<AmbiguousSpeciesMeta>,
    tuple_offsets: Vec<u32>,
    tuple_mean_pct_ids: Vec<u8>,
    candidates_arena: Vec<ChainTaxCandidate>,
}

impl AmbiguousSpeciesCsr {
    fn new(num_chains: usize) -> Self {
        Self {
            num_chains,
            species: Vec::new(),
            tuple_offsets: vec![0],
            tuple_mean_pct_ids: Vec::new(),
            candidates_arena: Vec::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "species and candidate tuple counts are bounded by vault TaxIds (<= u32::MAX)"
    )]
    fn push_species_tuples(
        &mut self,
        tax_id: TaxId,
        tuples: &[([ChainTaxCandidate; MAX_PAIRING_CHAINS], u8)],
    ) {
        if tuples.is_empty() {
            return;
        }
        let species_idx = self.species.len() as u32;
        let best_mean_pct_id = tuples.iter().map(|&(_, pct)| pct).max().unwrap_or(0);
        self.species.push(AmbiguousSpeciesMeta {
            tax_id,
            best_mean_pct_id,
            species_idx,
        });
        for &(ref tup, mean_pct) in tuples {
            self.tuple_mean_pct_ids.push(mean_pct);
            self.candidates_arena
                .extend_from_slice(&tup[..self.num_chains]);
        }
        self.tuple_offsets
            .push(self.tuple_mean_pct_ids.len() as u32);
    }

    #[inline]
    fn tuple_range(&self, species_idx: u32) -> core::ops::Range<usize> {
        let s = self.tuple_offsets[species_idx as usize] as usize;
        let e = self.tuple_offsets[species_idx as usize + 1] as usize;
        s..e
    }

    #[inline]
    fn tuple_slice(&self, tuple_idx: usize) -> &[ChainTaxCandidate] {
        let start = tuple_idx * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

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
    let (per_chain_tax_csr, owned_pssms) = build_per_chain_tax_csrs_and_pssms(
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
    let (mut winning, mut ambiguous, _max_subset) = intersect_species_paralog_tuples(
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
    let slab = decode_winning_paired_rows(
        reader,
        &PairedStage3DecodeSpec {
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

fn build_per_chain_tax_csrs_and_pssms<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    meta_index: &pvault_storage::metadata::MetadataIndex,
    query: &PairedMsaQuery<'_>,
    precomputed_hits: Option<&[&[TransitiveClusterHit]]>,
    precomputed_pssms: &[Option<&QueryPssmProfile>],
) -> (Vec<ChainTaxCsr>, Vec<Option<QueryPssmProfile>>) {
    let mut per_chain_tax_csr = Vec::with_capacity(query.chains.len());
    let mut owned_pssms = Vec::with_capacity(query.chains.len());
    let max_clusters = usize::from(query.max_clusters_per_chain.get());

    for (idx, chain) in query.chains.iter().enumerate() {
        let owned_hits;
        let hits_slice: &[TransitiveClusterHit] =
            if let Some(existing) = precomputed_hits.and_then(|s| s.get(idx)).copied() {
                &existing[..existing.len().min(max_clusters)]
            } else {
                let mut searched = reader.search_homologous_clusters_with_params(
                    chain.residues,
                    &HomologSearchParams {
                        min_pct_id: query.min_centroid_pct_id.get(),
                        min_cov: 0,
                        max_e_value: None,
                        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        pass_mode: query.pass_mode,
                        candidate_seqs: None,
                        external_seed_centroids: &[],
                    },
                );
                searched.truncate(max_clusters);
                owned_hits = searched;
                owned_hits.as_slice()
            };
        let pssm_opt = if precomputed_pssms.get(idx).copied().flatten().is_some() {
            None
        } else {
            build_cluster_expansion_pssm(reader, chain.residues, hits_slice, &[])
        };
        owned_pssms.push(pssm_opt);

        let query_len = u16::try_from(chain.residues.len()).unwrap_or(u16::MAX);
        per_chain_tax_csr.push(build_chain_tax_csr_from_input(
            view,
            meta_index,
            MultimerChainTaxInput {
                header: chain.header,
                query_len,
                hits: hits_slice,
            },
            true,
        ));
    }
    (per_chain_tax_csr, owned_pssms)
}

#[inline]
fn parse_kv_u32_tax_token(tok: &str) -> Option<TaxId> {
    let rest = if tok.len() > 3 && tok[..3].eq_ignore_ascii_case("OX=") {
        &tok[3..]
    } else if tok.len() > 6 && tok[..6].eq_ignore_ascii_case("TaxID=") {
        &tok[6..]
    } else {
        return None;
    };
    let digits_end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if digits_end == 0 {
        return None;
    }
    rest[..digits_end].parse::<u32>().ok().and_then(TaxId::new)
}

fn extract_header_seed_species(
    header: &str,
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> Option<TaxId> {
    let clean = header.trim().trim_start_matches('>').trim_start();
    if clean.is_empty() {
        return None;
    }
    let mut raw_tid: Option<TaxId> = None;
    for tok in clean.split_whitespace() {
        if let Some(tid) = parse_kv_u32_tax_token(tok) {
            raw_tid = Some(tid);
            break;
        }
    }
    if raw_tid.is_none()
        && let Some(first_tok) = clean.split_whitespace().next()
    {
        let entry_tok = first_tok
            .rsplit_once('|')
            .map_or(first_tok, |(_, tail)| tail);
        raw_tid = pvault_storage::metadata::extract_uniprot_mnemonic_tax_id(entry_tok);
    }
    let tid = raw_tid?;
    if tid.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE {
        return None;
    }
    match pvtax {
        Some(tax) => tax.normalize_to_species(tid),
        None => Some(tid),
    }
}

#[inline]
fn is_sub_order_lca_tax_id(pvtax: &pvault_storage::taxonomy::TaxPvtaxView, raw_tid: TaxId) -> bool {
    use pvault_storage::taxonomy::TaxRankKind;

    if raw_tid.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE {
        return false;
    }
    let mut cur = Some(raw_tid);
    for _ in 0..16 {
        let Some(tid) = cur else {
            return false;
        };
        let Some(node) = pvtax.resolve_tax_id(tid) else {
            return false;
        };
        match node.rank {
            Some(r) if (r as u8) < (TaxRankKind::Family as u8) => return false,
            Some(r)
                if (r as u8) >= (TaxRankKind::Family as u8)
                    && (r as u8) <= (TaxRankKind::SpeciesSubgroup as u8) =>
            {
                return true;
            }
            Some(r)
                if (r as u8) >= (TaxRankKind::Species as u8)
                    && (r as u8) <= (TaxRankKind::Varietas as u8) =>
            {
                return false;
            }
            _ => {
                cur = node.parent_tax_id;
            }
        }
    }
    false
}

#[inline]
fn lookup_lca_ancestor_candidate<'a>(
    csr: &'a ChainTaxCsr,
    pvtax: &pvault_storage::taxonomy::TaxPvtaxView,
    species_tid: TaxId,
) -> Option<&'a [ChainTaxCandidate]> {
    use pvault_storage::taxonomy::TaxRankKind;

    if csr.lca_by_tax_id.is_empty()
        || species_tid.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
    {
        return None;
    }
    let mut cur = pvtax.resolve_tax_id(species_tid)?.parent_tax_id;
    for _ in 0..16 {
        let tid = cur?;
        let node = pvtax.resolve_tax_id(tid)?;
        if let Some(r) = node.rank
            && (r as u8) < (TaxRankKind::Family as u8)
        {
            return None;
        }
        if let Ok(idx) = csr.lca_by_tax_id.binary_search_by_key(&tid, |e| e.tax_id) {
            return Some(core::slice::from_ref(&csr.lca_by_tax_id[idx].cand));
        }
        if node.rank == Some(TaxRankKind::Family) {
            return None;
        }
        cur = node.parent_tax_id;
    }
    None
}

#[derive(Copy, Clone)]
enum ClassifiedMemberTaxon {
    Species(TaxId),
    NarrowCladeLca(TaxId),
    Excluded,
}

#[inline]
fn classify_member_taxon(
    meta_index: &pvault_storage::metadata::MetadataIndex,
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    seq_id: SeqId,
) -> ClassifiedMemberTaxon {
    let Some(tid) = meta_index.species_tax_id_for_seq(seq_id) else {
        return ClassifiedMemberTaxon::Excluded;
    };
    let Some(tax) = pvtax else {
        return ClassifiedMemberTaxon::Species(tid);
    };
    if tid.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE {
        return ClassifiedMemberTaxon::Species(tid);
    }
    if let Some(sp_tid) = tax.normalize_to_species(tid) {
        return ClassifiedMemberTaxon::Species(sp_tid);
    }
    if tax.resolve_node_idx(tid).is_none() {
        return ClassifiedMemberTaxon::Species(tid);
    }
    if is_sub_order_lca_tax_id(tax, tid) {
        ClassifiedMemberTaxon::NarrowCladeLca(tid)
    } else {
        ClassifiedMemberTaxon::Excluded
    }
}

fn resolve_hit_seed_credit_candidate(
    meta_index: &pvault_storage::metadata::MetadataIndex,
    meta: &RawClusterMeta,
    cluster_id: ClusterId,
    header_exact_sid: Option<SeqId>,
    hit_qid: u16,
    hit_qcov: u16,
) -> Option<ChainTaxCandidate> {
    if let Some(ex_sid) = header_exact_sid
        && meta.seq_id_range().contains(&ex_sid.get())
    {
        let raw_rank = meta_index.accession_rank(ex_sid);
        return Some(ChainTaxCandidate {
            seq_id: ex_sid,
            cluster_id,
            pct_id: 100,
            has_operon_id: raw_rank.is_some(),
            acc_rank: u64::from(raw_rank.unwrap_or(0)),
        });
    }
    if hit_qid >= 95
        && hit_qcov >= 80
        && let Some(cent_sid) = SeqId::new(meta.first_seq_id)
    {
        let raw_rank = meta_index.accession_rank(cent_sid);
        return Some(ChainTaxCandidate {
            seq_id: cent_sid,
            cluster_id,
            pct_id: u8::try_from(hit_qid.min(100)).unwrap_or(100),
            has_operon_id: raw_rank.is_some(),
            acc_rank: u64::from(raw_rank.unwrap_or(0)),
        });
    }
    None
}

#[derive(Default)]
struct CollectedTaxBuckets {
    pairs: Vec<(TaxId, ChainTaxCandidate)>,
    fallback_pairs: Vec<(TaxId, ChainTaxCandidate)>,
    lca_entries: Vec<NarrowCladeLcaEntry>,
    fallback_lca_entries: Vec<NarrowCladeLcaEntry>,
}

impl CollectedTaxBuckets {
    fn record(
        &mut self,
        taxon_kind: ClassifiedMemberTaxon,
        is_primary: bool,
        cand: ChainTaxCandidate,
    ) {
        match (taxon_kind, is_primary) {
            (ClassifiedMemberTaxon::Species(sp_tid), true) => self.pairs.push((sp_tid, cand)),
            (ClassifiedMemberTaxon::Species(sp_tid), false) => {
                self.fallback_pairs.push((sp_tid, cand));
            }
            (ClassifiedMemberTaxon::NarrowCladeLca(lca_tid), true) => {
                self.lca_entries.push(NarrowCladeLcaEntry {
                    tax_id: lca_tid,
                    cand,
                });
            }
            (ClassifiedMemberTaxon::NarrowCladeLca(lca_tid), false) => {
                self.fallback_lca_entries.push(NarrowCladeLcaEntry {
                    tax_id: lca_tid,
                    cand,
                });
            }
            (ClassifiedMemberTaxon::Excluded, _) => {}
        }
    }
}

fn build_chain_tax_csr_from_input(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    meta_index: &pvault_storage::metadata::MetadataIndex,
    input: MultimerChainTaxInput<'_>,
    include_deltas: bool,
) -> ChainTaxCsr {
    let pvtax = meta_index.taxonomy().map(std::sync::Arc::as_ref);
    let header_seed_species = (!input.hits.is_empty())
        .then(|| extract_header_seed_species(input.header, pvtax))
        .flatten();
    let mut cluster_deltas: HashMap<ClusterId, SequenceDelta> = if include_deltas {
        HashMap::with_capacity(input.hits.len())
    } else {
        HashMap::new()
    };
    let mut buckets = CollectedTaxBuckets::default();
    let header_exact_sid = super::lookup_header_accession_seq_id(meta_index, input.header);
    let mut seed_credit_cand: Option<ChainTaxCandidate> = None;

    for hit in input.hits {
        if include_deltas {
            cluster_deltas
                .entry(hit.cluster_id)
                .or_insert_with(|| hit.query_to_centroid.clone());
        }
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        let hit_qid = u16::from(hit.pct_id_to_query.max(hit.pct_id_aligned));
        let hit_qcov = u16::from(hit.cov_query.max(1));
        if seed_credit_cand.is_none() && header_seed_species.is_some() {
            seed_credit_cand = resolve_hit_seed_credit_candidate(
                meta_index,
                &meta,
                hit.cluster_id,
                header_exact_sid,
                hit_qid,
                hit_qcov,
            );
        }
        for raw_id in meta.seq_id_range() {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = view.seq_entry(seq_id) else {
                continue;
            };
            let (mem_id, mem_cov) = if raw_id == meta.first_seq_id {
                (100u16, 100u16)
            } else {
                (
                    u16::from(entry.pct_id_to_centroid),
                    u16::from(entry.cov_to_centroid),
                )
            };
            let composite_qid =
                u8::try_from(((hit_qid * mem_id) / 100).clamp(1, 100)).unwrap_or(100);
            let composite_qcov = u8::try_from(((hit_qcov * mem_cov) / 100).min(100)).unwrap_or(100);
            let aligned_domain_residues =
                ((u32::from(input.query_len) * u32::from(hit_qcov)) / 100 * u32::from(mem_cov))
                    / 100;
            let is_primary =
                composite_qcov >= 50 || (aligned_domain_residues >= 35 && composite_qid >= 35);
            let is_fallback = !is_primary && composite_qcov >= 25;
            if !is_primary && !is_fallback {
                continue;
            }
            let taxon_kind = classify_member_taxon(meta_index, pvtax, seq_id);
            if matches!(taxon_kind, ClassifiedMemberTaxon::Excluded) {
                continue;
            }
            let raw_rank = meta_index.accession_rank(seq_id);
            buckets.record(
                taxon_kind,
                is_primary,
                ChainTaxCandidate {
                    seq_id,
                    cluster_id: hit.cluster_id,
                    pct_id: composite_qid,
                    has_operon_id: raw_rank.is_some(),
                    acc_rank: u64::from(raw_rank.unwrap_or(0)),
                },
            );
        }
    }
    if buckets.pairs.len() + buckets.lca_entries.len() < 32 {
        buckets.pairs.extend(buckets.fallback_pairs);
        buckets.lca_entries.extend(buckets.fallback_lca_entries);
    }
    if let (Some(seed_tid), Some(seed_cand)) = (header_seed_species, seed_credit_cand)
        && !buckets.pairs.iter().any(|(tid, _)| *tid == seed_tid)
    {
        buckets.pairs.push((seed_tid, seed_cand));
    }
    ChainTaxCsr::from_pairs(
        buckets.pairs,
        buckets.lca_entries,
        header_seed_species,
        cluster_deltas,
    )
}

#[inline]
fn resolve_candidate_operon_id(
    meta_index: &pvault_storage::metadata::MetadataIndex,
    cand: ChainTaxCandidate,
) -> Option<u64> {
    let raw_rank = cand
        .has_operon_id
        .then(|| u32::try_from(cand.acc_rank).ok())
        .flatten();
    meta_index
        .get_accession(cand.seq_id)
        .ok()
        .and_then(|acc| resolve_operon_numeric_id(raw_rank, &acc))
}

#[inline]
fn resolve_optional_operon_rank(
    cand: ChainTaxCandidate,
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
) -> Option<u64> {
    match lazy_meta {
        Some(meta) => resolve_candidate_operon_id(meta, cand),
        None => cand.has_operon_id.then_some(cand.acc_rank),
    }
}

#[inline]
fn is_tuple_operon_proximal(tuple: &[ChainTaxCandidate]) -> bool {
    tuple.len() >= 2
        && tuple.windows(2).all(|w| {
            w[0].has_operon_id && w[1].has_operon_id && w[0].acc_rank.abs_diff(w[1].acc_rank) <= 10
        })
}

fn is_tuple_operon_proximal_for_strategy(
    tuple: &[ChainTaxCandidate],
    strategy: ParalogPairingStrategy,
    meta_index: &pvault_storage::metadata::MetadataIndex,
) -> bool {
    if matches!(strategy, ParalogPairingStrategy::OperonProximity { .. }) {
        return is_tuple_operon_proximal(tuple);
    }
    if tuple.len() < 2 {
        return false;
    }
    let mut prev = resolve_candidate_operon_id(meta_index, tuple[0]);
    for &cand in &tuple[1..] {
        let Some(p_rank) = prev else {
            return false;
        };
        let Some(c_rank) = resolve_candidate_operon_id(meta_index, cand) else {
            return false;
        };
        if p_rank.abs_diff(c_rank) > 10 {
            return false;
        }
        prev = Some(c_rank);
    }
    true
}

/// Computes [`MultimerPairingSummary`] directly from pre-searched per-chain
/// [`MultimerChainTaxInput`] slices in Section 4 (`MetadataIndex`) without touching Section 5
/// rANS blocks or allocating `.a3m` strings (`INV-AUDIT-FAST-PREFLIGHT-1`, `INV-WAVE3-MULTIMER-LCA-EULER-6`).
pub fn count_paired_species_and_operons_from_hits<S: VaultStorage>(
    reader: &VaultReader<S>,
    per_chain_inputs: &[MultimerChainTaxInput<'_>],
    strategy: ParalogPairingStrategy,
) -> MultimerPairingSummary {
    let num_chains = per_chain_inputs.len();
    let total_chains = u8::try_from(num_chains).unwrap_or(u8::MAX);
    if !(2..=MAX_PAIRING_CHAINS).contains(&num_chains) {
        return MultimerPairingSummary {
            total_chains,
            ..MultimerPairingSummary::default()
        };
    }
    let view = reader.index_view();
    let meta_index = reader.metadata();
    let mut per_chain_tax_csr = Vec::with_capacity(num_chains);
    for input in per_chain_inputs {
        let capped = &input.hits[..input
            .hits
            .len()
            .min(usize::from(DEFAULT_MAX_CLUSTERS.get()))];
        per_chain_tax_csr.push(build_chain_tax_csr_from_input(
            &view,
            meta_index,
            MultimerChainTaxInput {
                header: input.header,
                query_len: input.query_len,
                hits: capped,
            },
            false,
        ));
    }
    let (winning, ambiguous, max_subset_chains_paired) =
        intersect_species_paralog_tuples(&per_chain_tax_csr, meta_index, num_chains, strategy);
    let cap = MAX_COLABFOLD_MSA_ROWS as usize;
    let paired_species_count = (winning.species.len() + ambiguous.species.len()).min(cap);
    let mut operon_pair_count = 0usize;
    for sp in winning.species.iter().take(cap) {
        if is_tuple_operon_proximal_for_strategy(
            winning.tuple_slice(sp.tuple_idx),
            strategy,
            meta_index,
        ) {
            operon_pair_count += 1;
        }
    }
    let rem_cap = cap.saturating_sub(winning.species.len());
    for sp in ambiguous.species.iter().take(rem_cap) {
        let range = ambiguous.tuple_range(sp.species_idx);
        if range.into_iter().any(|t_idx| {
            is_tuple_operon_proximal_for_strategy(
                ambiguous.tuple_slice(t_idx),
                strategy,
                meta_index,
            )
        }) {
            operon_pair_count += 1;
        }
    }
    MultimerPairingSummary {
        paired_species_count,
        operon_pair_count,
        max_subset_chains_paired,
        total_chains,
    }
}

fn collect_candidate_species_union(per_chain_tax_csr: &[ChainTaxCsr]) -> Vec<TaxId> {
    let total_cap: usize = per_chain_tax_csr
        .iter()
        .map(|csr| csr.tax_ids.len() + usize::from(csr.header_seed_species.is_some()))
        .sum();
    let mut out = Vec::with_capacity(total_cap);
    for csr in per_chain_tax_csr {
        out.extend_from_slice(&csr.tax_ids);
        if let Some(seed) = csr.header_seed_species {
            out.push(seed);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn intersect_species_paralog_tuples(
    per_chain_tax_csr: &[ChainTaxCsr],
    meta_index: &pvault_storage::metadata::MetadataIndex,
    num_chains: usize,
    strategy: ParalogPairingStrategy,
) -> (WinningParalogSet, AmbiguousSpeciesCsr, u8) {
    let mut winning = WinningParalogSet::new(num_chains);
    let mut ambiguous = AmbiguousSpeciesCsr::new(num_chains);
    if per_chain_tax_csr.is_empty() || num_chains == 0 {
        return (winning, ambiguous, 0);
    }
    let pvtax = meta_index.taxonomy().map(std::sync::Arc::as_ref);
    let candidate_species = collect_candidate_species_union(per_chain_tax_csr);
    let mut cursors = [0usize; MAX_PAIRING_CHAINS];
    let mut chain_lists: [&[ChainTaxCandidate]; MAX_PAIRING_CHAINS] = [&[]; MAX_PAIRING_CHAINS];
    let mut resolved_vecs: Option<[Vec<ChainTaxCandidate>; MAX_PAIRING_CHAINS]> =
        matches!(strategy, ParalogPairingStrategy::OperonProximity { .. })
            .then(|| core::array::from_fn(|_| Vec::new()));
    let mut raw_max_subset = 0usize;

    for &tax_id in &candidate_species {
        let mut present_chains = 0usize;
        for (c_idx, csr) in per_chain_tax_csr.iter().enumerate().take(num_chains) {
            let found = csr
                .lookup_from(tax_id, &mut cursors[c_idx])
                .or_else(|| pvtax.and_then(|tax| lookup_lca_ancestor_candidate(csr, tax, tax_id)));
            if let Some(cands) = found {
                chain_lists[c_idx] = cands;
                present_chains += 1;
            } else if present_chains + (num_chains - 1 - c_idx) <= raw_max_subset {
                break;
            }
        }
        raw_max_subset = raw_max_subset.max(present_chains);
        if present_chains < num_chains {
            continue;
        }
        if let Some(vecs) = resolved_vecs.as_mut() {
            for c_idx in 0..num_chains {
                let src = chain_lists[c_idx];
                let dst = &mut vecs[c_idx];
                dst.clear();
                dst.reserve(src.len());
                for &cand in src {
                    let resolved = resolve_candidate_operon_id(meta_index, cand);
                    let (acc_rank, has_operon_id) = match resolved {
                        Some(r) => (r, true),
                        None => (cand.acc_rank, false),
                    };
                    dst.push(ChainTaxCandidate {
                        has_operon_id,
                        acc_rank,
                        ..cand
                    });
                }
            }
            let active_refs: [&[ChainTaxCandidate]; MAX_PAIRING_CHAINS] =
                core::array::from_fn(|i| vecs[i].as_slice());
            append_species_paralog_candidates(
                tax_id,
                &active_refs[..num_chains],
                strategy,
                None,
                &mut winning,
                &mut ambiguous,
            );
        } else {
            append_species_paralog_candidates(
                tax_id,
                &chain_lists[..num_chains],
                strategy,
                Some(meta_index),
                &mut winning,
                &mut ambiguous,
            );
        }
    }
    let max_subset = if raw_max_subset >= 2 {
        u8::try_from(raw_max_subset).unwrap_or(u8::MAX)
    } else {
        0
    };
    (winning, ambiguous, max_subset)
}

type CachedClusterMap = HashMap<(usize, ClusterId), (CentroidProfile, SequenceDelta, Bytes)>;

fn build_paired_cluster_cache<S: VaultStorage>(
    reader: &VaultReader<S>,
    chains: &[ChainQuery<'_>],
    per_chain_tax_csr: &[ChainTaxCsr],
    winning: &WinningParalogSet,
    ambiguous: &AmbiguousSpeciesCsr,
) -> anyhow::Result<CachedClusterMap> {
    let view = reader.index_view();
    let mut unique_keys: Vec<(usize, ClusterId)> = Vec::new();
    let mut seen_keys: HashSet<(usize, ClusterId)> = HashSet::new();

    for sp in &winning.species {
        let tuple = winning.tuple_slice(sp.tuple_idx);
        for (chain_idx, cand) in tuple.iter().enumerate() {
            let key = (chain_idx, cand.cluster_id);
            if seen_keys.insert(key) {
                unique_keys.push(key);
            }
        }
    }
    for sp in &ambiguous.species {
        for t_idx in ambiguous.tuple_range(sp.species_idx) {
            let tuple = ambiguous.tuple_slice(t_idx);
            for (chain_idx, cand) in tuple.iter().enumerate() {
                let key = (chain_idx, cand.cluster_id);
                if seen_keys.insert(key) {
                    unique_keys.push(key);
                }
            }
        }
    }

    unique_keys.sort_unstable_by_key(|&(chain_idx, cid)| (cid, chain_idx));

    let built_cache_entries = unique_keys
        .into_par_iter()
        .map(|(chain_idx, cluster_id)| {
            let meta = view
                .cluster_meta(cluster_id)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
            let profile = reader.unpack_centroid_profile(cluster_id)?;
            let q_to_c = per_chain_tax_csr
                .get(chain_idx)
                .and_then(|csr| csr.cluster_deltas.get(&cluster_id).cloned())
                .unwrap_or_else(|| {
                    align_query_to_centroid(chains[chain_idx].residues, &profile.residues)
                        .query_to_centroid
                });
            let block_bytes = if meta.member_count <= 1 {
                Bytes::new()
            } else {
                let extent = meta
                    .delta_extent()
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                reader.storage().fetch_extent(extent)?
            };
            Ok(((chain_idx, cluster_id), (profile, q_to_c, block_bytes)))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    Ok(built_cache_entries.into_iter().collect())
}

struct RowProjectionContext<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    chains: &'a [ChainQuery<'a>],
    chain_pssms: &'a [Option<&'a QueryPssmProfile>],
    chain_comp_biases: &'a [Vec<i8>],
    cluster_cache: &'a CachedClusterMap,
    header_format: MsaHeaderFormat,
}

struct TupleRowScratch {
    row_spans: Vec<EmittedRowSpan>,
    direct_a3m: Vec<u8>,
}

impl TupleRowScratch {
    fn with_chain_capacity(num_chains: usize, max_chain_len: usize) -> Self {
        Self {
            row_spans: Vec::with_capacity(num_chains),
            direct_a3m: Vec::with_capacity(max_chain_len + 32),
        }
    }
}

fn project_candidate_tuple_row_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    tax_id: TaxId,
    mean_pct_id: u8,
    tuple: &[ChainTaxCandidate],
    slab: &mut PairedMsaSlab,
    scratch: &mut TupleRowScratch,
) -> anyhow::Result<()> {
    scratch.row_spans.clear();
    let seq_start = slab.buf.len();

    for (chain_idx, cand) in tuple.iter().enumerate() {
        let meta: RawClusterMeta = ctx_meta(proj_ctx.view, cand.cluster_id)?;
        let (profile, q_to_c, block_bytes) = proj_ctx
            .cluster_cache
            .get(&(chain_idx, cand.cluster_id))
            .ok_or_else(|| anyhow::anyhow!("Missing cached cluster state"))?;

        let q_res = proj_ctx.chains[chain_idx].residues;
        let tctx = TransitiveQueryContext {
            cluster_id: cand.cluster_id,
            meta: &meta,
            profile,
            query: q_res,
            q_to_c,
            block_bytes,
        };
        let chain_seq_start = slab.buf.len();
        let (_, raw_row_span) = proj_ctx.reader.project_member_to_query_a3m_into(
            &tctx,
            cand.seq_id,
            None,
            &mut slab.buf,
        )?;
        let mut row_span = clip_a3m_terminal_target_overhangs_in_place(
            &mut slab.buf,
            chain_seq_start,
            q_res.len(),
            raw_row_span,
        );
        let seq_len_aa = proj_ctx
            .view
            .seq_entry(cand.seq_id)
            .map_or(0, |e| e.seq_len);

        if cand.seq_id.get() != meta.first_seq_id
            && let Some(pssm) = proj_ctx.chain_pssms.get(chain_idx).copied().flatten()
        {
            let trans_profile =
                compute_projected_indel_profile(q_res.len(), &slab.buf[chain_seq_start..]);
            let comp_bias = proj_ctx
                .chain_comp_biases
                .get(chain_idx)
                .map_or(&[][..], Vec::as_slice);
            let _ = realign_projected_member_if_beneficial(
                &DirectPssmRealignSpec {
                    reader: proj_ctx.reader,
                    tctx: &tctx,
                    pssm,
                    query_comp_bias: comp_bias,
                    domain_span_0based: None,
                    seq_id: cand.seq_id,
                    seq_len: seq_len_aa,
                },
                trans_profile,
                &mut slab.buf,
                chain_seq_start,
                &mut row_span,
                &mut scratch.direct_a3m,
            );
        }

        let rel_end = u32::try_from(slab.buf.len() - seq_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab row_chain_seq_end exceeds u32::MAX"))?;
        slab.row_chain_seq_ends.push(rel_end);
        slab.member_seq_ids.push(cand.seq_id);
        scratch.row_spans.push(row_span);
    }
    let seq_len = slab.buf.len() - seq_start;

    let header_start = slab.buf.len();
    write_paired_row_header_into(proj_ctx, tax_id, tuple, &scratch.row_spans, &mut slab.buf);
    let header_len = slab.buf.len() - header_start;

    slab.push_checked_span(
        tax_id,
        Percentage::new(mean_pct_id).unwrap_or(Percentage::FULL),
        header_start,
        header_len,
        seq_start,
        seq_len,
    )
}

fn write_paired_row_header_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    tax_id: TaxId,
    tuple: &[ChainTaxCandidate],
    row_spans: &[EmittedRowSpan],
    out_buf: &mut Vec<u8>,
) {
    for (idx, cand) in tuple.iter().enumerate() {
        if idx > 0 {
            out_buf.push(b'\t');
        }
        let seq_len_aa = proj_ctx
            .view
            .seq_entry(cand.seq_id)
            .map_or(0, |e| e.seq_len);
        let tok_start = out_buf.len();
        crate::reader::export::write_member_a3m_header_with_span_into(
            proj_ctx.reader,
            cand.seq_id,
            seq_len_aa,
            row_spans[idx],
            proj_ctx.header_format,
            out_buf,
        );
        if let Some(ws_pos) = out_buf[tok_start..]
            .iter()
            .position(u8::is_ascii_whitespace)
        {
            out_buf.truncate(tok_start + ws_pos);
        }
    }
    out_buf.extend_from_slice(b"\tTaxID=");
    write_u32_decimal_into(tax_id.get(), out_buf);
}

#[inline]
fn ctx_meta(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
) -> anyhow::Result<RawClusterMeta> {
    view.cluster_meta(cluster_id)
        .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))
}

#[inline]
pub(super) fn write_u32_decimal_into(mut val: u32, out: &mut Vec<u8>) {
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

struct PairedStage3DecodeSpec<'a> {
    chains: &'a [ChainQuery<'a>],
    per_chain_tax_csr: &'a [ChainTaxCsr],
    chain_pssms: &'a [Option<&'a QueryPssmProfile>],
    winning: &'a WinningParalogSet,
    ambiguous: &'a AmbiguousSpeciesCsr,
    header_format: MsaHeaderFormat,
    cap: usize,
}

fn decode_winning_paired_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    spec: &PairedStage3DecodeSpec<'_>,
) -> anyhow::Result<PairedMsaSlab> {
    let chains = spec.chains;
    let winning = spec.winning;
    let ambiguous = spec.ambiguous;
    let num_chains = u16::try_from(chains.len())
        .map_err(|_| anyhow::anyhow!("Chain count {} exceeds u16::MAX", chains.len()))?;
    if winning.is_empty() && ambiguous.is_empty() {
        return Ok(PairedMsaSlab::with_num_chains(num_chains));
    }
    let view = reader.index_view();
    let cluster_cache =
        build_paired_cluster_cache(reader, chains, spec.per_chain_tax_csr, winning, ambiguous)?;
    let chain_comp_biases: Vec<Vec<i8>> = chains
        .iter()
        .map(|c| {
            let mut bias = Vec::new();
            compute_local_composition_bias(c.residues, &mut bias);
            bias
        })
        .collect();
    let proj_ctx = RowProjectionContext {
        reader,
        view: &view,
        chains,
        chain_pssms: spec.chain_pssms,
        chain_comp_biases: &chain_comp_biases,
        cluster_cache: &cluster_cache,
        header_format: spec.header_format,
    };

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .multimer_decode_min_grain
        .get()
        .get()
        .max(1);
    let max_chain_len = chains.iter().map(|c| c.residues.len()).max().unwrap_or(0);
    let total_q_len: usize = chains.iter().map(|c| c.residues.len()).sum();

    let win_chunks =
        decode_winning_species_chunks(&proj_ctx, winning, num_chains, min_grain, max_chain_len)?;
    let mut slab = PairedMsaSlab::with_num_chains(num_chains);
    for c in &win_chunks {
        slab.extend_from_slab(c)?;
    }

    if !ambiguous.is_empty() {
        let pmi_model = (slab.len() >= MIN_PMI_SEED_ROWS)
            .then(|| InterChainPmiModel::from_seed_slab(chains, &slab));
        let amb_chunks = decode_ambiguous_species_chunks(
            &proj_ctx,
            ambiguous,
            pmi_model.as_ref(),
            num_chains,
            min_grain,
            max_chain_len,
        )?;
        for c in &amb_chunks {
            slab.extend_from_slab(c)?;
        }
    }

    finalize_paired_slab_order_and_cap(&mut slab, total_q_len, spec.cap);
    Ok(slab)
}

fn decode_winning_species_chunks<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    winning: &WinningParalogSet,
    num_chains: u16,
    min_grain: usize,
    max_chain_len: usize,
) -> anyhow::Result<Vec<PairedMsaSlab>> {
    let n_chains = usize::from(num_chains);
    winning
        .species
        .par_chunks(min_grain)
        .map(|chunk| {
            let mut chunk_slab = PairedMsaSlab::with_num_chains(num_chains);
            chunk_slab.rows.reserve(chunk.len());
            chunk_slab.member_seq_ids.reserve(chunk.len() * n_chains);
            chunk_slab
                .row_chain_seq_ends
                .reserve(chunk.len() * n_chains);
            let mut row_scratch = TupleRowScratch::with_chain_capacity(n_chains, max_chain_len);
            for sp in chunk {
                let tuple = winning.tuple_slice(sp.tuple_idx);
                project_candidate_tuple_row_into(
                    proj_ctx,
                    sp.tax_id,
                    sp.mean_pct_id,
                    tuple,
                    &mut chunk_slab,
                    &mut row_scratch,
                )?;
            }
            Ok(chunk_slab)
        })
        .collect()
}

fn decode_ambiguous_species_chunks<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    ambiguous: &AmbiguousSpeciesCsr,
    pmi_model: Option<&InterChainPmiModel>,
    num_chains: u16,
    min_grain: usize,
    max_chain_len: usize,
) -> anyhow::Result<Vec<PairedMsaSlab>> {
    let n_chains = usize::from(num_chains);
    ambiguous
        .species
        .par_chunks(min_grain)
        .map(|chunk| {
            let mut chunk_slab = PairedMsaSlab::with_num_chains(num_chains);
            chunk_slab.rows.reserve(chunk.len());
            chunk_slab.member_seq_ids.reserve(chunk.len() * n_chains);
            chunk_slab
                .row_chain_seq_ends
                .reserve(chunk.len() * n_chains);
            let mut row_scratch = TupleRowScratch::with_chain_capacity(n_chains, max_chain_len);
            for sp in chunk {
                resolve_ambiguous_species_row_into(
                    proj_ctx,
                    ambiguous,
                    sp,
                    pmi_model,
                    &mut chunk_slab,
                    &mut row_scratch,
                )?;
            }
            Ok(chunk_slab)
        })
        .collect()
}

fn finalize_paired_slab_order_and_cap(slab: &mut PairedMsaSlab, total_q_len: usize, cap: usize) {
    let n = slab.rows.len();
    let stride = usize::from(slab.num_chains);
    if n <= 1 {
        if n > cap {
            slab.rows.truncate(cap);
            slab.member_seq_ids.truncate(cap * stride);
            slab.row_chain_seq_ends.truncate(cap * stride);
        }
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&ia, &ib| {
        let a = &slab.rows[ia];
        let b = &slab.rows[ib];
        b.mean_pct_id
            .get()
            .cmp(&a.mean_pct_id.get())
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    });
    order.truncate(cap);
    let ordered = front_load_diverse_projected_indices(total_q_len, |idx| slab.row_seq(idx), order);
    let mut sorted_rows = Vec::with_capacity(ordered.len());
    let mut sorted_ids = Vec::with_capacity(ordered.len() * stride);
    let mut sorted_ends = Vec::with_capacity(ordered.len() * stride);
    for idx in ordered {
        sorted_rows.push(slab.rows[idx]);
        let start = idx * stride;
        sorted_ids.extend_from_slice(&slab.member_seq_ids[start..start + stride]);
        sorted_ends.extend_from_slice(&slab.row_chain_seq_ends[start..start + stride]);
    }
    slab.rows = sorted_rows;
    slab.member_seq_ids = sorted_ids;
    slab.row_chain_seq_ends = sorted_ends;
}

fn resolve_ambiguous_species_row_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    ambiguous: &AmbiguousSpeciesCsr,
    sp: &AmbiguousSpeciesMeta,
    pmi_model: Option<&InterChainPmiModel>,
    out_slab: &mut PairedMsaSlab,
    row_scratch: &mut TupleRowScratch,
) -> anyhow::Result<()> {
    let t_range = ambiguous.tuple_range(sp.species_idx);
    if pmi_model.is_none() || t_range.len() <= 1 {
        let first_t = t_range.start;
        let tuple = ambiguous.tuple_slice(first_t);
        let mean_pct = ambiguous.tuple_mean_pct_ids[first_t];
        return project_candidate_tuple_row_into(
            proj_ctx,
            sp.tax_id,
            mean_pct,
            tuple,
            out_slab,
            row_scratch,
        );
    }

    let model = pmi_model.unwrap_or_else(|| unreachable!());
    let total_q_len: usize = proj_ctx.chains.iter().map(|c| c.residues.len()).sum();
    let mut best_ord_tuple: Option<(f32, usize)> = None;
    let mut cand_slab = PairedMsaSlab::with_num_chains(out_slab.num_chains);
    let mut ref_cols = Vec::with_capacity(total_q_len);

    for (ord, t_idx) in t_range.enumerate() {
        let tuple = ambiguous.tuple_slice(t_idx);
        let mean_pct = ambiguous.tuple_mean_pct_ids[t_idx];
        let row_idx = cand_slab.len();
        project_candidate_tuple_row_into(
            proj_ctx,
            sp.tax_id,
            mean_pct,
            tuple,
            &mut cand_slab,
            row_scratch,
        )?;
        extract_reference_column_residues(cand_slab.row_seq(row_idx), total_q_len, &mut ref_cols);
        let pmi_score = model.score_concatenated_row(&ref_cols);
        // Combine mean sequence identity with inter-chain co-evolutionary PMI score; small ordinal tie-breaker favors BestIdentity tuple 0.
        #[expect(clippy::cast_precision_loss, reason = "ord <= 4 fits in f32")]
        let combined = f32::from(mean_pct) + pmi_score * 8.0 - (ord as f32) * 1e-4;
        if best_ord_tuple.is_none_or(|(best_s, _)| combined > best_s) {
            best_ord_tuple = Some((combined, row_idx));
        }
    }

    let (_, best_idx) =
        best_ord_tuple.ok_or_else(|| anyhow::anyhow!("Empty ambiguous candidate tuple range"))?;
    let best_span = cand_slab.rows[best_idx];
    let hdr = cand_slab.row_header(best_idx).as_bytes();
    let seq = cand_slab.row_seq(best_idx);
    let seq_start = out_slab.buf.len();
    out_slab.buf.extend_from_slice(seq);
    let hdr_start = out_slab.buf.len();
    out_slab.buf.extend_from_slice(hdr);
    out_slab
        .member_seq_ids
        .extend_from_slice(cand_slab.row_member_seq_ids(best_idx));
    out_slab
        .row_chain_seq_ends
        .extend_from_slice(cand_slab.row_chain_seq_ends_slice(best_idx));
    out_slab.push_checked_span(
        best_span.tax_id,
        best_span.mean_pct_id,
        hdr_start,
        hdr.len(),
        seq_start,
        seq.len(),
    )
}

fn extract_reference_column_residues(a3m_ascii: &[u8], total_q_len: usize, out: &mut Vec<u8>) {
    out.clear();
    for &b in a3m_ascii {
        if !b.is_ascii_lowercase() {
            let up = b.to_ascii_uppercase();
            let aa = Residue::from_ascii(up).map_or(u8::MAX, Residue::as_u8);
            let idx = if aa < 20 { aa } else { u8::MAX };
            out.push(idx);
            if out.len() == total_q_len {
                break;
            }
        }
    }
    while out.len() < total_q_len {
        out.push(u8::MAX);
    }
}

/// Lightweight inter-chain co-evolutionary Pointwise Mutual Information (`PMI` + `APC`) model
/// trained on unambiguous/operon seed rows across conserved anchor columns (`INV-MULTIMER-FLAT-CSR-3`).
struct InterChainPmiModel {
    /// Global column indices (`0..total_q_len`) of selected anchor positions per chain.
    chain_anchor_cols: Vec<Vec<usize>>,
    /// Adjacent chain pair `(m, m + 1)` anchor-pair APC-corrected PMI weights and marginal log-odds tables.
    pair_blocks: Vec<AdjacentChainPmiBlock>,
}

struct AdjacentChainPmiBlock {
    cols_left: Vec<usize>,
    cols_right: Vec<usize>,
    /// Flat `cols_left.len() * cols_right.len() * 400` log-odds PMI matrix indexed by `((i * n_r + j) * 20 + a) * 20 + b`.
    pmi_lut: Vec<f32>,
    /// APC-corrected pair coupling weight `MI_APC(i, j)` per `(i, j)` anchor pair.
    pair_weights: Vec<f32>,
}

impl InterChainPmiModel {
    fn from_seed_slab(chains: &[ChainQuery<'_>], seed_slab: &PairedMsaSlab) -> Self {
        let total_q_len: usize = chains.iter().map(|c| c.residues.len()).sum();
        let n_rows = seed_slab.len();
        let mut matrix = Vec::with_capacity(n_rows * total_q_len);
        let mut row_buf = Vec::with_capacity(total_q_len);
        for idx in 0..n_rows {
            extract_reference_column_residues(seed_slab.row_seq(idx), total_q_len, &mut row_buf);
            matrix.extend_from_slice(&row_buf);
        }

        let mut chain_anchor_cols = Vec::with_capacity(chains.len());
        let mut col_offset = 0usize;
        for chain in chains {
            let c_len = chain.residues.len();
            let anchors =
                select_chain_anchor_columns(&matrix, n_rows, total_q_len, col_offset, c_len);
            chain_anchor_cols.push(anchors);
            col_offset += c_len;
        }

        let mut pair_blocks = Vec::with_capacity(chains.len().saturating_sub(1));
        for m in 0..chains.len().saturating_sub(1) {
            pair_blocks.push(Self::build_adjacent_block(
                &matrix,
                n_rows,
                total_q_len,
                &chain_anchor_cols[m],
                &chain_anchor_cols[m + 1],
            ));
        }

        Self {
            chain_anchor_cols,
            pair_blocks,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Anchor counts <= 16 and row counts <= 16,384 fit in f32"
    )]
    fn build_adjacent_block(
        matrix: &[u8],
        n_rows: usize,
        stride: usize,
        cols_left: &[usize],
        cols_right: &[usize],
    ) -> AdjacentChainPmiBlock {
        let n_l = cols_left.len();
        let n_r = cols_right.len();
        let n_pairs = n_l * n_r;
        let mut pmi_lut = vec![0.0f32; n_pairs * 400];
        let mut raw_mi = vec![0.0f32; n_pairs];

        for (i, &col_l) in cols_left.iter().enumerate() {
            for (j, &col_r) in cols_right.iter().enumerate() {
                let pair_idx = i * n_r + j;
                let lut_base = pair_idx * 400;
                let mut counts_l = [0u16; 20];
                let mut counts_r = [0u16; 20];
                let mut joint = [0u16; 400];
                let mut valid_n = 0u32;

                for r in 0..n_rows {
                    let row_slice = &matrix[r * stride..(r + 1) * stride];
                    let a = row_slice[col_l] as usize;
                    let b = row_slice[col_r] as usize;
                    if a < 20 && b < 20 {
                        counts_l[a] = counts_l[a].saturating_add(1);
                        counts_r[b] = counts_r[b].saturating_add(1);
                        joint[a * 20 + b] = joint[a * 20 + b].saturating_add(1);
                        valid_n += 1;
                    }
                }
                if valid_n < 4 {
                    continue;
                }
                let denom = (valid_n as f32) + 4.0;
                let mut mi_sum = 0.0f32;
                for a in 0..20 {
                    let p_a = (f32::from(counts_l[a]) + 0.2) / denom;
                    for b in 0..20 {
                        let p_b = (f32::from(counts_r[b]) + 0.2) / denom;
                        let p_ab = (f32::from(joint[a * 20 + b]) + 0.01) / denom;
                        let pmi = (p_ab / (p_a * p_b)).log2().clamp(-2.0, 2.0);
                        pmi_lut[lut_base + a * 20 + b] = pmi;
                        if joint[a * 20 + b] > 0 {
                            mi_sum += p_ab * pmi;
                        }
                    }
                }
                raw_mi[pair_idx] = mi_sum.max(0.0);
            }
        }

        // Average Product Correction (Dunn et al., 2008): MI_APC(i, j) = MI(i, j) - (MI(i, .) * MI(., j)) / MI(., .)
        let mut mean_l = vec![0.0f32; n_l];
        let mut mean_r = vec![0.0f32; n_r];
        let mut total_mi = 0.0f32;
        for i in 0..n_l {
            for j in 0..n_r {
                let v = raw_mi[i * n_r + j];
                mean_l[i] += v;
                mean_r[j] += v;
                total_mi += v;
            }
        }
        if n_r > 0 {
            for v in &mut mean_l {
                *v /= n_r as f32;
            }
        }
        if n_l > 0 {
            for v in &mut mean_r {
                *v /= n_l as f32;
            }
        }
        let global_mean = if n_pairs > 0 {
            total_mi / (n_pairs as f32)
        } else {
            0.0
        };

        let mut pair_weights = vec![0.0f32; n_pairs];
        for (i, &ml) in mean_l.iter().enumerate() {
            for (j, &mr) in mean_r.iter().enumerate() {
                let idx = i * n_r + j;
                let apc = if global_mean > 1e-6 {
                    (ml * mr) / global_mean
                } else {
                    0.0
                };
                pair_weights[idx] = (raw_mi[idx] - apc).max(0.05);
            }
        }

        AdjacentChainPmiBlock {
            cols_left: cols_left.to_vec(),
            cols_right: cols_right.to_vec(),
            pmi_lut,
            pair_weights,
        }
    }

    fn score_concatenated_row(&self, ref_cols: &[u8]) -> f32 {
        let _ = &self.chain_anchor_cols;
        let mut total_score = 0.0f32;
        let mut total_weight = 0.0f32;
        for block in &self.pair_blocks {
            let n_r = block.cols_right.len();
            for (i, &col_l) in block.cols_left.iter().enumerate() {
                let a = ref_cols.get(col_l).copied().unwrap_or(u8::MAX) as usize;
                if a >= 20 {
                    continue;
                }
                for (j, &col_r) in block.cols_right.iter().enumerate() {
                    let b = ref_cols.get(col_r).copied().unwrap_or(u8::MAX) as usize;
                    if b >= 20 {
                        continue;
                    }
                    let pair_idx = i * n_r + j;
                    let w = block.pair_weights[pair_idx];
                    let pmi = block.pmi_lut[pair_idx * 400 + a * 20 + b];
                    total_score += w * pmi;
                    total_weight += w;
                }
            }
        }
        if total_weight > 0.0 {
            total_score / total_weight
        } else {
            0.0
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Row count <= 16,384 fits in f32"
)]
fn select_chain_anchor_columns(
    matrix: &[u8],
    n_rows: usize,
    stride: usize,
    col_offset: usize,
    chain_len: usize,
) -> Vec<usize> {
    if chain_len == 0 || n_rows == 0 {
        return Vec::new();
    }
    let mut scored_cols: Vec<(f32, usize)> = Vec::with_capacity(chain_len);
    let inv_rows = 1.0 / (n_rows as f32);

    for rel_col in 0..chain_len {
        let abs_col = col_offset + rel_col;
        let mut counts = [0u16; 20];
        let mut non_gap = 0u32;
        for r in 0..n_rows {
            let aa = matrix[r * stride + abs_col] as usize;
            if aa < 20 {
                counts[aa] = counts[aa].saturating_add(1);
                non_gap += 1;
            }
        }
        let occ = (non_gap as f32) * inv_rows;
        if occ < 0.5 {
            continue;
        }
        // Prefer high-occupancy columns with moderate sequence entropy (informative for co-evolution).
        let mut distinct = 0u32;
        for &c in &counts {
            distinct += u32::from(c > 0);
        }
        let diversity_bonus = if (2..=12).contains(&distinct) {
            1.0
        } else {
            0.5
        };
        scored_cols.push((occ * diversity_bonus, abs_col));
    }

    scored_cols.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scored_cols.truncate(MAX_ANCHOR_COLS_PER_CHAIN);
    let mut cols: Vec<usize> = scored_cols.into_iter().map(|(_, c)| c).collect();
    cols.sort_unstable();
    cols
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

fn append_species_paralog_candidates(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    strategy: ParalogPairingStrategy,
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
    winning: &mut WinningParalogSet,
    ambiguous: &mut AmbiguousSpeciesCsr,
) {
    let Some(&first_list) = chain_lists.first() else {
        return;
    };
    let Some(&first_seed) = first_list.first() else {
        return;
    };
    if chain_lists.iter().any(|l| l.is_empty()) {
        return;
    }
    let num_chains = chain_lists.len();

    if let ParalogPairingStrategy::OperonProximity { max_rank_delta } = strategy {
        let extracted = extract_disjoint_operon_tuples(
            tax_id,
            chain_lists,
            max_rank_delta.get(),
            first_seed,
            winning,
        );
        if extracted > 0 {
            return;
        }
        // Fallback when a species has 0 operon-proximal pairs (e.g., eukaryotes).
    }

    let cand_tuples = enumerate_candidate_paralog_tuples(chain_lists, first_seed, lazy_meta);
    match cand_tuples.as_slice() {
        [] => {}
        [(only_tup, mean_pct)] => {
            winning.push_tuple(tax_id, *mean_pct, &only_tup[..num_chains]);
        }
        many => {
            ambiguous.push_species_tuples(tax_id, many);
        }
    }
}

fn extract_disjoint_operon_tuples(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    max_delta: u32,
    first_seed: ChainTaxCandidate,
    winning: &mut WinningParalogSet,
) -> usize {
    let max_delta_u64 = u64::from(max_delta);
    let num_chains = chain_lists.len();
    let n_chains_u32 = u32::try_from(num_chains).unwrap_or(1).max(1);
    let mut candidates: Vec<(u64, u32, [ChainTaxCandidate; MAX_PAIRING_CHAINS])> = Vec::new();
    let mut current = [first_seed; MAX_PAIRING_CHAINS];

    for &seed in chain_lists[0] {
        if !seed.has_operon_id {
            continue;
        }
        current[0] = seed;
        let mut total_rank_span = 0u64;
        let mut sum_pct = u32::from(seed.pct_id);
        let mut prev_rank = seed.acc_rank;
        let mut valid = true;

        for (chain_idx, &next_list) in chain_lists[1..].iter().enumerate() {
            let next_cand = next_list
                .iter()
                .copied()
                .filter(|c| {
                    !current[..=chain_idx]
                        .iter()
                        .any(|assigned| assigned.seq_id == c.seq_id)
                })
                .filter(|c| c.has_operon_id && c.acc_rank.abs_diff(prev_rank) <= max_delta_u64)
                .min_by(|a, b| {
                    a.acc_rank
                        .abs_diff(prev_rank)
                        .cmp(&b.acc_rank.abs_diff(prev_rank))
                        .then_with(|| b.pct_id.cmp(&a.pct_id))
                        .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
                });
            if let Some(c) = next_cand {
                total_rank_span = total_rank_span.saturating_add(c.acc_rank.abs_diff(prev_rank));
                sum_pct += u32::from(c.pct_id);
                prev_rank = c.acc_rank;
                current[chain_idx + 1] = c;
            } else {
                valid = false;
                break;
            }
        }

        if valid {
            candidates.push((total_rank_span, sum_pct, current));
        }
    }

    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2[0].seq_id.get().cmp(&b.2[0].seq_id.get()))
    });

    let mut used_seq_ids: Vec<SeqId> =
        Vec::with_capacity(MAX_OPERON_TUPLES_PER_SPECIES * num_chains);
    let mut emitted = 0usize;
    for (_, sum_pct, tup) in candidates {
        let active = &tup[..num_chains];
        if active.iter().any(|c| used_seq_ids.contains(&c.seq_id)) {
            continue;
        }
        used_seq_ids.extend(active.iter().map(|c| c.seq_id));
        let mean_pct = u8::try_from(sum_pct / n_chains_u32).unwrap_or(100);
        winning.push_tuple(tax_id, mean_pct, active);
        emitted += 1;
        if emitted >= MAX_OPERON_TUPLES_PER_SPECIES {
            break;
        }
    }
    emitted
}

fn enumerate_candidate_paralog_tuples(
    chain_lists: &[&[ChainTaxCandidate]],
    first_seed: ChainTaxCandidate,
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
) -> Vec<([ChainTaxCandidate; MAX_PAIRING_CHAINS], u8)> {
    let num_chains = chain_lists.len();
    let n_chains_u32 = u32::try_from(num_chains).unwrap_or(1).max(1);
    let mut out: Vec<([ChainTaxCandidate; MAX_PAIRING_CHAINS], u8)> =
        Vec::with_capacity(MAX_CANDIDATE_TUPLES_PER_SPECIES);

    let mut primary = [first_seed; MAX_PAIRING_CHAINS];
    let Some(primary_sum) =
        select_best_identity_paralog_tuple(chain_lists, &mut primary[..num_chains], lazy_meta)
    else {
        return out;
    };
    let primary_mean = u8::try_from(primary_sum / n_chains_u32).unwrap_or(100);
    out.push((primary, primary_mean));

    if chain_lists.iter().all(|l| l.len() <= 1) {
        return out;
    }

    // Generate up to MAX_CANDIDATE_TUPLES_PER_SPECIES - 1 alternative paralog combinations by
    // substituting runner-up paralogs in chains with > 1 candidate.
    let mut alt_candidates: Vec<(u32, [ChainTaxCandidate; MAX_PAIRING_CHAINS])> = Vec::new();
    for (vary_chain, &list) in chain_lists.iter().enumerate() {
        if list.len() <= 1 {
            continue;
        }
        let mut sorted_list: Vec<ChainTaxCandidate> = list.to_vec();
        sorted_list.sort_by(|a, b| {
            b.pct_id
                .cmp(&a.pct_id)
                .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
        });
        for &alt_cand in sorted_list.iter().take(MAX_CANDIDATE_TUPLES_PER_SPECIES) {
            if alt_cand.seq_id == primary[vary_chain].seq_id {
                continue;
            }
            let mut trial = primary;
            trial[vary_chain] = alt_cand;
            let active = &trial[..num_chains];
            let has_dup_seq = (0..num_chains)
                .any(|i| (i + 1..num_chains).any(|j| active[i].seq_id == active[j].seq_id));
            if has_dup_seq {
                continue;
            }
            let sum_pct: u32 = active.iter().map(|c| u32::from(c.pct_id)).sum();
            alt_candidates.push((sum_pct, trial));
        }
    }

    alt_candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (sum_pct, tup) in alt_candidates {
        if out.len() >= MAX_CANDIDATE_TUPLES_PER_SPECIES {
            break;
        }
        if out
            .iter()
            .any(|(existing, _)| existing[..num_chains] == tup[..num_chains])
        {
            continue;
        }
        let mean_pct = u8::try_from(sum_pct / n_chains_u32).unwrap_or(100);
        out.push((tup, mean_pct));
    }

    out
}

#[cfg(test)]
fn append_winning_paralog_tuple(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    strategy: ParalogPairingStrategy,
    winning: &mut WinningParalogSet,
) {
    let Some(&first_list) = chain_lists.first() else {
        return;
    };
    let Some(&first_seed) = first_list.first() else {
        return;
    };
    if chain_lists.iter().any(|l| l.is_empty()) {
        return;
    }
    let num_chains = chain_lists.len();
    let mut chosen = [first_seed; MAX_PAIRING_CHAINS];

    let selected_sum_pct = match strategy {
        ParalogPairingStrategy::BestIdentity => {
            select_best_identity_paralog_tuple(chain_lists, &mut chosen[..num_chains], None)
        }
        ParalogPairingStrategy::OperonProximity { max_rank_delta } => {
            let extracted = extract_disjoint_operon_tuples(
                tax_id,
                chain_lists,
                max_rank_delta.get(),
                first_seed,
                winning,
            );
            if extracted > 0 {
                return;
            }
            select_best_identity_paralog_tuple(chain_lists, &mut chosen[..num_chains], None)
        }
    };

    if let Some(sum_pct) = selected_sum_pct {
        let n_chains = u32::try_from(num_chains).unwrap_or(1).max(1);
        let mean_pct = u8::try_from(sum_pct / n_chains).unwrap_or(100);
        winning.push_tuple(tax_id, mean_pct, &chosen[..num_chains]);
    }
}

fn select_chain_best_identity_candidate(
    list: &[ChainTaxCandidate],
    chosen_prefix: &[ChainTaxCandidate],
    prev_cand: Option<ChainTaxCandidate>,
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
) -> Option<ChainTaxCandidate> {
    let mut max_pct = 0u8;
    let mut has_eligible = false;
    let mut tie_count = 0usize;
    let mut first_at_max: Option<ChainTaxCandidate> = None;

    for &c in list {
        if chosen_prefix
            .iter()
            .any(|assigned| assigned.seq_id == c.seq_id)
        {
            continue;
        }
        if !has_eligible || c.pct_id > max_pct {
            has_eligible = true;
            max_pct = c.pct_id;
            tie_count = 1;
            first_at_max = Some(c);
        } else if c.pct_id == max_pct {
            tie_count += 1;
            if first_at_max.is_none_or(|cur| c.seq_id.get() < cur.seq_id.get()) {
                first_at_max = Some(c);
            }
        }
    }

    if !has_eligible {
        return None;
    }
    if tie_count <= 1 {
        return first_at_max;
    }
    let Some(pr) = prev_cand.and_then(|pc| resolve_optional_operon_rank(pc, lazy_meta)) else {
        return first_at_max;
    };

    list.iter()
        .copied()
        .filter(|c| {
            c.pct_id == max_pct
                && !chosen_prefix
                    .iter()
                    .any(|assigned| assigned.seq_id == c.seq_id)
        })
        .min_by(|&a, &b| {
            let dist_a =
                resolve_optional_operon_rank(a, lazy_meta).map_or(u64::MAX, |r| r.abs_diff(pr));
            let dist_b =
                resolve_optional_operon_rank(b, lazy_meta).map_or(u64::MAX, |r| r.abs_diff(pr));
            dist_a
                .cmp(&dist_b)
                .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
        })
}

fn select_best_identity_paralog_tuple(
    chain_lists: &[&[ChainTaxCandidate]],
    chosen: &mut [ChainTaxCandidate],
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
) -> Option<u32> {
    let mut sum_pct = 0u32;
    for (chain_idx, &list) in chain_lists.iter().enumerate() {
        let prev_cand = chain_idx.checked_sub(1).map(|i| chosen[i]);
        let best =
            select_chain_best_identity_candidate(list, &chosen[..chain_idx], prev_cand, lazy_meta)?;
        sum_pct += u32::from(best.pct_id);
        chosen[chain_idx] = best;
    }
    Some(sum_pct)
}

/// Named file entry inside an in-memory `ColabFold` `.tar.gz` result bundle.
#[derive(Clone, Debug)]
pub struct TarArchiveEntry<'a> {
    pub filename: &'a str,
    pub payload: &'a [u8],
}

/// Builds an in-memory POSIX USTAR `.tar.gz` archive containing `entries` (`uniref.a3m`, `pair.a3m`,
/// `pdb70.m8`, etc.) using `flate2::write::GzEncoder` with zero disk I/O.
pub fn build_colabfold_tar_gz(entries: &[TarArchiveEntry<'_>]) -> anyhow::Result<Bytes> {
    let mut encoder = GzEncoder::new(Vec::with_capacity(4096), Compression::fast());

    for entry in entries {
        let name_bytes = entry.filename.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() > 99 {
            anyhow::bail!(
                "USTAR filename '{}' out of bounds (1..=99 bytes)",
                entry.filename
            );
        }

        let mut header = [0u8; 512];
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        // Mode: 0000644\0
        header[100..108].copy_from_slice(b"0000644\0");
        // UID & GID: 0000000\0
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        // File size in 11-digit octal + NUL at [124..136]
        let size_octal = format!("{:011o}\0", entry.payload.len());
        header[124..136].copy_from_slice(size_octal.as_bytes());
        // Mtime in 11-digit octal + NUL at [136..148]
        header[136..148].copy_from_slice(b"14712200000\0");
        // Checksum placeholder: 8 spaces at [148..156]
        header[148..156].copy_from_slice(b"        ");
        // Typeflag '0' (regular file)
        header[156] = b'0';
        // USTAR magic "ustar\0" + version "00"
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");

        let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        let chk_octal = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(chk_octal.as_bytes());

        encoder.write_all(&header)?;
        encoder.write_all(entry.payload)?;

        let rem = entry.payload.len() % 512;
        if rem != 0 {
            let pad = [0u8; 512];
            encoder.write_all(&pad[..512 - rem])?;
        }
    }

    // End-of-archive marker: two 512-byte zero blocks
    let eof_blocks = [0u8; 1024];
    encoder.write_all(&eof_blocks)?;
    let compressed = encoder.finish()?;
    Ok(Bytes::from(compressed))
}

#[cfg(test)]
mod tests {
    use super::{
        AmbiguousSpeciesCsr, ChainQuery, ChainTaxCandidate, InterChainPmiModel, PairedMsaSlab,
        ParalogPairingStrategy, WinningParalogSet, append_species_paralog_candidates,
        append_winning_paralog_tuple, extract_reference_column_residues,
    };
    use pvault_core::types::{ClusterId, Percentage, Residue, SeqId, TaxId};
    use std::num::NonZeroU32;

    #[test]
    fn test_operon_proximity_cross_chain_seq_id_deduplication_across_three_chains() {
        let cid = ClusterId::new(0).unwrap();
        let tid = TaxId::new(562).unwrap();
        let c0 = [ChainTaxCandidate {
            seq_id: SeqId::new(10).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            has_operon_id: true,
            acc_rank: 100,
        }];
        // Chain 1 picks SeqId(11) at rank 101
        let c1 = [ChainTaxCandidate {
            seq_id: SeqId::new(11).unwrap(),
            cluster_id: cid,
            pct_id: 88,
            has_operon_id: true,
            acc_rank: 101,
        }];
        // Chain 2 has both SeqId(11) at rank 101 (already used by Chain 1!) and SeqId(12) at rank 102
        let c2 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(11).unwrap(),
                cluster_id: cid,
                pct_id: 95,
                has_operon_id: true,
                acc_rank: 101,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(12).unwrap(),
                cluster_id: cid,
                pct_id: 85,
                has_operon_id: true,
                acc_rank: 102,
            },
        ];

        let lists: [&[ChainTaxCandidate]; 3] = [&c0, &c1, &c2];
        let mut winning = WinningParalogSet::new(3);
        append_winning_paralog_tuple(
            tid,
            &lists,
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).unwrap(),
            },
            &mut winning,
        );

        assert_eq!(winning.species.len(), 1);
        let tuple = winning.tuple_slice(0);
        assert_eq!(tuple[0].seq_id.get(), 10);
        assert_eq!(tuple[1].seq_id.get(), 11);
        assert_eq!(
            tuple[2].seq_id.get(),
            12,
            "Chain 2 must not reuse SeqId(11) already assigned to Chain 1"
        );
    }

    #[test]
    fn test_best_identity_ranks_purely_by_pct_id_then_reverse_dist_without_operon_bonus() {
        let cid = ClusterId::new(0).unwrap();
        let tid = TaxId::new(9606).unwrap();
        let c0 = [ChainTaxCandidate {
            seq_id: SeqId::new(1).unwrap(),
            cluster_id: cid,
            pct_id: 95,
            has_operon_id: true,
            acc_rank: 100,
        }];
        // SeqId(2) is operon-proximal (acc_rank 101, dist 1) with pct_id 80;
        // SeqId(3) is distant (acc_rank 500, dist 400) with pct_id 83.
        // Without the old +5 operon bonus, SeqId(3) (83% > 80%) must win under BestIdentity.
        let c1 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(2).unwrap(),
                cluster_id: cid,
                pct_id: 80,
                has_operon_id: true,
                acc_rank: 101,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(3).unwrap(),
                cluster_id: cid,
                pct_id: 83,
                has_operon_id: true,
                acc_rank: 500,
            },
        ];
        // On a tie in pct_id (both 84%), closer rank distance to Chain 1's rank (500) wins (SeqId(4) at 502 vs SeqId(5) at 900),
        // while SeqId(3) (already used by Chain 1 with 90%) is excluded by cross-chain deduplication.
        let c2 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(3).unwrap(),
                cluster_id: cid,
                pct_id: 90,
                has_operon_id: true,
                acc_rank: 500,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(4).unwrap(),
                cluster_id: cid,
                pct_id: 84,
                has_operon_id: true,
                acc_rank: 502,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(5).unwrap(),
                cluster_id: cid,
                pct_id: 84,
                has_operon_id: true,
                acc_rank: 900,
            },
        ];

        let lists: [&[ChainTaxCandidate]; 3] = [&c0, &c1, &c2];
        let mut winning = WinningParalogSet::new(3);
        append_winning_paralog_tuple(
            tid,
            &lists,
            ParalogPairingStrategy::BestIdentity,
            &mut winning,
        );

        assert_eq!(winning.species.len(), 1);
        let tuple = winning.tuple_slice(0);
        assert_eq!(tuple[0].seq_id.get(), 1);
        assert_eq!(tuple[1].seq_id.get(), 3);
        assert_eq!(tuple[2].seq_id.get(), 4);
    }

    #[test]
    fn test_multi_tuple_disjoint_operon_extraction_and_eukaryotic_fallback() {
        let cid = ClusterId::new(0).unwrap();
        let tid_prok = TaxId::new(562).unwrap();
        // Two distinct operons in the same bacterium: (100, 101) and (500, 502).
        let c0 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(10).unwrap(),
                cluster_id: cid,
                pct_id: 90,
                has_operon_id: true,
                acc_rank: 100,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(20).unwrap(),
                cluster_id: cid,
                pct_id: 82,
                has_operon_id: true,
                acc_rank: 500,
            },
        ];
        let c1 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(11).unwrap(),
                cluster_id: cid,
                pct_id: 88,
                has_operon_id: true,
                acc_rank: 101,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(21).unwrap(),
                cluster_id: cid,
                pct_id: 80,
                has_operon_id: true,
                acc_rank: 502,
            },
        ];

        let lists: [&[ChainTaxCandidate]; 2] = [&c0, &c1];
        let mut winning = WinningParalogSet::new(2);
        let mut ambiguous = AmbiguousSpeciesCsr::new(2);
        append_species_paralog_candidates(
            tid_prok,
            &lists,
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).unwrap(),
            },
            None,
            &mut winning,
            &mut ambiguous,
        );
        assert_eq!(winning.species.len(), 2, "Must emit both disjoint operons");
        assert!(ambiguous.is_empty());
        assert_eq!(winning.tuple_slice(0)[0].seq_id.get(), 10);
        assert_eq!(winning.tuple_slice(0)[1].seq_id.get(), 11);
        assert_eq!(winning.tuple_slice(1)[0].seq_id.get(), 20);
        assert_eq!(winning.tuple_slice(1)[1].seq_id.get(), 21);

        // Eukaryotic species with 0 pairs within max_rank_delta = 10 falls back rather than being dropped.
        let tid_euk = TaxId::new(9606).unwrap();
        let euk_c0 = [ChainTaxCandidate {
            seq_id: SeqId::new(30).unwrap(),
            cluster_id: cid,
            pct_id: 91,
            has_operon_id: true,
            acc_rank: 100,
        }];
        let euk_c1 = [ChainTaxCandidate {
            seq_id: SeqId::new(31).unwrap(),
            cluster_id: cid,
            pct_id: 89,
            has_operon_id: true,
            acc_rank: 9_000,
        }];
        let euk_lists: [&[ChainTaxCandidate]; 2] = [&euk_c0, &euk_c1];
        append_species_paralog_candidates(
            tid_euk,
            &euk_lists,
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).unwrap(),
            },
            None,
            &mut winning,
            &mut ambiguous,
        );
        assert_eq!(
            winning.species.len(),
            3,
            "Eukaryote with 0 operon pairs must fall back to ortholog pairing"
        );
    }

    #[test]
    fn test_inter_chain_pmi_model_favors_coevolving_paralog_pair() {
        let q_a = [Residue::M, Residue::K, Residue::V, Residue::L];
        let q_b = [Residue::D, Residue::E, Residue::F, Residue::Y];
        let chains = [
            ChainQuery {
                chain_id: 0,
                header: "101",
                residues: &q_a,
            },
            ChainQuery {
                chain_id: 1,
                header: "102",
                residues: &q_b,
            },
        ];

        // 8 unambiguous seed rows where Chain A col 1 and Chain B col 0 co-evolve strictly as (K, D) or (E, R).
        let mut seeds = PairedMsaSlab::with_num_chains(2);
        for idx in 0..8u32 {
            let seq: &[u8] = if idx % 2 == 0 {
                b"MKVLDEFY"
            } else {
                b"MEVLRERY"
            };
            let hdr = format!("s{idx}");
            let seq_start = seeds.buf.len();
            seeds.buf.extend_from_slice(seq);
            let hdr_start = seeds.buf.len();
            seeds.buf.extend_from_slice(hdr.as_bytes());
            seeds.member_seq_ids.push(SeqId::new(idx * 2).unwrap());
            seeds.member_seq_ids.push(SeqId::new(idx * 2 + 1).unwrap());
            seeds.row_chain_seq_ends.extend_from_slice(&[4, 8]);
            seeds
                .push_checked_span(
                    TaxId::new(100 + idx).unwrap(),
                    Percentage::new(85).unwrap(),
                    hdr_start,
                    hdr.len(),
                    seq_start,
                    seq.len(),
                )
                .unwrap();
        }

        let model = InterChainPmiModel::from_seed_slab(&chains, &seeds);
        let mut cols_matched = Vec::new();
        let mut cols_mismatched = Vec::new();
        // Co-evolved pair (E at A[1] paired with R at B[0]) vs anti-correlated pair (E at A[1] paired with D at B[0])
        extract_reference_column_residues(b"MEVLRERY", 8, &mut cols_matched);
        extract_reference_column_residues(b"MEVLDEFY", 8, &mut cols_mismatched);

        let score_matched = model.score_concatenated_row(&cols_matched);
        let score_mismatched = model.score_concatenated_row(&cols_mismatched);
        assert!(
            score_matched > score_mismatched,
            "Co-evolving paralog pair score ({score_matched}) must exceed anti-correlated pair ({score_mismatched})"
        );
    }

    #[test]
    fn test_best_identity_lazy_tie_break_and_operon_count_parity() -> anyhow::Result<()> {
        use super::{
            MsaHeaderFormat, MultimerChainTaxInput, PairedMsaQuery, VaultReader, VaultSearchExt,
            count_paired_species_and_operons_from_hits, synthesize_paired_msa_impl,
        };
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;
        use std::num::NonZeroU16;

        let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID FamA\n\
             #=GS WP_012345678.1 DE TaxID=562\nWP_012345678.1 {seq_a}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FamB\n\
             #=GS WP_099999999.1 DE TaxID=562\nWP_099999999.1 {seq_b}\n\
             #=GS WP_012345679.1 DE TaxID=562\nWP_012345679.1 {seq_b}\n//\n"
        );
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("best_id_lazy.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let qa: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
        let qb: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();
        let hits_a = reader.search_homologous_clusters(&qa, 50, None);
        let hits_b = reader.search_homologous_clusters(&qb, 50, None);

        let inputs = [
            MultimerChainTaxInput {
                header: "101",
                query_len: u16::try_from(qa.len())?,
                hits: &hits_a,
            },
            MultimerChainTaxInput {
                header: "102",
                query_len: u16::try_from(qb.len())?,
                hits: &hits_b,
            },
        ];

        let summary_best = count_paired_species_and_operons_from_hits(
            &reader,
            &inputs,
            ParalogPairingStrategy::BestIdentity,
        );
        let summary_operon = count_paired_species_and_operons_from_hits(
            &reader,
            &inputs,
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).expect("10"),
            },
        );
        assert_eq!(summary_best.paired_species_count, 1);
        assert_eq!(summary_best.operon_pair_count, 1);
        assert_eq!(summary_best, summary_operon);

        // Lazy tie-breaking on equal pct_id must pick WP_012345679.1 (delta=1 from WP_012345678.1),
        // identical to OperonProximity.
        let q_chains = [
            ChainQuery {
                chain_id: 0,
                header: "101",
                residues: &qa,
            },
            ChainQuery {
                chain_id: 1,
                header: "102",
                residues: &qb,
            },
        ];
        let paired_best = synthesize_paired_msa_impl(
            &reader,
            &PairedMsaQuery {
                chains: &q_chains,
                min_centroid_pct_id: Percentage::new(50).expect("50"),
                max_clusters_per_chain: NonZeroU16::new(16).expect("16"),
                max_paired_rows: NonZeroU32::new(16).expect("16"),
                strategy: ParalogPairingStrategy::BestIdentity,
                header_format: MsaHeaderFormat::AccessionOnly,
                pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
            },
        )?;
        assert_eq!(paired_best.slab.len(), 1);
        let hdr = paired_best.slab.row_header(0);
        assert!(
            hdr.contains("WP_012345679.1"),
            "Expected lazy tie-breaker to pick operon-proximal WP_012345679.1, got '{hdr}'"
        );
        Ok(())
    }
}
