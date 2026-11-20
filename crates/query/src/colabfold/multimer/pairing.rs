//! Taxonomic Intersection, Sub-Order LCA Climb & Paralog / Operon Pairing (`pvault_query::colabfold::multimer::pairing`).

use super::super::{
    DEFAULT_MAX_CLUSTERS, MAX_COLABFOLD_MSA_ROWS, MAX_PAIRING_CHAINS, PairedMsaQuery,
    ParalogPairingStrategy, build_cluster_expansion_pssm,
};
use super::MAX_CANDIDATE_TUPLES_PER_SPECIES;
use super::MAX_OPERON_TUPLES_PER_SPECIES;
use crate::reader::VaultReader;
use crate::reader::search::{HomologSearchParams, TransitiveClusterHit, VaultSearchExt};
use pvault_core::search::{CompositionBiasMode, QueryPssmProfile, ScoringMode};
use pvault_core::types::{ClusterId, RawClusterMeta, SeqId, SequenceDelta, TaxId};
use pvault_storage::backend::VaultStorage;
use std::collections::HashMap;

/// Candidate homolog metadata gathered before rANS decoding during multimer pairing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ChainTaxCandidate {
    pub(super) seq_id: SeqId,
    pub(super) cluster_id: ClusterId,
    pub(super) pct_id: u8,
    pub(super) has_operon_id: bool,
    pub(super) acc_rank: u64,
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

/// [`MultimerPairingSummary`] paired with the sorted, deduplicated species-rank [`TaxId`]s shared
/// across all chains (capped at `MAX_COLABFOLD_MSA_ROWS`), enabling $O(\log S)$ heteromer backup-ortholog
/// co-evolution taxon preference without redundant pairing scans.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MultimerPairingWithTaxa {
    pub summary: MultimerPairingSummary,
    pub paired_tax_ids: Vec<TaxId>,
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
pub(super) struct ChainTaxCsr {
    tax_ids: Vec<TaxId>,
    offsets: Vec<u32>,
    candidates: Vec<ChainTaxCandidate>,
    lca_by_tax_id: Vec<NarrowCladeLcaEntry>,
    header_seed_species: Option<TaxId>,
    pub(super) cluster_deltas: HashMap<ClusterId, SequenceDelta>,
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
pub(super) struct WinningSpeciesMeta {
    pub(super) tax_id: TaxId,
    pub(super) mean_pct_id: u8,
    pub(super) tuple_idx: u32,
}

/// Flat strided 1D arena holding the winning `M`-chain [`ChainTaxCandidate`] tuples across species.
pub(super) struct WinningParalogSet {
    num_chains: usize,
    pub(super) species: Vec<WinningSpeciesMeta>,
    candidates_arena: Vec<ChainTaxCandidate>,
}

impl WinningParalogSet {
    pub(super) fn new(num_chains: usize) -> Self {
        Self {
            num_chains,
            species: Vec::new(),
            candidates_arena: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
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
    pub(super) fn tuple_slice(&self, tuple_idx: u32) -> &[ChainTaxCandidate] {
        let start = (tuple_idx as usize) * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct AmbiguousSpeciesMeta {
    pub(super) tax_id: TaxId,
    pub(super) best_mean_pct_id: u8,
    pub(super) species_idx: u32,
}

/// Flat 1D CSR arena buffering up to [`MAX_CANDIDATE_TUPLES_PER_SPECIES`] candidate tuples per
/// ambiguous multi-paralog species for Stage-3 inter-chain PMI disambiguation (`INV-MULTIMER-FLAT-CSR-3`).
pub(super) struct AmbiguousSpeciesCsr {
    num_chains: usize,
    pub(super) species: Vec<AmbiguousSpeciesMeta>,
    tuple_offsets: Vec<u32>,
    pub(super) tuple_mean_pct_ids: Vec<u8>,
    candidates_arena: Vec<ChainTaxCandidate>,
}

impl AmbiguousSpeciesCsr {
    pub(super) fn new(num_chains: usize) -> Self {
        Self {
            num_chains,
            species: Vec::new(),
            tuple_offsets: vec![0],
            tuple_mean_pct_ids: Vec::new(),
            candidates_arena: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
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
    pub(super) fn tuple_range(&self, species_idx: u32) -> core::ops::Range<usize> {
        let s = self.tuple_offsets[species_idx as usize] as usize;
        let e = self.tuple_offsets[species_idx as usize + 1] as usize;
        s..e
    }

    #[inline]
    pub(super) fn tuple_slice(&self, tuple_idx: usize) -> &[ChainTaxCandidate] {
        let start = tuple_idx * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

pub(super) fn build_per_chain_tax_csrs_and_pssms<S: VaultStorage>(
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
    let header_exact_sid = super::super::lookup_header_accession_seq_id(meta_index, input.header);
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

/// Computes [`MultimerPairingWithTaxa`] (summary counts + sorted deduplicated species-rank paired [`TaxId`]s)
/// directly from pre-searched per-chain [`MultimerChainTaxInput`] slices in Section 4 (`MetadataIndex`)
/// without touching Section 5 rANS blocks or allocating `.a3m` strings (`INV-AUDIT-FAST-PREFLIGHT-1`, `INV-WAVE3-MULTIMER-LCA-EULER-6`).
pub fn collect_paired_species_summary_and_taxa_from_hits<S: VaultStorage>(
    reader: &VaultReader<S>,
    per_chain_inputs: &[MultimerChainTaxInput<'_>],
    strategy: ParalogPairingStrategy,
) -> MultimerPairingWithTaxa {
    let num_chains = per_chain_inputs.len();
    let total_chains = u8::try_from(num_chains).unwrap_or(u8::MAX);
    if !(2..=MAX_PAIRING_CHAINS).contains(&num_chains) {
        return MultimerPairingWithTaxa {
            summary: MultimerPairingSummary {
                total_chains,
                ..MultimerPairingSummary::default()
            },
            paired_tax_ids: Vec::new(),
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
    let mut paired_tax_ids = Vec::with_capacity(paired_species_count);
    for sp in winning.species.iter().take(cap) {
        paired_tax_ids.push(sp.tax_id);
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
        paired_tax_ids.push(sp.tax_id);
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
    paired_tax_ids.sort_unstable();
    paired_tax_ids.dedup();
    MultimerPairingWithTaxa {
        summary: MultimerPairingSummary {
            paired_species_count,
            operon_pair_count,
            max_subset_chains_paired,
            total_chains,
        },
        paired_tax_ids,
    }
}

/// Computes [`MultimerPairingSummary`] directly from pre-searched per-chain
/// [`MultimerChainTaxInput`] slices in Section 4 (`MetadataIndex`) without touching Section 5
/// rANS blocks or allocating `.a3m` strings (`INV-AUDIT-FAST-PREFLIGHT-1`, `INV-WAVE3-MULTIMER-LCA-EULER-6`).
pub fn count_paired_species_and_operons_from_hits<S: VaultStorage>(
    reader: &VaultReader<S>,
    per_chain_inputs: &[MultimerChainTaxInput<'_>],
    strategy: ParalogPairingStrategy,
) -> MultimerPairingSummary {
    collect_paired_species_summary_and_taxa_from_hits(reader, per_chain_inputs, strategy).summary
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

pub(super) fn intersect_species_paralog_tuples(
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

pub(super) fn append_species_paralog_candidates(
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
pub(super) fn append_winning_paralog_tuple(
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
