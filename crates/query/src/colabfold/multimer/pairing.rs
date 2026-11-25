//! Taxonomic Intersection, Sub-Order LCA Climb & Paralog / Operon Pairing (`pvault_query::colabfold::multimer::pairing`).

use super::super::{
    DEFAULT_MAX_CLUSTERS, MAX_COLABFOLD_MSA_ROWS, MAX_PAIRING_CHAINS, PairedMsaQuery,
    ParalogPairingStrategy, build_cluster_expansion_pssm,
};
use super::MAX_CANDIDATE_TUPLES_PER_SPECIES;
use super::MAX_OPERON_TUPLES_PER_SPECIES;
use super::clade_purity::{
    ChainTaxonCladeProfile, CladeProjectionCache, CrossChainDiscordanceMatrix,
    is_sub_order_lca_tax_id, is_synthetic_or_vector_tax_id,
};
use crate::reader::VaultReader;
use crate::reader::search::{HomologSearchParams, TransitiveClusterHit, VaultSearchExt};
use pvault_core::search::{CompositionBiasMode, QueryPssmProfile, ScoringMode};
use pvault_core::types::{ClusterId, RawClusterMeta, SeqId, SequenceDelta, TaxId};
use pvault_storage::backend::VaultStorage;
use std::collections::HashMap;

/// Default maximum chromosomal accession serial gap (`<= 20`, Ovchinnikov et al. 2014, *eLife* 3:e02030)
/// used when evaluating prokaryotic operon proximity under `ParalogPairingStrategy::BestIdentity`.
pub(super) const DEFAULT_OPERON_MAX_RANK_DELTA: u32 = 20;

/// Upper bound (`2^56`) on raw serial values inside `AccessionSerial` so namespace tags in bits
/// `56..64` of `AccessionSerial::to_encoded_u64` never collide across namespaces.
const MAX_ACCESSION_SERIAL_EXCLUSIVE: u64 = 1u64 << 56;

/// Maximum per-chain deduplicated candidates retained within a single operon anchor window
/// (preserving minimum-serial and maximum-serial endpoints alongside top-`pct_id` bridges).
const MAX_OPERON_WINDOW_CANDS_PER_CHAIN: usize = 8;

/// Hard per-anchor MRV search node budget preventing $O(8^M)$ blowup up to `MAX_PAIRING_CHAINS = 16`.
const MAX_OPERON_SEARCH_NODES: usize = 4_096;

/// Hard per-species retained candidate operon tuple pool bound (`INV-MUL-OPERON-PERMUTATION-INVARIANT-6`).
const MAX_OPERON_CANDIDATE_TUPLES: usize = 64;

/// Disjoint protein accession serial namespaces encoding the official `UniProtKB` accession
/// regular-expression grammar alongside RefSeq/GenBank numeric serials and Section 4 fallback ranks
/// (`INV-MUL-UNIPROT-GRAMMAR-ADT-5`).
///
/// Non-zero `u8` discriminants (`1..=5`) give `Option<AccessionSerialNamespace>` a 1-byte niche
/// representation, keeping `ChainTaxCandidate` at exactly 24 bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(super) enum AccessionSerialNamespace {
    /// 6-character `UniProtKB` `[OPQ][0-9][A-Z0-9]{3}[0-9]` (`P12345`, `Q9Y6K9`, `O00123`).
    UniProt6Opq = 1,
    /// 6-character `UniProtKB` `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]` (`A0A000`, `B0ZZZ9`).
    UniProt6Standard = 2,
    /// 10-character `UniProtKB`/`TrEMBL` `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){2}` (`A0A023GPI8`).
    UniProt10Trembl = 3,
    /// Numeric, `RefSeq` (`WP_`/`NP_`/`YP_`/`XP_`/`ZP_`/`AP_`/`UPI`), or `GenBank` trailing-digit (`>= 3`) serial.
    NumericSerial = 4,
    /// Section 4 sorted `accession_rank` fallback when the accession string has no parseable biological serial.
    FallbackRank = 5,
}

/// Namespace-tagged chromosomal/operon accession serial (`INV-MUL-UNIPROT-GRAMMAR-ADT-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct AccessionSerial {
    pub(super) namespace: AccessionSerialNamespace,
    pub(super) serial: u64,
}

impl AccessionSerial {
    #[inline]
    #[must_use]
    pub(super) const fn new(namespace: AccessionSerialNamespace, serial: u64) -> Option<Self> {
        if serial < MAX_ACCESSION_SERIAL_EXCLUSIVE {
            Some(Self { namespace, serial })
        } else {
            None
        }
    }

    /// Returns the exact serial distance iff `self` and `other` belong to the same
    /// [`AccessionSerialNamespace`], or `None` across disjoint namespaces.
    #[inline]
    #[must_use]
    pub(super) const fn distance(self, other: Self) -> Option<u64> {
        if self.namespace as u8 == other.namespace as u8 {
            Some(self.serial.abs_diff(other.serial))
        } else {
            None
        }
    }

    /// Encodes this [`AccessionSerial`] as a `u64` compatible with legacy callers of
    /// [`extract_accession_numeric_id`] / [`resolve_operon_numeric_id`]:
    /// - `UniProt6Opq`, `UniProt6Standard`, and `UniProt10Trembl` pack `(namespace as u64) << 56 | serial`,
    ///   preserving exact `abs_diff == 1` within each grammar while separating distinct grammars by `>= 2^56 - 2^45`.
    /// - `NumericSerial` and `FallbackRank` preserve exact raw integer values (`< 2^56`).
    #[inline]
    #[must_use]
    pub(super) const fn to_encoded_u64(self) -> u64 {
        match self.namespace {
            AccessionSerialNamespace::UniProt6Opq
            | AccessionSerialNamespace::UniProt6Standard
            | AccessionSerialNamespace::UniProt10Trembl => {
                ((self.namespace as u64) << 56) | self.serial
            }
            AccessionSerialNamespace::NumericSerial | AccessionSerialNamespace::FallbackRank => {
                self.serial
            }
        }
    }
}

/// Candidate homolog metadata gathered before rANS decoding during multimer pairing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ChainTaxCandidate {
    pub(super) seq_id: SeqId,
    pub(super) cluster_id: ClusterId,
    pub(super) pct_id: u8,
    pub(super) operon_ns: Option<AccessionSerialNamespace>,
    pub(super) acc_rank: u64,
}

impl ChainTaxCandidate {
    #[inline]
    pub(super) const fn with_fallback_rank(
        seq_id: SeqId,
        cluster_id: ClusterId,
        pct_id: u8,
        raw_rank: Option<u32>,
    ) -> Self {
        match raw_rank {
            Some(r) => Self {
                seq_id,
                cluster_id,
                pct_id,
                operon_ns: Some(AccessionSerialNamespace::FallbackRank),
                acc_rank: r as u64,
            },
            None => Self {
                seq_id,
                cluster_id,
                pct_id,
                operon_ns: None,
                acc_rank: 0,
            },
        }
    }

    #[inline]
    pub(super) const fn operon_serial(&self) -> Option<AccessionSerial> {
        match self.operon_ns {
            Some(namespace) => AccessionSerial::new(namespace, self.acc_rank),
            None => None,
        }
    }
}

#[inline]
const fn digit_base10(b: u8) -> Option<u64> {
    if b.is_ascii_digit() {
        Some((b - b'0') as u64)
    } else {
        None
    }
}

#[inline]
const fn alpha_base26(b: u8) -> Option<u64> {
    match b {
        b'A'..=b'Z' => Some((b - b'A') as u64),
        b'a'..=b'z' => Some((b - b'a') as u64),
        _ => None,
    }
}

#[inline]
const fn alnum_base36(b: u8) -> Option<u64> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u64),
        b'A'..=b'Z' => Some((b - b'A' + 10) as u64),
        b'a'..=b'z' => Some((b - b'a' + 10) as u64),
        _ => None,
    }
}

#[inline]
const fn uniprot_opq_lead(b: u8) -> Option<u64> {
    match b.to_ascii_uppercase() {
        b'O' => Some(0),
        b'P' => Some(1),
        b'Q' => Some(2),
        _ => None,
    }
}

/// Maps `[A-NR-Z]` to dense `0..23` (`A..=N -> 0..=13`, `R..=Z -> 14..=22`) so `N9ZZZ9 -> R0A000`
/// has exact `abs_diff == 1` across the skipped `[OPQ]` range.
#[inline]
const fn uniprot_anrz_lead(b: u8) -> Option<u64> {
    match b.to_ascii_uppercase() {
        b'A'..=b'N' => Some((b.to_ascii_uppercase() - b'A') as u64),
        b'R'..=b'Z' => Some((b.to_ascii_uppercase() - b'R' + 14) as u64),
        _ => None,
    }
}

/// Decodes a 4-character `[A-Z][A-Z0-9]{2}[0-9]` `UniProt` quartet block (`radix 26 * 36 * 36 * 10 = 336_960`).
#[inline]
const fn decode_uniprot_quartet(b0: u8, b1: u8, b2: u8, b3: u8) -> Option<u64> {
    let (Some(a0), Some(a1), Some(a2), Some(d3)) = (
        alpha_base26(b0),
        alnum_base36(b1),
        alnum_base36(b2),
        digit_base10(b3),
    ) else {
        return None;
    };
    Some(((a0 * 36 + a1) * 36 + a2) * 10 + d3)
}

#[inline]
const fn decode_uniprot_mixed_radix_stem(s: &str) -> Option<AccessionSerial> {
    let b = s.as_bytes();
    if b.len() == 6 {
        // Grammar A: `[OPQ][0-9][A-Z0-9]{3}[0-9]`
        if let Some(lead) = uniprot_opq_lead(b[0]) {
            let (Some(d1), Some(c2), Some(c3), Some(c4), Some(d5)) = (
                digit_base10(b[1]),
                alnum_base36(b[2]),
                alnum_base36(b[3]),
                alnum_base36(b[4]),
                digit_base10(b[5]),
            ) else {
                return None;
            };
            let val = ((((lead * 10 + d1) * 36 + c2) * 36 + c3) * 36 + c4) * 10 + d5;
            return AccessionSerial::new(AccessionSerialNamespace::UniProt6Opq, val);
        }
        // Grammar B: `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]`
        if let (Some(lead), Some(d1), Some(q)) = (
            uniprot_anrz_lead(b[0]),
            digit_base10(b[1]),
            decode_uniprot_quartet(b[2], b[3], b[4], b[5]),
        ) {
            let val = (lead * 10 + d1) * 336_960 + q;
            return AccessionSerial::new(AccessionSerialNamespace::UniProt6Standard, val);
        }
        return None;
    }

    if b.len() == 10 {
        // Grammar C: `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){2}`
        if let (Some(lead), Some(d1), Some(q1), Some(q2)) = (
            uniprot_anrz_lead(b[0]),
            digit_base10(b[1]),
            decode_uniprot_quartet(b[2], b[3], b[4], b[5]),
            decode_uniprot_quartet(b[6], b[7], b[8], b[9]),
        ) {
            let val = ((lead * 10 + d1) * 336_960 + q1) * 336_960 + q2;
            return AccessionSerial::new(AccessionSerialNamespace::UniProt10Trembl, val);
        }
    }
    None
}

#[inline]
fn is_known_pipe_db_tag(tok: &str) -> bool {
    matches!(tok.len(), 2 | 3)
        && (tok.eq_ignore_ascii_case("sp")
            || tok.eq_ignore_ascii_case("tr")
            || tok.eq_ignore_ascii_case("gb")
            || tok.eq_ignore_ascii_case("ref")
            || tok.eq_ignore_ascii_case("emb")
            || tok.eq_ignore_ascii_case("dbj")
            || tok.eq_ignore_ascii_case("pir")
            || tok.eq_ignore_ascii_case("prf")
            || tok.eq_ignore_ascii_case("tpg")
            || tok.eq_ignore_ascii_case("tpe")
            || tok.eq_ignore_ascii_case("tpd"))
}

/// Extracts the primary accession token from pipe-delimited FASTA headers (`sp|<ACC>|<ID>`,
/// `tr|<ACC>|<ID>`, `gb|AAA12345.1|`, `gi|12345|gb|AAA12345.1|`, `ref|WP_012345678.1|`).
fn extract_pipe_accession_token(raw: &str) -> &str {
    let trimmed = raw.trim_end_matches('|');
    if !trimmed.contains('|') {
        return trimmed;
    }
    let mut best_after_tag: Option<&str> = None;
    let mut last_non_empty: Option<&str> = None;
    let mut prev_is_tag = false;
    for tok in trimmed.split('|') {
        if prev_is_tag && !tok.is_empty() {
            best_after_tag = Some(tok);
            prev_is_tag = false;
        } else {
            prev_is_tag = is_known_pipe_db_tag(tok);
        }
        if !tok.is_empty() {
            last_non_empty = Some(tok);
        }
    }
    best_after_tag.or(last_non_empty).unwrap_or(trimmed)
}

#[inline]
fn strip_isoform_suffix(s: &str) -> &str {
    if let Some((head, iso)) = s.rsplit_once('-')
        && !head.is_empty()
        && !iso.is_empty()
        && iso.bytes().all(|b| b.is_ascii_digit())
    {
        return head;
    }
    s
}

/// Extracts a namespace-tagged chromosomal/operon serial ([`AccessionSerial`]) from a raw protein
/// accession (`INV-MUL-UNIPROT-GRAMMAR-ADT-5`, `MUL-2`).
///
/// 1. Strips `/start-end` domain coordinates, pipe-delimited database wrappers (`sp|`, `tr|`, `gb|`,
///    `ref|`, `emb|`, `dbj|`, including trailing pipes such as `gb|AAA12345.1|`), and `.version` suffixes.
/// 2. Strips known database prefixes (`UniRef100_`, `UniRef90_`, `UniRef50_`, `WP_`, `NP_`, `YP_`,
///    `XP_`, `ZP_`, `AP_`, `UPI`), `_SPECIES` / `_<suffix>` tags (never treating bare `_<digits>`
///    suffixes like `P12345_1` vs `Q99999_2` as standalone serials), and `UniProt` isoform suffixes (`-1`, `-2`).
/// 3. Decodes official `UniProtKB` 6-character (`[OPQ][0-9][A-Z0-9]{3}[0-9]`,
///    `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]`) and 10-character
///    (`[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){2}`) stems via exact positional mixed-radix so rollovers
///    (`A0A023ZZZ9 -> A0A024A000`, `P00099 -> P000A0`, `B0ZZZ9 -> B1A000`) yield exact `abs_diff == 1`.
#[must_use]
pub(super) fn extract_accession_serial(accession: &str) -> Option<AccessionSerial> {
    let mut s = accession.trim().split_ascii_whitespace().next()?;
    if s.is_empty() {
        return None;
    }

    if let Some((head, _)) = s.split_once('/') {
        s = head;
    }
    s = extract_pipe_accession_token(s);
    if let Some((head, ver)) = s.rsplit_once('.')
        && !ver.is_empty()
        && ver.bytes().all(|b| b.is_ascii_digit())
    {
        s = head;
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

    s = strip_isoform_suffix(s);
    if let Some((head, _tail)) = s.rsplit_once('_')
        && !head.is_empty()
    {
        s = head;
    }
    s = strip_isoform_suffix(s);

    if s.is_empty() {
        return None;
    }

    if s.bytes().all(|b| b.is_ascii_digit()) {
        let val = s.parse::<u64>().ok()?;
        return AccessionSerial::new(AccessionSerialNamespace::NumericSerial, val);
    }

    if let Some(uniprot_serial) = decode_uniprot_mixed_radix_stem(s) {
        return Some(uniprot_serial);
    }

    let bytes = s.as_bytes();
    let digit_start = bytes
        .iter()
        .rposition(|b| !b.is_ascii_digit())
        .map_or(0, |idx| idx + 1);
    let digit_slice = &s[digit_start..];
    if digit_slice.len() >= 3 {
        let val = digit_slice.parse::<u64>().ok()?;
        return AccessionSerial::new(AccessionSerialNamespace::NumericSerial, val);
    }
    None
}

/// Resolves the namespace-tagged operon proximity key ([`AccessionSerial`]) for a sequence (`MUL-1`),
/// prioritizing [`extract_accession_serial`] and falling back to `FallbackRank(accession_rank)` only
/// when the accession string contains no parseable biological serial.
#[inline]
#[must_use]
pub(super) fn resolve_operon_serial(
    accession_rank: Option<u32>,
    accession: &str,
) -> Option<AccessionSerial> {
    if let Some(serial) = extract_accession_serial(accession) {
        return Some(serial);
    }
    accession_rank
        .and_then(|r| AccessionSerial::new(AccessionSerialNamespace::FallbackRank, u64::from(r)))
}

/// Extracts a chromosomal/operon serial integer from a raw protein accession (`MUL-2`), delegating
/// to [`extract_accession_serial`] and [`AccessionSerial::to_encoded_u64`].
#[inline]
#[must_use]
pub fn extract_accession_numeric_id(accession: &str) -> Option<u64> {
    extract_accession_serial(accession).map(AccessionSerial::to_encoded_u64)
}

/// Resolves the numeric operon proximity key for a sequence (`MUL-1`), prioritizing
/// [`extract_accession_numeric_id`] and falling back to `accession_rank` only when the
/// accession string contains no parseable serial number.
#[inline]
#[must_use]
pub fn resolve_operon_numeric_id(accession_rank: Option<u32>, accession: &str) -> Option<u64> {
    resolve_operon_serial(accession_rank, accession).map(AccessionSerial::to_encoded_u64)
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
            let unconstrained = crate::reader::ClusterFacetFilter::default();
            build_cluster_expansion_pssm(reader, chain.residues, hits_slice, &[], &unconstrained)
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
    if tid.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
        || is_synthetic_or_vector_tax_id(pvtax, tid)
    {
        return None;
    }
    match pvtax {
        Some(tax) => tax
            .normalize_to_species(tid)
            .filter(|&sp_tid| !is_synthetic_or_vector_tax_id(Some(tax), sp_tid)),
        None => Some(tid),
    }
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
    clade_cache: &CladeProjectionCache,
    seq_id: SeqId,
) -> ClassifiedMemberTaxon {
    let Some(tid) = meta_index.species_tax_id_for_seq(seq_id) else {
        return ClassifiedMemberTaxon::Excluded;
    };
    if clade_cache.is_synthetic_or_vector(pvtax, tid) {
        return ClassifiedMemberTaxon::Excluded;
    }
    let Some(tax) = pvtax else {
        return ClassifiedMemberTaxon::Species(tid);
    };
    if tid.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE {
        return ClassifiedMemberTaxon::Species(tid);
    }
    if let Some(sp_tid) = tax.normalize_to_species(tid) {
        return if clade_cache.is_synthetic_or_vector(Some(tax), sp_tid) {
            ClassifiedMemberTaxon::Excluded
        } else {
            ClassifiedMemberTaxon::Species(sp_tid)
        };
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
        return Some(ChainTaxCandidate::with_fallback_rank(
            ex_sid,
            cluster_id,
            100,
            meta_index.accession_rank(ex_sid),
        ));
    }
    if hit_qid >= 95
        && hit_qcov >= 80
        && let Some(cent_sid) = SeqId::new(meta.first_seq_id)
    {
        return Some(ChainTaxCandidate::with_fallback_rank(
            cent_sid,
            cluster_id,
            u8::try_from(hit_qid.min(100)).unwrap_or(100),
            meta_index.accession_rank(cent_sid),
        ));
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
    let clade_cache = CladeProjectionCache::new(pvtax);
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
            let taxon_kind = classify_member_taxon(meta_index, pvtax, &clade_cache, seq_id);
            if matches!(taxon_kind, ClassifiedMemberTaxon::Excluded) {
                continue;
            }
            let raw_rank = meta_index.accession_rank(seq_id);
            buckets.record(
                taxon_kind,
                is_primary,
                ChainTaxCandidate::with_fallback_rank(
                    seq_id,
                    hit.cluster_id,
                    composite_qid,
                    raw_rank,
                ),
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
const fn operon_max_rank_delta_for_strategy(strategy: ParalogPairingStrategy) -> u32 {
    match strategy {
        ParalogPairingStrategy::OperonProximity { max_rank_delta } => max_rank_delta.get(),
        ParalogPairingStrategy::BestIdentity => DEFAULT_OPERON_MAX_RANK_DELTA,
    }
}

#[inline]
fn resolve_candidate_operon_serial(
    meta_index: &pvault_storage::metadata::MetadataIndex,
    cand: ChainTaxCandidate,
) -> Option<AccessionSerial> {
    let raw_rank = (cand.operon_ns == Some(AccessionSerialNamespace::FallbackRank))
        .then(|| u32::try_from(cand.acc_rank).ok())
        .flatten();
    meta_index
        .get_accession(cand.seq_id)
        .ok()
        .and_then(|acc| resolve_operon_serial(raw_rank, &acc))
}

#[inline]
fn resolve_optional_operon_serial(
    cand: ChainTaxCandidate,
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
) -> Option<AccessionSerial> {
    match lazy_meta {
        Some(meta) => resolve_candidate_operon_serial(meta, cand),
        None => cand.operon_serial(),
    }
}

/// Chain-order-invariant consecutive-sorted-gap predicate on stack-buffered serials
/// (`INV-MUL-OPERON-PERMUTATION-INVARIANT-6`): returns `true` iff `serials.len() >= 2`,
/// all entries share one [`AccessionSerialNamespace`], and consecutive ascending sorted
/// serial gaps are each `<= max_rank_delta`.
#[inline]
fn serials_are_operon_proximal(serials: &[AccessionSerial], max_rank_delta: u32) -> bool {
    let n = serials.len();
    if !(2..=MAX_PAIRING_CHAINS).contains(&n) {
        return false;
    }
    let ns = serials[0].namespace;
    let mut ranks = [0u64; MAX_PAIRING_CHAINS];
    for (idx, &s) in serials.iter().enumerate() {
        if s.namespace != ns {
            return false;
        }
        ranks[idx] = s.serial;
    }
    let active = &mut ranks[..n];
    active.sort_unstable();
    let max_delta_u64 = u64::from(max_rank_delta);
    active
        .windows(2)
        .all(|w| w[1].saturating_sub(w[0]) <= max_delta_u64)
}

#[inline]
fn tuple_has_distinct_seq_ids(tuple: &[ChainTaxCandidate]) -> bool {
    for i in 0..tuple.len() {
        for j in (i + 1)..tuple.len() {
            if tuple[i].seq_id == tuple[j].seq_id {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(super) fn is_tuple_operon_proximal(tuple: &[ChainTaxCandidate], max_rank_delta: u32) -> bool {
    let n = tuple.len();
    if !(2..=MAX_PAIRING_CHAINS).contains(&n) || !tuple_has_distinct_seq_ids(tuple) {
        return false;
    }
    let mut serials = [AccessionSerial {
        namespace: AccessionSerialNamespace::FallbackRank,
        serial: 0,
    }; MAX_PAIRING_CHAINS];
    for (idx, &cand) in tuple.iter().enumerate() {
        let Some(s) = cand.operon_serial() else {
            return false;
        };
        serials[idx] = s;
    }
    serials_are_operon_proximal(&serials[..n], max_rank_delta)
}

fn is_tuple_operon_proximal_for_strategy(
    tuple: &[ChainTaxCandidate],
    strategy: ParalogPairingStrategy,
    meta_index: &pvault_storage::metadata::MetadataIndex,
) -> bool {
    let max_delta = operon_max_rank_delta_for_strategy(strategy);
    if matches!(strategy, ParalogPairingStrategy::OperonProximity { .. }) {
        return is_tuple_operon_proximal(tuple, max_delta);
    }
    let n = tuple.len();
    if !(2..=MAX_PAIRING_CHAINS).contains(&n) || !tuple_has_distinct_seq_ids(tuple) {
        return false;
    }
    let mut serials = [AccessionSerial {
        namespace: AccessionSerialNamespace::FallbackRank,
        serial: 0,
    }; MAX_PAIRING_CHAINS];
    for (idx, &cand) in tuple.iter().enumerate() {
        let Some(s) = resolve_candidate_operon_serial(meta_index, cand) else {
            return false;
        };
        serials[idx] = s;
    }
    serials_are_operon_proximal(&serials[..n], max_delta)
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

fn build_chain_clade_profiles(
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    per_chain_tax_csr: &[ChainTaxCsr],
    num_chains: usize,
    clade_cache: &mut CladeProjectionCache,
) -> Vec<ChainTaxonCladeProfile> {
    let mut profiles = Vec::with_capacity(num_chains);
    let mut lca_scratch: Vec<TaxId> = Vec::new();
    for csr in per_chain_tax_csr.iter().take(num_chains) {
        if csr.lca_by_tax_id.is_empty() {
            profiles.push(ChainTaxonCladeProfile::from_admitted_sorted_taxa(
                pvtax,
                &csr.tax_ids,
                clade_cache,
            ));
        } else {
            lca_scratch.clear();
            lca_scratch.extend(csr.lca_by_tax_id.iter().map(|e| e.tax_id));
            profiles.push(ChainTaxonCladeProfile::from_species_and_lca_taxa(
                pvtax,
                &csr.tax_ids,
                &lca_scratch,
                clade_cache,
            ));
        }
    }
    profiles
}

struct ChainCladeFilterCtx<'a> {
    pvtax: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
    profiles: &'a [ChainTaxonCladeProfile],
    discordance: CrossChainDiscordanceMatrix,
    has_any_dominant_depth: bool,
}

impl ChainCladeFilterCtx<'_> {
    fn filter_permitted_chains(
        &self,
        clade_cache: &mut CladeProjectionCache,
        tax_id: TaxId,
        raw_mask: u16,
    ) -> u16 {
        let Some(tax) = self.pvtax else {
            return raw_mask;
        };
        if !self.has_any_dominant_depth {
            return raw_mask;
        }
        let Some(anchor) = clade_cache.resolve_major_clade(tax, tax_id) else {
            return raw_mask;
        };

        let mut post_l1_mask = 0u16;
        for (c_idx, profile) in self.profiles.iter().enumerate() {
            let bit = 1u16 << c_idx;
            if (raw_mask & bit) != 0 && profile.classify_anchor_layer1(anchor).is_permitted() {
                post_l1_mask |= bit;
            }
        }
        if !self.discordance.any_discordant() || post_l1_mask.count_ones() < 2 {
            return post_l1_mask;
        }

        // Layer 2 evaluates every chain symmetrically against the immutable post-Layer-1 set `post_l1_mask`
        // to preserve strict chain-order permutation invariance (`INV-WAVE3-MULTIMER-LCA-EULER-6`).
        let mut post_l2_mask = 0u16;
        for (c_idx, profile) in self.profiles.iter().enumerate() {
            let bit = 1u16 << c_idx;
            if (post_l1_mask & bit) == 0 {
                continue;
            }
            let has_discordant_partner = (post_l1_mask & self.discordance.partner_mask(c_idx)) != 0;
            if !has_discordant_partner || profile.classify_anchor_layer2(anchor).is_permitted() {
                post_l2_mask |= bit;
            }
        }
        post_l2_mask
    }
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
    let mut clade_cache = CladeProjectionCache::new(pvtax);
    let clade_profiles =
        build_chain_clade_profiles(pvtax, per_chain_tax_csr, num_chains, &mut clade_cache);
    let discordance = CrossChainDiscordanceMatrix::from_profiles(&clade_profiles);
    let clade_filter = ChainCladeFilterCtx {
        pvtax,
        profiles: &clade_profiles,
        discordance,
        has_any_dominant_depth: clade_profiles
            .iter()
            .any(ChainTaxonCladeProfile::has_dominant_depth),
    };
    let candidate_species = collect_candidate_species_union(per_chain_tax_csr);
    let mut cursors = [0usize; MAX_PAIRING_CHAINS];
    let mut chain_lists: [&[ChainTaxCandidate]; MAX_PAIRING_CHAINS] = [&[]; MAX_PAIRING_CHAINS];
    let mut resolved_vecs: Option<[Vec<ChainTaxCandidate>; MAX_PAIRING_CHAINS]> =
        matches!(strategy, ParalogPairingStrategy::OperonProximity { .. })
            .then(|| core::array::from_fn(|_| Vec::new()));
    let mut raw_max_subset = 0usize;

    for &tax_id in &candidate_species {
        if clade_cache.is_synthetic_or_vector(pvtax, tax_id) {
            continue;
        }
        let mut raw_mask = 0u16;
        let mut raw_count = 0usize;
        for (c_idx, csr) in per_chain_tax_csr.iter().enumerate().take(num_chains) {
            let found = csr
                .lookup_from(tax_id, &mut cursors[c_idx])
                .or_else(|| pvtax.and_then(|tax| lookup_lca_ancestor_candidate(csr, tax, tax_id)));
            if let Some(cands) = found {
                chain_lists[c_idx] = cands;
                raw_mask |= 1u16 << c_idx;
                raw_count += 1;
            } else if raw_count + (num_chains - 1 - c_idx) <= raw_max_subset {
                break;
            }
        }
        if raw_count < 2 {
            raw_max_subset = raw_max_subset.max(raw_count);
            continue;
        }
        let permitted_mask =
            clade_filter.filter_permitted_chains(&mut clade_cache, tax_id, raw_mask);
        let present_chains = permitted_mask.count_ones() as usize;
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
                    let resolved = resolve_candidate_operon_serial(meta_index, cand);
                    let (operon_ns, acc_rank) = match resolved {
                        Some(s) => (Some(s.namespace), s.serial),
                        None => (None, 0),
                    };
                    dst.push(ChainTaxCandidate {
                        operon_ns,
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

#[derive(Copy, Clone)]
struct PooledOperonEntry {
    serial: AccessionSerial,
    chain_idx: usize,
    canonical_rank: usize,
    cand: ChainTaxCandidate,
}

#[derive(Copy, Clone)]
struct RankedOperonTuple {
    span_diameter: u64,
    sum_pct: u32,
    sorted_seq_ids: [u32; MAX_PAIRING_CHAINS],
    canonical_chain_seq_ids: [u32; MAX_PAIRING_CHAINS],
    tuple: [ChainTaxCandidate; MAX_PAIRING_CHAINS],
}

impl RankedOperonTuple {
    #[inline]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.span_diameter
            .cmp(&other.span_diameter)
            .then_with(|| other.sum_pct.cmp(&self.sum_pct))
            .then_with(|| self.sorted_seq_ids.cmp(&other.sorted_seq_ids))
            .then_with(|| {
                self.canonical_chain_seq_ids
                    .cmp(&other.canonical_chain_seq_ids)
            })
    }
}

struct OperonCandidatePool {
    items: Vec<RankedOperonTuple>,
}

impl OperonCandidatePool {
    fn new() -> Self {
        Self {
            items: Vec::with_capacity(MAX_OPERON_CANDIDATE_TUPLES),
        }
    }

    #[inline]
    fn worst_span_if_full(&self) -> Option<u64> {
        (self.items.len() >= MAX_OPERON_CANDIDATE_TUPLES)
            .then(|| self.items.last().map_or(u64::MAX, |t| t.span_diameter))
    }

    fn insert(&mut self, cand: &RankedOperonTuple) {
        if self
            .items
            .iter()
            .any(|existing| existing.canonical_chain_seq_ids == cand.canonical_chain_seq_ids)
        {
            return;
        }
        let pos = self
            .items
            .binary_search_by(|existing| existing.cmp_key(cand))
            .unwrap_or_else(|p| p);
        if pos >= MAX_OPERON_CANDIDATE_TUPLES {
            return;
        }
        if self.items.len() == MAX_OPERON_CANDIDATE_TUPLES {
            self.items.pop();
        }
        self.items.insert(pos, *cand);
    }
}

fn dedup_operon_chain_lists(chain_lists: &[&[ChainTaxCandidate]]) -> Vec<Vec<ChainTaxCandidate>> {
    chain_lists
        .iter()
        .map(|&list| {
            let mut valid: Vec<ChainTaxCandidate> = list
                .iter()
                .copied()
                .filter(|c| c.operon_serial().is_some())
                .collect();
            valid.sort_unstable_by(|a, b| {
                a.seq_id
                    .get()
                    .cmp(&b.seq_id.get())
                    .then_with(|| b.pct_id.cmp(&a.pct_id))
                    .then_with(|| a.operon_ns.cmp(&b.operon_ns))
                    .then_with(|| a.acc_rank.cmp(&b.acc_rank))
            });
            valid.dedup_by_key(|c| c.seq_id);
            valid
        })
        .collect()
}

/// Computes a collision-free intrinsic chain ordering over each chain's complete deduplicated
/// ascending-`SeqId` candidate list (`INV-MUL-OPERON-PERMUTATION-INVARIANT-6`).
fn compute_canonical_chain_ranks(
    deduped: &[Vec<ChainTaxCandidate>],
) -> [usize; MAX_PAIRING_CHAINS] {
    let num_chains = deduped.len();
    let mut order: [usize; MAX_PAIRING_CHAINS] = core::array::from_fn(|i| i);
    order[..num_chains].sort_by(|&a, &b| {
        let la = &deduped[a];
        let lb = &deduped[b];
        for (ca, cb) in la.iter().zip(lb.iter()) {
            let ord = ca
                .seq_id
                .get()
                .cmp(&cb.seq_id.get())
                .then_with(|| ca.pct_id.cmp(&cb.pct_id));
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        la.len().cmp(&lb.len())
    });
    let mut canonical_rank = [0usize; MAX_PAIRING_CHAINS];
    for (rank, &chain_idx) in order[..num_chains].iter().enumerate() {
        canonical_rank[chain_idx] = rank;
    }
    canonical_rank
}

fn cap_window_chain_candidates(cands: &mut Vec<ChainTaxCandidate>) {
    if cands.len() > MAX_OPERON_WINDOW_CANDS_PER_CHAIN {
        let last_idx = cands.len() - 1;
        let first = cands[0];
        let last = cands[last_idx];
        let mid = &mut cands[1..last_idx];
        mid.sort_unstable_by(|a, b| {
            b.pct_id
                .cmp(&a.pct_id)
                .then_with(|| a.acc_rank.cmp(&b.acc_rank))
                .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
        });
        let keep_mid = MAX_OPERON_WINDOW_CANDS_PER_CHAIN - 2;
        let mut retained = Vec::with_capacity(MAX_OPERON_WINDOW_CANDS_PER_CHAIN);
        retained.push(first);
        retained.extend_from_slice(&mid[..keep_mid]);
        retained.push(last);
        *cands = retained;
    }
    cands.sort_unstable_by(|a, b| {
        b.pct_id
            .cmp(&a.pct_id)
            .then_with(|| a.acc_rank.cmp(&b.acc_rank))
            .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
    });
}

struct OperonWindowSearch<'a> {
    num_chains: usize,
    max_delta_u64: u64,
    first_seed: ChainTaxCandidate,
    canonical_rank: [usize; MAX_PAIRING_CHAINS],
    window_cands: &'a [Vec<ChainTaxCandidate>; MAX_PAIRING_CHAINS],
    assigned: [Option<ChainTaxCandidate>; MAX_PAIRING_CHAINS],
    nodes_visited: usize,
    pool: &'a mut OperonCandidatePool,
}

impl OperonWindowSearch<'_> {
    fn search(&mut self, assigned_count: usize) {
        if self.nodes_visited >= MAX_OPERON_SEARCH_NODES {
            return;
        }
        self.nodes_visited += 1;

        let mut ranks = [0u64; MAX_PAIRING_CHAINS];
        let mut r_len = 0usize;
        for cand in self.assigned[..self.num_chains].iter().flatten() {
            ranks[r_len] = cand.acc_rank;
            r_len += 1;
        }
        ranks[..r_len].sort_unstable();
        let cur_span = ranks[r_len - 1].saturating_sub(ranks[0]);
        if let Some(worst_span) = self.pool.worst_span_if_full()
            && cur_span > worst_span
        {
            return;
        }

        let rem = self.num_chains - assigned_count;
        let mut required_bridges = 0usize;
        for w in ranks[..r_len].windows(2) {
            let gap = w[1].saturating_sub(w[0]);
            if gap > self.max_delta_u64 {
                let bridges = usize::try_from((gap - 1) / self.max_delta_u64).unwrap_or(usize::MAX);
                required_bridges = required_bridges.saturating_add(bridges);
                if required_bridges > rem {
                    return;
                }
            }
        }

        if assigned_count == self.num_chains {
            self.record_complete_tuple(cur_span);
            return;
        }

        let Some(chosen_chain) = self.select_mrv_chain() else {
            return;
        };
        let cands = &self.window_cands[chosen_chain];
        for &cand in cands {
            if self.nodes_visited >= MAX_OPERON_SEARCH_NODES {
                break;
            }
            if self.is_seq_id_assigned(cand.seq_id) {
                continue;
            }
            self.assigned[chosen_chain] = Some(cand);
            self.search(assigned_count + 1);
            self.assigned[chosen_chain] = None;
        }
    }

    #[inline]
    fn is_seq_id_assigned(&self, seq_id: SeqId) -> bool {
        self.assigned[..self.num_chains]
            .iter()
            .flatten()
            .any(|c| c.seq_id == seq_id)
    }

    fn select_mrv_chain(&self) -> Option<usize> {
        let mut best_chain: Option<usize> = None;
        let mut best_key = (usize::MAX, usize::MAX);
        for c in 0..self.num_chains {
            if self.assigned[c].is_some() {
                continue;
            }
            let eligible = self.window_cands[c]
                .iter()
                .filter(|cand| !self.is_seq_id_assigned(cand.seq_id))
                .count();
            if eligible == 0 {
                return None;
            }
            let key = (eligible, self.canonical_rank[c]);
            if key < best_key {
                best_key = key;
                best_chain = Some(c);
            }
        }
        best_chain
    }

    fn record_complete_tuple(&mut self, span_diameter: u64) {
        let mut tuple = [self.first_seed; MAX_PAIRING_CHAINS];
        let mut sorted_seq_ids = [u32::MAX; MAX_PAIRING_CHAINS];
        let mut canonical_chain_seq_ids = [u32::MAX; MAX_PAIRING_CHAINS];
        let mut sum_pct = 0u32;
        for c in 0..self.num_chains {
            let Some(cand) = self.assigned[c] else {
                return;
            };
            tuple[c] = cand;
            let raw_id = cand.seq_id.get();
            sorted_seq_ids[c] = raw_id;
            canonical_chain_seq_ids[self.canonical_rank[c]] = raw_id;
            sum_pct += u32::from(cand.pct_id);
        }
        sorted_seq_ids[..self.num_chains].sort_unstable();
        self.pool.insert(&RankedOperonTuple {
            span_diameter,
            sum_pct,
            sorted_seq_ids,
            canonical_chain_seq_ids,
            tuple,
        });
    }
}

fn search_operon_component(
    comp: &[PooledOperonEntry],
    num_chains: usize,
    max_delta_u64: u64,
    first_seed: ChainTaxCandidate,
    canonical_rank: [usize; MAX_PAIRING_CHAINS],
    pool: &mut OperonCandidatePool,
) {
    let full_mask: u16 = if num_chains >= 16 {
        u16::MAX
    } else {
        (1u16 << num_chains) - 1
    };
    let max_span = u64::try_from(num_chains.saturating_sub(1))
        .unwrap_or(0)
        .saturating_mul(max_delta_u64);
    let mut window_cands: [Vec<ChainTaxCandidate>; MAX_PAIRING_CHAINS] =
        core::array::from_fn(|_| Vec::new());

    for start in 0..comp.len() {
        let anchor = comp[start];
        let min_serial = anchor.serial.serial;
        let max_serial = min_serial.saturating_add(max_span);

        let mut end = start;
        let mut mask = 1u16 << anchor.chain_idx;
        while end + 1 < comp.len() && comp[end + 1].serial.serial <= max_serial {
            end += 1;
            mask |= 1u16 << comp[end].chain_idx;
        }
        if mask != full_mask {
            if end + 1 == comp.len() {
                break;
            }
            continue;
        }

        for list in &mut window_cands[..num_chains] {
            list.clear();
        }
        window_cands[anchor.chain_idx].push(anchor.cand);
        for entry in &comp[start..=end] {
            if entry.chain_idx != anchor.chain_idx && entry.cand.seq_id != anchor.cand.seq_id {
                window_cands[entry.chain_idx].push(entry.cand);
            }
        }
        if window_cands[..num_chains].iter().any(Vec::is_empty) {
            continue;
        }
        for (c, list) in window_cands[..num_chains].iter_mut().enumerate() {
            if c != anchor.chain_idx {
                cap_window_chain_candidates(list);
            }
        }

        let mut assigned = [None; MAX_PAIRING_CHAINS];
        assigned[anchor.chain_idx] = Some(anchor.cand);
        let mut searcher = OperonWindowSearch {
            num_chains,
            max_delta_u64,
            first_seed,
            canonical_rank,
            window_cands: &window_cands,
            assigned,
            nodes_visited: 0,
            pool,
        };
        searcher.search(1);
    }
}

fn extract_disjoint_operon_tuples(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    max_delta: u32,
    first_seed: ChainTaxCandidate,
    winning: &mut WinningParalogSet,
) -> usize {
    let num_chains = chain_lists.len();
    if !(2..=MAX_PAIRING_CHAINS).contains(&num_chains) || max_delta == 0 {
        return 0;
    }
    let max_delta_u64 = u64::from(max_delta);
    let n_chains_u32 = u32::try_from(num_chains).unwrap_or(1).max(1);
    let deduped = dedup_operon_chain_lists(chain_lists);
    if deduped.iter().any(Vec::is_empty) {
        return 0;
    }
    let canonical_rank = compute_canonical_chain_ranks(&deduped);

    let total_entries: usize = deduped.iter().map(Vec::len).sum();
    let mut pooled = Vec::with_capacity(total_entries);
    for (chain_idx, list) in deduped.iter().enumerate() {
        let c_rank = canonical_rank[chain_idx];
        for &cand in list {
            if let Some(serial) = cand.operon_serial() {
                pooled.push(PooledOperonEntry {
                    serial,
                    chain_idx,
                    canonical_rank: c_rank,
                    cand,
                });
            }
        }
    }
    pooled.sort_unstable_by(|a, b| {
        a.serial
            .namespace
            .cmp(&b.serial.namespace)
            .then_with(|| a.serial.serial.cmp(&b.serial.serial))
            .then_with(|| a.cand.seq_id.get().cmp(&b.cand.seq_id.get()))
            .then_with(|| b.cand.pct_id.cmp(&a.cand.pct_id))
            .then_with(|| a.canonical_rank.cmp(&b.canonical_rank))
    });

    let full_mask: u16 = if num_chains >= 16 {
        u16::MAX
    } else {
        (1u16 << num_chains) - 1
    };
    let mut pool = OperonCandidatePool::new();
    let mut comp_start = 0usize;
    while comp_start < pooled.len() {
        let mut comp_end = comp_start;
        let mut comp_mask = 1u16 << pooled[comp_start].chain_idx;
        while comp_end + 1 < pooled.len() {
            let prev = pooled[comp_end].serial;
            let next = pooled[comp_end + 1].serial;
            if prev.namespace == next.namespace
                && next.serial.saturating_sub(prev.serial) <= max_delta_u64
            {
                comp_end += 1;
                comp_mask |= 1u16 << pooled[comp_end].chain_idx;
            } else {
                break;
            }
        }
        if comp_mask == full_mask {
            search_operon_component(
                &pooled[comp_start..=comp_end],
                num_chains,
                max_delta_u64,
                first_seed,
                canonical_rank,
                &mut pool,
            );
        }
        comp_start = comp_end + 1;
    }

    let mut used_seq_ids: Vec<SeqId> =
        Vec::with_capacity(MAX_OPERON_TUPLES_PER_SPECIES * num_chains);
    let mut emitted = 0usize;
    for item in pool.items {
        let active = &item.tuple[..num_chains];
        if active.iter().any(|c| used_seq_ids.contains(&c.seq_id)) {
            continue;
        }
        used_seq_ids.extend(active.iter().map(|c| c.seq_id));
        let mean_pct = u8::try_from(item.sum_pct / n_chains_u32).unwrap_or(100);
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
    let Some(pr) = prev_cand.and_then(|pc| resolve_optional_operon_serial(pc, lazy_meta)) else {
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
            let dist_a = resolve_optional_operon_serial(a, lazy_meta)
                .and_then(|s| s.distance(pr))
                .unwrap_or(u64::MAX);
            let dist_b = resolve_optional_operon_serial(b, lazy_meta)
                .and_then(|s| s.distance(pr))
                .unwrap_or(u64::MAX);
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
