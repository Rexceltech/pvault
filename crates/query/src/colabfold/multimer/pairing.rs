//! Taxonomic Intersection, Sub-Order LCA Climb & Paralog / Operon Pairing (`pvault_query::colabfold::multimer::pairing`).

use super::super::{
    ChainQuery, ColabFoldChainPlan, DEFAULT_MAX_CLUSTERS, MAX_COLABFOLD_MSA_ROWS,
    MAX_PAIRING_CHAINS, MultiClusterMsaQuery, MultimerPairCoverage, PairedMsaQuery,
    ParalogPairingStrategy, VaultColabFoldExt, build_cluster_expansion_pssm,
};
use super::clade_purity::{
    ChainTaxonCladeProfile, CladeProjectionCache, CrossChainDiscordanceMatrix,
    is_sub_order_lca_tax_id, is_synthetic_or_vector_tax_id,
};
use super::{
    MAX_ALT_CANDIDATES_PER_CHAIN, MAX_CANDIDATE_TUPLES_PER_SPECIES, MAX_OPERON_TUPLES_PER_SPECIES,
};
use crate::reader::VaultReader;
use crate::reader::search::TransitiveClusterHit;
use pvault_core::search::QueryPssmProfile;
use pvault_core::types::{ClusterId, RawClusterMeta, SeqId, SequenceDelta, TaxId};
use pvault_storage::backend::VaultStorage;
use std::collections::HashMap;
use std::num::NonZeroU32;

/// Default maximum chromosomal accession serial gap (`<= 20`, Ovchinnikov et al. 2014, *eLife* 3:e02030)
/// used when evaluating prokaryotic operon proximity under `ParalogPairingStrategy::BestIdentity`
/// and as the cross-surface default for `ParalogPairingStrategy::OperonProximity`.
pub const DEFAULT_OPERON_MAX_RANK_DELTA: NonZeroU32 = NonZeroU32::MIN.saturating_add(19);

/// Upper bound (`2^45 = 35,184,372,088,832`) on raw serial values inside `AccessionSerial`.
/// Strictly exceeds `UniProt10Trembl`'s maximum (`26,114,669,568,000`) and accommodates up to 13
/// decimal digits for `RefSeqNp`/`RefSeqYp` while mathematically guaranteeing
/// `abs_diff >= 2^56 - (2^45 - 1) > 2^56 - 2^45` across every pair of disjoint namespaces in
/// [`AccessionSerial::to_encoded_u64`].
const MAX_ACCESSION_SERIAL_EXCLUSIVE: u64 = 1u64 << 45;

/// NCBI `TaxId` for superkingdom/domain `Bacteria`.
const TAX_ID_BACTERIA: u32 = 2;

/// NCBI `TaxId` for superkingdom/domain `Archaea`.
const TAX_ID_ARCHAEA: u32 = 2_157;

/// Maximum per-chain deduplicated candidates retained within a single operon anchor window
/// (preserving minimum-serial and maximum-serial endpoints alongside top-`pct_id` bridges).
const MAX_OPERON_WINDOW_CANDS_PER_CHAIN: usize = 8;

/// Hard per-anchor MRV search node budget preventing $O(8^M)$ blowup up to `MAX_PAIRING_CHAINS = 16`.
const MAX_OPERON_SEARCH_NODES: usize = 4_096;

/// Hard per-species retained candidate operon tuple pool bound (`INV-MUL-OPERON-PERMUTATION-INVARIANT-6`).
const MAX_OPERON_CANDIDATE_TUPLES: usize = 64;

/// Hard node budget for bounded canonical disjoint-`SeqId` primary/BSR backtracking (`INV-PARALOG-SCORE-4`).
pub(super) const MAX_DISJOINT_ASSIGN_NODES: usize = 4_096;

/// Maximum per-slot equal-`pct_id` plateau size retained for prokaryotic operon tie-breaking (`INV-PARALOG-SCORE-4`).
const MAX_OPERON_TIE_PLATEAU: usize = 16;

/// Disjoint authentic chromosomal-order protein accession serial namespaces (`CRIT-07`,
/// `INV-MUL-UNIPROT-GRAMMAR-ADT-5`).
///
/// Explicitly EXCLUDES non-chromosomal / global-archive namespaces (`WP_` `RefSeq` non-redundant
/// clusters, `UPI` `UniParc`, `UniProt6Opq` legacy `[OPQ]` Swiss-Prot/TrEMBL accessions, `XP_`/`AP_`/`ZP_`,
/// and vault-wide `FallbackRank`).
///
/// Non-zero `u8` discriminants (`1..=6`) give `Option<AccessionSerialNamespace>` a 1-byte niche
/// representation, keeping `ChainTaxCandidate` at exactly 24 bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(super) enum AccessionSerialNamespace {
    /// 6-character `UniProtKB`/`TrEMBL` `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]` (`A0A000`, `B0ZZZ9`).
    UniProt6Standard = 1,
    /// 10-character `UniProtKB`/`TrEMBL` `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){2}` (`A0A023GPI8`).
    UniProt10Trembl = 2,
    /// NCBI `RefSeq` curated chromosomal protein serial `NP_<digits>` (`NP_414542.1`).
    RefSeqNp = 3,
    /// NCBI `RefSeq` prokaryotic/organellar chromosomal protein serial `YP_<digits>` (`YP_000001.1`).
    RefSeqYp = 4,
    /// INSDC (GenBank/ENA/DDBJ) 3-letter + 5-digit chromosomal protein ID `[A-Z]{3}[0-9]{5}` (`AAA12345`).
    Insdc3Plus5 = 5,
    /// INSDC (GenBank/ENA/DDBJ) 3-letter + 7-digit WGS chromosomal protein ID `[A-Z]{3}[0-9]{7}` (`KAA1234567`).
    Insdc3Plus7 = 6,
}

const _: () = assert!(core::mem::size_of::<Option<AccessionSerialNamespace>>() == 1);

/// Closed taxonomy eligibility predicate for prokaryotic chromosomal operon proximity (`CRIT-07`, `B2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum OperonTaxonomyEligibility {
    /// Confirmed `Bacteria` (`TaxId(2)`) or `Archaea` (`TaxId(2157)`) via `tax.pvtax`.
    ProkaryoticConfirmed = 1,
    /// Companion `tax.pvtax` side-table is absent: fail closed (`B2`) so eukaryotic or unknown-clade
    /// paralogs can NEVER enter prokaryotic chromosomal operon serial proximity arithmetic.
    TaxonomyRequiredForOperon = 2,
    /// Confirmed non-prokaryotic (`Eukaryota`, `Viruses`, synthetic, or unconfirmed under attached `tax.pvtax`):
    /// chromosomal operon pairing is strictly forbidden.
    NonProkaryoticForbidden = 3,
}

const _: () = assert!(core::mem::size_of::<Option<OperonTaxonomyEligibility>>() == 1);

impl OperonTaxonomyEligibility {
    /// Returns `true` iff prokaryotic operon proximity arithmetic is confirmed safe for this taxon.
    #[inline]
    #[must_use]
    pub(super) const fn is_eligible(self) -> bool {
        matches!(self, Self::ProkaryoticConfirmed)
    }
}

/// Evaluates [`OperonTaxonomyEligibility`] for `tax_id` using `TaxPvtaxView::superkingdom_tax_id`,
/// failing closed to [`OperonTaxonomyEligibility::TaxonomyRequiredForOperon`] whenever `tax.pvtax`
/// is not attached (`CRIT-07`, `B2`).
#[inline]
#[must_use]
pub(super) fn classify_operon_taxonomy_eligibility(
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    tax_id: TaxId,
) -> OperonTaxonomyEligibility {
    let Some(tax) = pvtax else {
        return OperonTaxonomyEligibility::TaxonomyRequiredForOperon;
    };
    if tax_id.get() >= pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE {
        return OperonTaxonomyEligibility::NonProkaryoticForbidden;
    }
    match tax.superkingdom_tax_id(tax_id).map(TaxId::get) {
        Some(TAX_ID_BACTERIA | TAX_ID_ARCHAEA) => OperonTaxonomyEligibility::ProkaryoticConfirmed,
        _ => OperonTaxonomyEligibility::NonProkaryoticForbidden,
    }
}

/// Cohesive per-species paralog pairing context bundling strategy, prokaryotic taxonomy gate,
/// and optional lazy `MetadataIndex` for chromosomal accession resolution.
#[derive(Copy, Clone)]
pub(super) struct SpeciesPairingCtx<'a> {
    pub(super) strategy: ParalogPairingStrategy,
    pub(super) operon_gate: OperonTaxonomyEligibility,
    pub(super) lazy_meta: Option<&'a pvault_storage::metadata::MetadataIndex>,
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

    /// Encodes this [`AccessionSerial`] as a namespace-tagged `u64` (`(namespace as u64) << 56 | serial`),
    /// preserving exact `abs_diff` within each chromosomal namespace while mathematically guaranteeing
    /// `abs_diff >= 2^56 - (2^45 - 1) > 2^56 - 2^45` across every pair of disjoint namespaces.
    #[inline]
    #[must_use]
    pub(super) const fn to_encoded_u64(self) -> u64 {
        ((self.namespace as u64) << 56) | self.serial
    }
}

/// Closed 1-byte classification distinguishing native/full-length multi-domain host orthologs
/// from partial host fragments (`centroid_len > 2 * query_len && mem_cov < 80`) that carry elevated
/// risk of aligning strictly outside an excised query domain window (`size_of::<Option<_>>() == 1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(super) enum CandidateHostSpanClass {
    /// Native-length cluster (`centroid_len <= 2 * query_len`) or full-length host ortholog (`mem_cov >= 80`).
    NativeOrFullHost = 1,
    /// Partial member on a multi-domain host cluster (`centroid_len > 2 * query_len && mem_cov < 80`).
    PartialHostFragment = 2,
}

const _: () = assert!(core::mem::size_of::<Option<CandidateHostSpanClass>>() == 1);

/// Minimum centroid coverage (`80%`) classifying a multi-domain host cluster member as a full-length
/// ortholog rather than a partial domain fragment (`CandidateHostSpanClass::NativeOrFullHost`).
const FULL_HOST_MIN_MEM_COV: u16 = 80;

impl CandidateHostSpanClass {
    #[inline]
    #[must_use]
    pub(super) const fn classify(query_len: u16, centroid_len: u16, mem_cov: u16) -> Self {
        if centroid_len > query_len.saturating_mul(2) && mem_cov < FULL_HOST_MIN_MEM_COV {
            Self::PartialHostFragment
        } else {
            Self::NativeOrFullHost
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_native_or_full_host(self) -> bool {
        matches!(self, Self::NativeOrFullHost)
    }
}

/// Candidate homolog metadata gathered before rANS decoding during multimer pairing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ChainTaxCandidate {
    pub(super) seq_id: SeqId,
    pub(super) cluster_id: ClusterId,
    pub(super) pct_id: u8,
    pub(super) mem_cov: u8,
    pub(super) host_span_class: CandidateHostSpanClass,
    pub(super) operon_ns: Option<AccessionSerialNamespace>,
    pub(super) acc_rank: u64,
}

const _: () = assert!(core::mem::size_of::<ChainTaxCandidate>() == 24);
const _: () = assert!(core::mem::size_of::<Option<ChainTaxCandidate>>() == 24);

impl ChainTaxCandidate {
    #[inline]
    pub(super) const fn without_operon_serial(
        seq_id: SeqId,
        cluster_id: ClusterId,
        pct_id: u8,
    ) -> Self {
        Self::with_host_span_cov(
            seq_id,
            cluster_id,
            pct_id,
            CandidateHostSpanClass::NativeOrFullHost,
            100,
        )
    }

    #[inline]
    pub(super) const fn with_host_span_cov(
        seq_id: SeqId,
        cluster_id: ClusterId,
        pct_id: u8,
        host_span_class: CandidateHostSpanClass,
        mem_cov: u8,
    ) -> Self {
        Self {
            seq_id,
            cluster_id,
            pct_id,
            mem_cov,
            host_span_class,
            operon_ns: None,
            acc_rank: 0,
        }
    }

    #[inline]
    pub(super) const fn is_native_or_full_host(&self) -> bool {
        self.host_span_class.is_native_or_full_host()
    }

    /// Canonical descending priority order within a chain/species slot:
    /// `(host_span_class == NativeOrFullHost desc, pct_id desc, mem_cov desc, seq_id asc)`.
    #[inline]
    pub(super) fn cmp_slot_priority_desc(&self, other: &Self) -> std::cmp::Ordering {
        other
            .is_native_or_full_host()
            .cmp(&self.is_native_or_full_host())
            .then_with(|| other.pct_id.cmp(&self.pct_id))
            .then_with(|| other.mem_cov.cmp(&self.mem_cov))
            .then_with(|| self.seq_id.get().cmp(&other.seq_id.get()))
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
const fn decode_uniprot_chromosomal_stem(s: &str) -> Option<AccessionSerial> {
    let b = s.as_bytes();
    if b.len() == 6 {
        // Explicitly reject opaque 6-char `[OPQ][0-9][A-Z0-9]{3}[0-9]` legacy Swiss-Prot/TrEMBL accessions (`CRIT-07`).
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
        // Official 10-char TrEMBL `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){2}`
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

/// Decodes INSDC (GenBank/ENA/DDBJ) chromosomal protein accessions (`[A-Z]{3}[0-9]{5}` and
/// `[A-Z]{3}[0-9]{7}`) via exact mixed-radix encoding so cross-prefix accessions never collide
/// while `AAA99999 -> AAB00000` rolls over with exact distance `1`.
#[inline]
fn decode_insdc_chromosomal_stem(s: &str) -> Option<AccessionSerial> {
    let b = s.as_bytes();
    let (ns, radix) = match b.len() {
        8 => (AccessionSerialNamespace::Insdc3Plus5, 100_000u64),
        10 => (AccessionSerialNamespace::Insdc3Plus7, 10_000_000u64),
        _ => return None,
    };
    let (Some(p0), Some(p1), Some(p2)) =
        (alpha_base26(b[0]), alpha_base26(b[1]), alpha_base26(b[2]))
    else {
        return None;
    };
    let digits = &s[3..];
    if !digits.bytes().all(|d| d.is_ascii_digit()) {
        return None;
    }
    let num = digits.parse::<u64>().ok()?;
    let prefix_val = (p0 * 26 + p1) * 26 + p2;
    AccessionSerial::new(ns, prefix_val * radix + num)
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
fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.as_bytes().get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix.as_bytes())
        .then(|| &s[prefix.len()..])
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

/// Extracts a namespace-tagged authentic chromosomal/operon serial ([`AccessionSerial`]) from a raw
/// protein accession (`CRIT-07`, `INV-MUL-UNIPROT-GRAMMAR-ADT-5`).
///
/// 1. Strips `/start-end` domain coordinates, pipe-delimited database wrappers (`sp|`, `tr|`, `gb|`,
///    `ref|`, `emb|`, `dbj|`, including trailing pipes such as `gb|AAA12345.1|`), `.version` suffixes,
///    and `UniRef{100,90,50}_` cluster wrappers.
/// 2. Explicitly rejects non-chromosomal / global-archive namespaces (`WP_`, `UPI`, `XP_`, `AP_`, `ZP_`,
///    and opaque 6-character `[OPQ]` `UniProtKB` accessions), returning `None`.
/// 3. Decodes strictly authentic chromosomal-order protein serials:
///    - `RefSeqNp` (`NP_<digits>`) and `RefSeqYp` (`YP_<digits>`);
///    - `UniProt6Standard` (`[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]`) and `UniProt10Trembl`
///      (`[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){2}`) via exact positional mixed-radix;
///    - INSDC `Insdc3Plus5` (`[A-Z]{3}[0-9]{5}`) and `Insdc3Plus7` (`[A-Z]{3}[0-9]{7}`).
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

    for wrapper in crate::colabfold::UNIREF_WRAPPER_PREFIXES {
        if let Some(rest) = strip_ascii_prefix_ignore_case(s, wrapper)
            && !rest.is_empty()
        {
            s = rest;
            break;
        }
    }

    // Explicitly reject non-chromosomal / global-archive accession namespaces (`CRIT-07`).
    for rejected in ["WP_", "UPI", "XP_", "AP_", "ZP_"] {
        if strip_ascii_prefix_ignore_case(s, rejected).is_some() {
            return None;
        }
    }

    // Authentic RefSeq chromosomal protein namespaces (`NP_`, `YP_`).
    for (prefix, ns) in [
        ("NP_", AccessionSerialNamespace::RefSeqNp),
        ("YP_", AccessionSerialNamespace::RefSeqYp),
    ] {
        if let Some(rest) = strip_ascii_prefix_ignore_case(s, prefix)
            && !rest.is_empty()
        {
            let digits = strip_isoform_suffix(rest);
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                let val = digits.parse::<u64>().ok()?;
                return AccessionSerial::new(ns, val);
            }
            return None;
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

    if let Some(uniprot_serial) = decode_uniprot_chromosomal_stem(s) {
        return Some(uniprot_serial);
    }

    decode_insdc_chromosomal_stem(s)
}

/// Resolves the namespace-tagged operon proximity key ([`AccessionSerial`]) strictly from authentic
/// chromosomal accession namespaces via [`extract_accession_serial`] (`CRIT-07`).
///
/// Never falls back to vault-wide `accession_rank`.
#[inline]
#[must_use]
pub(super) fn resolve_operon_serial(
    _accession_rank: Option<u32>,
    accession: &str,
) -> Option<AccessionSerial> {
    extract_accession_serial(accession)
}

/// Extracts a namespace-tagged chromosomal/operon serial integer from a raw protein accession
/// (`CRIT-07`), delegating strictly to [`extract_accession_serial`] and
/// [`AccessionSerial::to_encoded_u64`].
#[inline]
#[must_use]
pub fn extract_accession_numeric_id(accession: &str) -> Option<u64> {
    extract_accession_serial(accession).map(AccessionSerial::to_encoded_u64)
}

/// Resolves the namespace-tagged numeric operon proximity key strictly from authentic chromosomal
/// accession namespaces (`CRIT-07`), never falling back to vault-wide `accession_rank`.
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
                .then_with(|| a.cand.cmp_slot_priority_desc(&b.cand))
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

/// Precomputed chain-to-unique-sequence grouping and suffix multiplicities for $O(U)$ Stage-2
/// species intersection and permutation-invariant `Greedy`/`Complete` early exit
/// (`INV-CF-CHAIN-PLAN-DEDUP-4`, `INV-PARALOG-SCORE-4`).
#[derive(Copy, Clone, Debug)]
pub(super) struct ChainGroupingPlan {
    pub(super) num_chains: usize,
    pub(super) num_unique: usize,
    pub(super) unique_chain_masks: [u32; MAX_PAIRING_CHAINS],
    pub(super) unique_multiplicities: [usize; MAX_PAIRING_CHAINS],
    pub(super) remaining_chains_after: [usize; MAX_PAIRING_CHAINS],
    pub(super) intrinsic_unique_ranks: Option<[usize; MAX_PAIRING_CHAINS]>,
}

impl ChainGroupingPlan {
    pub(super) fn identity(num_chains: usize) -> Self {
        let clamped = num_chains.min(MAX_PAIRING_CHAINS);
        let mut unique_chain_masks = [0u32; MAX_PAIRING_CHAINS];
        let mut unique_multiplicities = [0usize; MAX_PAIRING_CHAINS];
        let mut remaining_chains_after = [0usize; MAX_PAIRING_CHAINS];
        for c in 0..clamped {
            unique_chain_masks[c] = 1u32 << c;
            unique_multiplicities[c] = 1;
            remaining_chains_after[c] = clamped.saturating_sub(1 + c);
        }
        Self {
            num_chains: clamped,
            num_unique: clamped,
            unique_chain_masks,
            unique_multiplicities,
            remaining_chains_after,
            intrinsic_unique_ranks: None,
        }
    }

    pub(super) fn from_chain_plan_with_queries(
        plan: &ColabFoldChainPlan,
        chains: &[ChainQuery<'_>],
    ) -> Self {
        let num_chains = plan.chain_count().min(MAX_PAIRING_CHAINS);
        let num_unique = plan.unique_chain_count().min(MAX_PAIRING_CHAINS);
        let mut unique_chain_masks = [0u32; MAX_PAIRING_CHAINS];
        let mut unique_multiplicities = [0usize; MAX_PAIRING_CHAINS];
        for entry in plan.entries().iter().take(num_chains) {
            if entry.unique_seq_idx < num_unique {
                unique_chain_masks[entry.unique_seq_idx] |= 1u32 << entry.chain_idx;
                unique_multiplicities[entry.unique_seq_idx] += 1;
            }
        }
        let mut remaining_chains_after = [0usize; MAX_PAIRING_CHAINS];
        let mut suffix = 0usize;
        for u in (0..num_unique).rev() {
            remaining_chains_after[u] = suffix;
            suffix += unique_multiplicities[u];
        }
        let unique_reps = plan.unique_rep_chain_indices();
        let mut order: [usize; MAX_PAIRING_CHAINS] = core::array::from_fn(|i| i);
        order[..num_unique].sort_unstable_by(|&a, &b| {
            let seq_a = chains[unique_reps[a]].residues;
            let seq_b = chains[unique_reps[b]].residues;
            seq_a.len().cmp(&seq_b.len()).then_with(|| seq_a.cmp(seq_b))
        });
        let mut intrinsic_ranks = [0usize; MAX_PAIRING_CHAINS];
        for (rank, &u_idx) in order[..num_unique].iter().enumerate() {
            intrinsic_ranks[u_idx] = rank;
        }
        Self {
            num_chains,
            num_unique,
            unique_chain_masks,
            unique_multiplicities,
            remaining_chains_after,
            intrinsic_unique_ranks: Some(intrinsic_ranks),
        }
    }
}

/// Maps active unique-sequence slots (`0..active_unique_count`) back onto original chain masks
/// and multiplicities so paralog/operon selection runs strictly on distinct sequences and expands
/// symmetrically onto identical chain copies (`INV-CF-CHAIN-PLAN-DEDUP-4`).
#[derive(Copy, Clone)]
struct SpeciesExpansionMap {
    num_chains: usize,
    active_unique_count: usize,
    present_chains: u8,
    present_chain_mask: u32,
    slot_chain_masks: [u32; MAX_PAIRING_CHAINS],
    slot_multiplicities: [u32; MAX_PAIRING_CHAINS],
    slot_intrinsic_ranks: Option<[usize; MAX_PAIRING_CHAINS]>,
}

impl SpeciesExpansionMap {
    fn empty(num_chains: usize) -> Self {
        Self {
            num_chains: num_chains.min(MAX_PAIRING_CHAINS),
            active_unique_count: 0,
            present_chains: 0,
            present_chain_mask: 0,
            slot_chain_masks: [0u32; MAX_PAIRING_CHAINS],
            slot_multiplicities: [0u32; MAX_PAIRING_CHAINS],
            slot_intrinsic_ranks: None,
        }
    }

    #[cfg(test)]
    fn identity_complete(num_chains: usize) -> Self {
        let clamped = num_chains.min(MAX_PAIRING_CHAINS);
        let present_chain_mask = if clamped >= 32 {
            u32::MAX
        } else {
            (1u32 << clamped) - 1
        };
        let mut slot_chain_masks = [0u32; MAX_PAIRING_CHAINS];
        let mut slot_multiplicities = [0u32; MAX_PAIRING_CHAINS];
        for c in 0..clamped {
            slot_chain_masks[c] = 1u32 << c;
            slot_multiplicities[c] = 1;
        }
        Self {
            num_chains: clamped,
            active_unique_count: clamped,
            present_chains: u8::try_from(clamped).unwrap_or(u8::MAX),
            present_chain_mask,
            slot_chain_masks,
            slot_multiplicities,
            slot_intrinsic_ranks: None,
        }
    }

    #[inline]
    fn populate_active<'a>(
        &mut self,
        grouping: &ChainGroupingPlan,
        permitted_unique_mask: u32,
        unique_lists: &[&'a [ChainTaxCandidate]; MAX_PAIRING_CHAINS],
        active_unique_lists: &mut [&'a [ChainTaxCandidate]; MAX_PAIRING_CHAINS],
    ) {
        let mut active_unique_count = 0usize;
        let mut present_chain_mask = 0u32;
        let mut slot_iranks = [0usize; MAX_PAIRING_CHAINS];
        for u_idx in 0..grouping.num_unique {
            if (permitted_unique_mask & (1u32 << u_idx)) != 0 {
                let mask = grouping.unique_chain_masks[u_idx];
                active_unique_lists[active_unique_count] = unique_lists[u_idx];
                self.slot_chain_masks[active_unique_count] = mask;
                self.slot_multiplicities[active_unique_count] =
                    u32::try_from(grouping.unique_multiplicities[u_idx]).unwrap_or(1);
                if let Some(iranks) = grouping.intrinsic_unique_ranks {
                    slot_iranks[active_unique_count] = iranks[u_idx];
                }
                present_chain_mask |= mask;
                active_unique_count += 1;
            }
        }
        self.num_chains = grouping.num_chains;
        self.active_unique_count = active_unique_count;
        self.present_chain_mask = present_chain_mask;
        self.present_chains = u8::try_from(present_chain_mask.count_ones()).unwrap_or(u8::MAX);
        self.slot_intrinsic_ranks = grouping.intrinsic_unique_ranks.map(|_| slot_iranks);
    }

    /// Expands an `active_unique_count`-slot tuple into `dst[..self.num_chains]`, avoiding
    /// 768-byte full-`MAX_PAIRING_CHAINS` zeroing on typical 2–8 chain complexes.
    #[inline]
    fn expand_tuple_into(
        &self,
        active_tuple: &[ChainTaxCandidate],
        dst: &mut [Option<ChainTaxCandidate>],
    ) -> u8 {
        debug_assert_eq!(dst.len(), self.num_chains);
        dst.fill(None);
        let mut sum_pct = 0u32;
        for (slot, &cand) in active_tuple
            .iter()
            .enumerate()
            .take(self.active_unique_count)
        {
            let mut mask = self.slot_chain_masks[slot];
            while mask != 0 {
                let c_idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if c_idx < self.num_chains {
                    dst[c_idx] = Some(cand);
                }
            }
            sum_pct += u32::from(cand.pct_id) * self.slot_multiplicities[slot];
        }
        let denom = u32::from(self.present_chains).max(1);
        u8::try_from(sum_pct / denom).unwrap_or(100)
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct WinningSpeciesMeta {
    pub(super) tax_id: TaxId,
    pub(super) mean_pct_id: u8,
    pub(super) present_chains: u8,
    pub(super) present_chain_mask: u32,
    pub(super) tuple_idx: u32,
}

/// Flat strided 1D arena holding the winning `M`-chain [`Option<ChainTaxCandidate>`] tuples across species.
pub(super) struct WinningParalogSet {
    num_chains: usize,
    pub(super) species: Vec<WinningSpeciesMeta>,
    candidates_arena: Vec<Option<ChainTaxCandidate>>,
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
    pub(super) fn push_tuple(
        &mut self,
        tax_id: TaxId,
        mean_pct_id: u8,
        present_chains: u8,
        present_chain_mask: u32,
        tuple: &[Option<ChainTaxCandidate>],
    ) {
        debug_assert_eq!(tuple.len(), self.num_chains);
        let tuple_idx = self.species.len() as u32;
        self.species.push(WinningSpeciesMeta {
            tax_id,
            mean_pct_id,
            present_chains,
            present_chain_mask,
            tuple_idx,
        });
        self.candidates_arena.extend_from_slice(tuple);
    }

    #[inline]
    pub(super) fn tuple_slice(&self, tuple_idx: u32) -> &[Option<ChainTaxCandidate>] {
        let start = (tuple_idx as usize) * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct AmbiguousSpeciesMeta {
    pub(super) tax_id: TaxId,
    pub(super) best_mean_pct_id: u8,
    pub(super) present_chains: u8,
    pub(super) present_chain_mask: u32,
    pub(super) species_idx: u32,
}

/// Flat 1D CSR arena buffering up to [`MAX_CANDIDATE_TUPLES_PER_SPECIES`] candidate tuples per
/// ambiguous multi-paralog species for Stage-3 inter-chain PMI disambiguation (`INV-MULTIMER-FLAT-CSR-3`).
pub(super) struct AmbiguousSpeciesCsr {
    num_chains: usize,
    pub(super) species: Vec<AmbiguousSpeciesMeta>,
    tuple_offsets: Vec<u32>,
    pub(super) tuple_mean_pct_ids: Vec<u8>,
    candidates_arena: Vec<Option<ChainTaxCandidate>>,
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
    pub(super) fn push_species_flat_tuples(
        &mut self,
        tax_id: TaxId,
        present_chains: u8,
        present_chain_mask: u32,
        flat_tuples: &[Option<ChainTaxCandidate>],
        means: &[u8],
    ) {
        if means.is_empty() {
            return;
        }
        debug_assert_eq!(flat_tuples.len(), means.len() * self.num_chains);
        let species_idx = self.species.len() as u32;
        let best_mean_pct_id = means.iter().copied().max().unwrap_or(0);
        self.species.push(AmbiguousSpeciesMeta {
            tax_id,
            best_mean_pct_id,
            present_chains,
            present_chain_mask,
            species_idx,
        });
        self.tuple_mean_pct_ids.extend_from_slice(means);
        self.candidates_arena.extend_from_slice(flat_tuples);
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
    pub(super) fn tuple_slice(&self, tuple_idx: usize) -> &[Option<ChainTaxCandidate>] {
        let start = tuple_idx * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

pub(super) fn build_unique_tax_csrs_and_pssms<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    meta_index: &pvault_storage::metadata::MetadataIndex,
    query: &PairedMsaQuery<'_>,
    chain_plan: &ColabFoldChainPlan,
    precomputed_hits: Option<&[&[TransitiveClusterHit]]>,
    precomputed_pssms: &[Option<&QueryPssmProfile>],
) -> (Vec<ChainTaxCsr>, Vec<Option<QueryPssmProfile>>) {
    let unique_reps = chain_plan.unique_rep_chain_indices();
    let mut unique_tax_csr = Vec::with_capacity(unique_reps.len());
    let mut owned_pssms = Vec::with_capacity(unique_reps.len());
    let max_clusters = usize::from(query.max_clusters_per_chain.get());

    for &rep_idx in unique_reps {
        let chain = &query.chains[rep_idx];
        let owned_hits;
        let hits_slice: &[TransitiveClusterHit] =
            if let Some(existing) = precomputed_hits.and_then(|s| s.get(rep_idx)).copied() {
                &existing[..existing.len().min(max_clusters)]
            } else {
                // Unified onto canonical `search_chain_homologous_clusters` (`select_column_balanced_clusters`
                // SSOT, `INV-COLABFOLD-CHAIN-CACHE-1`) so standalone `PairedOnly` and direct
                // `synthesize_paired_msa` match `UnpairedOnly` / `UnpairedAndPaired` cluster selection 100%.
                let mut q_spec = MultiClusterMsaQuery::new(chain.header, chain.residues);
                q_spec.min_centroid_pct_id = query.min_centroid_pct_id;
                q_spec.max_clusters = query.max_clusters_per_chain;
                q_spec.pass_mode = query.pass_mode;
                owned_hits = reader
                    .search_chain_homologous_clusters(&q_spec)
                    .unwrap_or_default();
                owned_hits.as_slice()
            };
        let pssm_opt = if precomputed_pssms.get(rep_idx).copied().flatten().is_some() {
            None
        } else {
            let unconstrained = crate::reader::ClusterFacetFilter::default();
            build_cluster_expansion_pssm(reader, chain.residues, hits_slice, &[], &unconstrained)
        };
        owned_pssms.push(pssm_opt);

        let query_len = u16::try_from(chain.residues.len()).unwrap_or(u16::MAX);
        unique_tax_csr.push(build_chain_tax_csr_from_input(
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
    (unique_tax_csr, owned_pssms)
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
    meta: &RawClusterMeta,
    cluster_id: ClusterId,
    header_exact_sid: Option<SeqId>,
    hit_qid: u16,
    hit_qcov: u16,
) -> Option<ChainTaxCandidate> {
    if let Some(ex_sid) = header_exact_sid
        && meta.seq_id_range().contains(&ex_sid.get())
    {
        return Some(ChainTaxCandidate::without_operon_serial(
            ex_sid, cluster_id, 100,
        ));
    }
    if hit_qid >= 95
        && hit_qcov >= 80
        && let Some(cent_sid) = SeqId::new(meta.first_seq_id)
    {
        return Some(ChainTaxCandidate::without_operon_serial(
            cent_sid,
            cluster_id,
            u8::try_from(hit_qid.min(100)).unwrap_or(100),
        ));
    }
    None
}

/// Maximum Karlin-Altschul E-value (`1e-5`) for statistically verified twilight/domain-unit
/// or excised-host clusters whose members may rescue species absent from `Primary` pairing.
const PAIRING_VERIFIED_DOMAIN_MAX_E_VALUE: f64 = 1e-5;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PairingMemberTier {
    /// Full-coverage (`composite_qcov >= 50`) or high-identity domain (`>= 35 aa`, `>= 35%` id).
    Primary,
    /// Statistically verified (`E <= 1e-5`) twilight domain-unit (`hit_qcov >= 30`, `mem_cov >= 50`)
    /// or excised-domain host-centroid member; strictly additive for species missing from `Primary`
    /// so lower-coverage paralogs never displace full-coverage orthologs.
    SecondaryVerified,
    /// Low-coverage (`25..50%`) emergency fallback used only when a chain has `< 32` total taxa.
    Fallback,
    Reject,
}

#[inline]
fn classify_pairing_member_admission(
    query_len: u16,
    centroid_len: u16,
    hit_qcov: u16,
    hit_e_value: f64,
    mem_cov: u16,
    composite_qid: u8,
) -> PairingMemberTier {
    let composite_qcov = u8::try_from(((hit_qcov * mem_cov) / 100).min(100)).unwrap_or(100);
    let hit_aligned_residues = (u32::from(query_len) * u32::from(hit_qcov)) / 100;
    let aligned_domain_residues = (hit_aligned_residues * u32::from(mem_cov)) / 100;

    if composite_qcov >= 50 || (aligned_domain_residues >= 35 && composite_qid >= 35) {
        return PairingMemberTier::Primary;
    }

    let statistically_verified =
        hit_e_value.is_finite() && hit_e_value <= PAIRING_VERIFIED_DOMAIN_MAX_E_VALUE;
    let verified_domain_unit =
        statistically_verified && hit_qcov >= 30 && mem_cov >= 50 && aligned_domain_residues >= 35;
    let excised_host_member = statistically_verified
        && hit_qcov >= 50
        && centroid_len > query_len.saturating_mul(2)
        && ((u32::from(centroid_len) * u32::from(mem_cov)) / 100)
            >= (hit_aligned_residues / 2).max(35);

    if verified_domain_unit || excised_host_member {
        PairingMemberTier::SecondaryVerified
    } else if composite_qcov >= 25 {
        PairingMemberTier::Fallback
    } else {
        PairingMemberTier::Reject
    }
}

#[derive(Default)]
struct CollectedTaxBuckets {
    pairs: Vec<(TaxId, ChainTaxCandidate)>,
    secondary_pairs: Vec<(TaxId, ChainTaxCandidate)>,
    fallback_pairs: Vec<(TaxId, ChainTaxCandidate)>,
    lca_entries: Vec<NarrowCladeLcaEntry>,
    secondary_lca_entries: Vec<NarrowCladeLcaEntry>,
    fallback_lca_entries: Vec<NarrowCladeLcaEntry>,
}

impl CollectedTaxBuckets {
    fn record(
        &mut self,
        taxon_kind: ClassifiedMemberTaxon,
        tier: PairingMemberTier,
        cand: ChainTaxCandidate,
    ) {
        match (taxon_kind, tier) {
            (ClassifiedMemberTaxon::Species(sp_tid), PairingMemberTier::Primary) => {
                self.pairs.push((sp_tid, cand));
            }
            (ClassifiedMemberTaxon::Species(sp_tid), PairingMemberTier::SecondaryVerified) => {
                self.secondary_pairs.push((sp_tid, cand));
            }
            (ClassifiedMemberTaxon::Species(sp_tid), PairingMemberTier::Fallback) => {
                self.fallback_pairs.push((sp_tid, cand));
            }
            (ClassifiedMemberTaxon::NarrowCladeLca(lca_tid), PairingMemberTier::Primary) => {
                self.lca_entries.push(NarrowCladeLcaEntry {
                    tax_id: lca_tid,
                    cand,
                });
            }
            (
                ClassifiedMemberTaxon::NarrowCladeLca(lca_tid),
                PairingMemberTier::SecondaryVerified,
            ) => {
                self.secondary_lca_entries.push(NarrowCladeLcaEntry {
                    tax_id: lca_tid,
                    cand,
                });
            }
            (ClassifiedMemberTaxon::NarrowCladeLca(lca_tid), PairingMemberTier::Fallback) => {
                self.fallback_lca_entries.push(NarrowCladeLcaEntry {
                    tax_id: lca_tid,
                    cand,
                });
            }
            (ClassifiedMemberTaxon::Excluded, _) | (_, PairingMemberTier::Reject) => {}
        }
    }

    /// Merges `SecondaryVerified` candidates strictly for `TaxId`s absent from `Primary`,
    /// guaranteeing zero displacement of existing full-coverage orthologs.
    fn merge_secondary_missing_taxa(&mut self) {
        if !self.secondary_pairs.is_empty() {
            let mut primary_tids: Vec<TaxId> = self.pairs.iter().map(|(t, _)| *t).collect();
            primary_tids.sort_unstable();
            primary_tids.dedup();
            for (tid, cand) in self.secondary_pairs.drain(..) {
                if primary_tids.binary_search(&tid).is_err() {
                    self.pairs.push((tid, cand));
                }
            }
        }
        if !self.secondary_lca_entries.is_empty() {
            let mut primary_lcas: Vec<TaxId> = self.lca_entries.iter().map(|e| e.tax_id).collect();
            primary_lcas.sort_unstable();
            primary_lcas.dedup();
            for entry in self.secondary_lca_entries.drain(..) {
                if primary_lcas.binary_search(&entry.tax_id).is_err() {
                    self.lca_entries.push(entry);
                }
            }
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
            let tier = classify_pairing_member_admission(
                input.query_len,
                meta.centroid_len,
                hit_qcov,
                hit.e_value,
                mem_cov,
                composite_qid,
            );
            if tier == PairingMemberTier::Reject {
                continue;
            }
            let taxon_kind = classify_member_taxon(meta_index, pvtax, &clade_cache, seq_id);
            if matches!(taxon_kind, ClassifiedMemberTaxon::Excluded) {
                continue;
            }
            let host_span_class =
                CandidateHostSpanClass::classify(input.query_len, meta.centroid_len, mem_cov);
            let mem_cov_u8 = u8::try_from(mem_cov.min(100)).unwrap_or(100);
            buckets.record(
                taxon_kind,
                tier,
                ChainTaxCandidate::with_host_span_cov(
                    seq_id,
                    hit.cluster_id,
                    composite_qid,
                    host_span_class,
                    mem_cov_u8,
                ),
            );
        }
    }
    buckets.merge_secondary_missing_taxa();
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
        ParalogPairingStrategy::BestIdentity => DEFAULT_OPERON_MAX_RANK_DELTA.get(),
    }
}

#[inline]
fn resolve_candidate_operon_serial(
    meta_index: &pvault_storage::metadata::MetadataIndex,
    cand: ChainTaxCandidate,
) -> Option<AccessionSerial> {
    meta_index
        .get_accession(cand.seq_id)
        .ok()
        .and_then(|acc| extract_accession_serial(&acc))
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

/// Computes the symmetric chromosomal operon span diameter (`max_serial - min_serial`) across
/// `cands` iff `cands.len() >= 2` and every candidate resolves to a chromosomal [`AccessionSerial`]
/// within the same [`AccessionSerialNamespace`]; returns `u64::MAX` otherwise (`INV-PARALOG-SCORE-4`).
pub(super) fn compute_operon_span_diameter(
    cands: &[ChainTaxCandidate],
    lazy_meta: Option<&pvault_storage::metadata::MetadataIndex>,
) -> u64 {
    if !(2..=MAX_PAIRING_CHAINS).contains(&cands.len()) {
        return u64::MAX;
    }
    let Some(first) = resolve_optional_operon_serial(cands[0], lazy_meta) else {
        return u64::MAX;
    };
    let ns = first.namespace;
    let mut min_serial = first.serial;
    let mut max_serial = first.serial;
    for &cand in &cands[1..] {
        let Some(s) = resolve_optional_operon_serial(cand, lazy_meta) else {
            return u64::MAX;
        };
        if s.namespace != ns {
            return u64::MAX;
        }
        min_serial = min_serial.min(s.serial);
        max_serial = max_serial.max(s.serial);
    }
    max_serial.saturating_sub(min_serial)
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

#[cfg(test)]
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

#[cfg(test)]
#[inline]
pub(super) fn is_tuple_operon_proximal(tuple: &[ChainTaxCandidate], max_rank_delta: u32) -> bool {
    let n = tuple.len();
    if !(2..=MAX_PAIRING_CHAINS).contains(&n) || !tuple_has_distinct_seq_ids(tuple) {
        return false;
    }
    let mut serials = [AccessionSerial {
        namespace: AccessionSerialNamespace::RefSeqNp,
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

fn is_opt_tuple_operon_proximal_for_strategy(
    tuple: &[Option<ChainTaxCandidate>],
    strategy: ParalogPairingStrategy,
    meta_index: &pvault_storage::metadata::MetadataIndex,
) -> bool {
    let n = tuple.len();
    if !(2..=MAX_PAIRING_CHAINS).contains(&n) {
        return false;
    }
    let max_delta = operon_max_rank_delta_for_strategy(strategy);
    let use_precomputed = matches!(strategy, ParalogPairingStrategy::OperonProximity { .. });
    // Fast zero-buffer register path for 2-chain dimers (dominates hot preflight counting).
    if let [Some(a), Some(b)] = *tuple {
        if a.seq_id == b.seq_id {
            return false;
        }
        let (sa, sb) = if use_precomputed {
            (a.operon_serial(), b.operon_serial())
        } else {
            (
                resolve_candidate_operon_serial(meta_index, a),
                resolve_candidate_operon_serial(meta_index, b),
            )
        };
        return sa
            .zip(sb)
            .is_some_and(|(x, y)| x.distance(y).is_some_and(|d| d <= u64::from(max_delta)));
    }
    // General 3..=32 chain path with zero 768-byte dense copy.
    let mut serials = [AccessionSerial {
        namespace: AccessionSerialNamespace::RefSeqNp,
        serial: 0,
    }; MAX_PAIRING_CHAINS];
    for (idx, opt_cand) in tuple.iter().enumerate() {
        let Some(cand) = *opt_cand else {
            return false;
        };
        if tuple[..idx]
            .iter()
            .any(|prev| prev.is_some_and(|p| p.seq_id == cand.seq_id))
        {
            return false;
        }
        let resolved = if use_precomputed {
            cand.operon_serial()
        } else {
            resolve_candidate_operon_serial(meta_index, cand)
        };
        let Some(s) = resolved else {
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
    let grouping = ChainGroupingPlan::identity(num_chains);
    let (winning, ambiguous, max_subset_chains_paired) = intersect_species_paralog_tuples(
        &per_chain_tax_csr,
        meta_index,
        &grouping,
        strategy,
        MultimerPairCoverage::Complete,
    );
    let pvtax = meta_index.taxonomy().map(std::sync::Arc::as_ref);
    let cap = MAX_COLABFOLD_MSA_ROWS as usize;
    let paired_species_count = (winning.species.len() + ambiguous.species.len()).min(cap);
    let mut operon_pair_count = 0usize;
    let mut paired_tax_ids = Vec::with_capacity(paired_species_count);
    for sp in winning.species.iter().take(cap) {
        paired_tax_ids.push(sp.tax_id);
        if classify_operon_taxonomy_eligibility(pvtax, sp.tax_id).is_eligible()
            && is_opt_tuple_operon_proximal_for_strategy(
                winning.tuple_slice(sp.tuple_idx),
                strategy,
                meta_index,
            )
        {
            operon_pair_count += 1;
        }
    }
    let rem_cap = cap.saturating_sub(winning.species.len());
    for sp in ambiguous.species.iter().take(rem_cap) {
        paired_tax_ids.push(sp.tax_id);
        if !classify_operon_taxonomy_eligibility(pvtax, sp.tax_id).is_eligible() {
            continue;
        }
        let range = ambiguous.tuple_range(sp.species_idx);
        if range.into_iter().any(|t_idx| {
            is_opt_tuple_operon_proximal_for_strategy(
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
    num_unique: usize,
    clade_cache: &mut CladeProjectionCache,
) -> Vec<ChainTaxonCladeProfile> {
    let mut profiles = Vec::with_capacity(num_unique);
    let mut lca_scratch: Vec<TaxId> = Vec::new();
    for csr in per_chain_tax_csr.iter().take(num_unique) {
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
    fn filter_permitted_unique_groups(
        &self,
        clade_cache: &mut CladeProjectionCache,
        tax_id: TaxId,
        raw_unique_mask: u32,
    ) -> u32 {
        let Some(tax) = self.pvtax else {
            return raw_unique_mask;
        };
        if !self.has_any_dominant_depth {
            return raw_unique_mask;
        }
        let Some(anchor) = clade_cache.resolve_major_clade(tax, tax_id) else {
            return raw_unique_mask;
        };

        let mut post_l1_mask = 0u32;
        for (u_idx, profile) in self.profiles.iter().enumerate() {
            let bit = 1u32 << u_idx;
            if (raw_unique_mask & bit) != 0 && profile.classify_anchor_layer1(anchor).is_permitted()
            {
                post_l1_mask |= bit;
            }
        }
        if !self.discordance.any_discordant() || post_l1_mask.count_ones() < 2 {
            return post_l1_mask;
        }

        // Layer 2 evaluates every unique group symmetrically against the immutable post-Layer-1 set
        // `post_l1_mask` to preserve strict chain-order permutation invariance (`INV-WAVE3-MULTIMER-LCA-EULER-6`).
        let mut post_l2_mask = 0u32;
        for (u_idx, profile) in self.profiles.iter().enumerate() {
            let bit = 1u32 << u_idx;
            if (post_l1_mask & bit) == 0 {
                continue;
            }
            let has_discordant_partner = (post_l1_mask & self.discordance.partner_mask(u_idx)) != 0;
            if !has_discordant_partner || profile.classify_anchor_layer2(anchor).is_permitted() {
                post_l2_mask |= bit;
            }
        }
        post_l2_mask
    }
}

struct SpeciesDispatchCtx<'a> {
    meta_index: &'a pvault_storage::metadata::MetadataIndex,
    pvtax: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
    strategy: ParalogPairingStrategy,
}

#[derive(Copy, Clone)]
struct AltTupleKey {
    sum_host_slots: u32,
    sum_pct: u32,
    alt_is_native_or_full_host: bool,
    alt_pct: u8,
    alt_mem_cov: u8,
    alt_seq_id: u32,
    canonical_rank: usize,
    base: usize,
}

/// Reusable flat scratch arenas for per-species paralog tuple enumeration, eliminating
/// per-species heap allocations and `[Option<ChainTaxCandidate>; 32]` (768 B) copies.
struct SpeciesEnumerationScratch {
    cand_tuples_flat: Vec<Option<ChainTaxCandidate>>,
    cand_means: Vec<u8>,
    alt_flat: Vec<ChainTaxCandidate>,
    alt_keys: Vec<AltTupleKey>,
    dedup_cands: Vec<ChainTaxCandidate>,
    dedup_ranges: [(usize, usize); MAX_PAIRING_CHAINS],
    expanded_tmp: Vec<Option<ChainTaxCandidate>>,
    primary_buf: Vec<ChainTaxCandidate>,
    repaired_tmp: Vec<ChainTaxCandidate>,
}

impl SpeciesEnumerationScratch {
    fn new(num_chains: usize) -> Self {
        Self {
            cand_tuples_flat: Vec::with_capacity(MAX_CANDIDATE_TUPLES_PER_SPECIES * num_chains),
            cand_means: Vec::with_capacity(MAX_CANDIDATE_TUPLES_PER_SPECIES),
            alt_flat: Vec::new(),
            alt_keys: Vec::new(),
            dedup_cands: Vec::new(),
            dedup_ranges: [(0, 0); MAX_PAIRING_CHAINS],
            expanded_tmp: vec![None; num_chains],
            primary_buf: Vec::with_capacity(num_chains),
            repaired_tmp: Vec::with_capacity(num_chains),
        }
    }

    #[inline]
    fn dedup_slot(&self, slot: usize) -> &[ChainTaxCandidate] {
        let (s, e) = self.dedup_ranges[slot];
        &self.dedup_cands[s..e]
    }
}

struct SpeciesPairingOutputs<'a> {
    resolved_vecs: Option<&'a mut [Vec<ChainTaxCandidate>; MAX_PAIRING_CHAINS]>,
    scratch: &'a mut SpeciesEnumerationScratch,
    winning: &'a mut WinningParalogSet,
    ambiguous: &'a mut AmbiguousSpeciesCsr,
}

fn select_homomer_best_candidate(list: &[ChainTaxCandidate]) -> Option<ChainTaxCandidate> {
    let mut best: Option<ChainTaxCandidate> = None;
    for &c in list {
        let is_better = best.is_none_or(|cur| c.cmp_slot_priority_desc(&cur).is_lt());
        if is_better {
            best = Some(c);
        }
    }
    best
}

fn dispatch_species_paralog_pairing(
    dispatch_ctx: &SpeciesDispatchCtx<'_>,
    tax_id: TaxId,
    active_unique_lists: &[&[ChainTaxCandidate]],
    expansion: &SpeciesExpansionMap,
    outputs: &mut SpeciesPairingOutputs<'_>,
) {
    let active_unique = active_unique_lists.len();
    if active_unique == 0 {
        return;
    }
    if active_unique == 1 {
        // Pure homomer (`A:A`, `A:A:A:A`) or identical-copy subset under `Greedy`:
        // pick the highest-identity ortholog and broadcast symmetrically across all active copies.
        if let Some(best) = select_homomer_best_candidate(active_unique_lists[0]) {
            let mean_pct = expansion.expand_tuple_into(&[best], &mut outputs.scratch.expanded_tmp);
            outputs.winning.push_tuple(
                tax_id,
                mean_pct,
                expansion.present_chains,
                expansion.present_chain_mask,
                &outputs.scratch.expanded_tmp,
            );
        }
        return;
    }

    let operon_gate = classify_operon_taxonomy_eligibility(dispatch_ctx.pvtax, tax_id);
    if operon_gate.is_eligible()
        && let Some(vecs) = outputs.resolved_vecs.as_deref_mut()
    {
        for (src, dst) in active_unique_lists
            .iter()
            .zip(vecs.iter_mut())
            .take(active_unique)
        {
            dst.clear();
            dst.reserve(src.len());
            for &cand in *src {
                let resolved = resolve_candidate_operon_serial(dispatch_ctx.meta_index, cand);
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
        append_species_paralog_candidates_expanded(
            tax_id,
            &active_refs[..active_unique],
            SpeciesPairingCtx {
                strategy: dispatch_ctx.strategy,
                operon_gate,
                lazy_meta: None,
            },
            expansion,
            SpeciesAppendSink {
                scratch: outputs.scratch,
                winning: outputs.winning,
                ambiguous: outputs.ambiguous,
            },
        );
    } else {
        append_species_paralog_candidates_expanded(
            tax_id,
            active_unique_lists,
            SpeciesPairingCtx {
                strategy: if operon_gate.is_eligible() {
                    dispatch_ctx.strategy
                } else {
                    ParalogPairingStrategy::BestIdentity
                },
                operon_gate,
                lazy_meta: operon_gate.is_eligible().then_some(dispatch_ctx.meta_index),
            },
            expansion,
            SpeciesAppendSink {
                scratch: outputs.scratch,
                winning: outputs.winning,
                ambiguous: outputs.ambiguous,
            },
        );
    }
}

struct SpeciesScanCtx<'a> {
    unique_tax_csrs: &'a [ChainTaxCsr],
    grouping: &'a ChainGroupingPlan,
    pvtax: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
    pair_coverage: MultimerPairCoverage,
}

#[inline]
fn collect_species_unique_candidates<'a>(
    scan: &SpeciesScanCtx<'a>,
    tax_id: TaxId,
    raw_max_subset: usize,
    cursors: &mut [usize; MAX_PAIRING_CHAINS],
    unique_lists: &mut [&'a [ChainTaxCandidate]; MAX_PAIRING_CHAINS],
) -> (u32, usize) {
    let mut raw_unique_mask = 0u32;
    let mut raw_chain_count = 0usize;
    for (u_idx, csr) in scan
        .unique_tax_csrs
        .iter()
        .enumerate()
        .take(scan.grouping.num_unique)
    {
        let found = csr.lookup_from(tax_id, &mut cursors[u_idx]).or_else(|| {
            scan.pvtax
                .and_then(|tax| lookup_lca_ancestor_candidate(csr, tax, tax_id))
        });
        if let Some(cands) = found {
            unique_lists[u_idx] = cands;
            raw_unique_mask |= 1u32 << u_idx;
            raw_chain_count += scan.grouping.unique_multiplicities[u_idx];
        } else {
            let max_possible = raw_chain_count + scan.grouping.remaining_chains_after[u_idx];
            let can_prune = match scan.pair_coverage {
                MultimerPairCoverage::Complete => max_possible <= raw_max_subset,
                MultimerPairCoverage::Greedy => max_possible < 2,
            };
            if can_prune {
                break;
            }
        }
    }
    (raw_unique_mask, raw_chain_count)
}

pub(super) fn intersect_species_paralog_tuples(
    unique_tax_csrs: &[ChainTaxCsr],
    meta_index: &pvault_storage::metadata::MetadataIndex,
    grouping: &ChainGroupingPlan,
    strategy: ParalogPairingStrategy,
    pair_coverage: MultimerPairCoverage,
) -> (WinningParalogSet, AmbiguousSpeciesCsr, u8) {
    let num_chains = grouping.num_chains;
    let num_unique = grouping.num_unique;
    let mut winning = WinningParalogSet::new(num_chains);
    let mut ambiguous = AmbiguousSpeciesCsr::new(num_chains);
    if unique_tax_csrs.is_empty() || num_chains == 0 || num_unique == 0 {
        return (winning, ambiguous, 0);
    }
    let pvtax = meta_index.taxonomy().map(std::sync::Arc::as_ref);
    let mut clade_cache = CladeProjectionCache::new(pvtax);
    let clade_profiles =
        build_chain_clade_profiles(pvtax, unique_tax_csrs, num_unique, &mut clade_cache);
    let discordance = CrossChainDiscordanceMatrix::from_profiles(&clade_profiles);
    let clade_filter = ChainCladeFilterCtx {
        pvtax,
        profiles: &clade_profiles,
        discordance,
        has_any_dominant_depth: clade_profiles
            .iter()
            .any(ChainTaxonCladeProfile::has_dominant_depth),
    };
    let dispatch_ctx = SpeciesDispatchCtx {
        meta_index,
        pvtax,
        strategy,
    };
    let candidate_species = collect_candidate_species_union(&unique_tax_csrs[..num_unique]);
    let mut cursors = [0usize; MAX_PAIRING_CHAINS];
    let mut unique_lists: [&[ChainTaxCandidate]; MAX_PAIRING_CHAINS] = [&[]; MAX_PAIRING_CHAINS];
    let mut active_unique_lists: [&[ChainTaxCandidate]; MAX_PAIRING_CHAINS] =
        [&[]; MAX_PAIRING_CHAINS];
    let mut expansion = SpeciesExpansionMap::empty(num_chains);
    let mut scratch = SpeciesEnumerationScratch::new(num_chains);
    let mut resolved_vecs: Option<[Vec<ChainTaxCandidate>; MAX_PAIRING_CHAINS]> =
        matches!(strategy, ParalogPairingStrategy::OperonProximity { .. })
            .then(|| core::array::from_fn(|_| Vec::new()));
    let mut raw_max_subset = 0usize;
    let min_required_chains = match pair_coverage {
        MultimerPairCoverage::Complete => num_chains,
        MultimerPairCoverage::Greedy => 2,
    };

    let scan_ctx = SpeciesScanCtx {
        unique_tax_csrs,
        grouping,
        pvtax,
        pair_coverage,
    };

    for &tax_id in &candidate_species {
        if clade_cache.is_synthetic_or_vector(pvtax, tax_id) {
            continue;
        }
        let (raw_unique_mask, raw_chain_count) = collect_species_unique_candidates(
            &scan_ctx,
            tax_id,
            raw_max_subset,
            &mut cursors,
            &mut unique_lists,
        );
        if raw_chain_count < 2 {
            raw_max_subset = raw_max_subset.max(raw_chain_count);
            continue;
        }
        let permitted_unique_mask =
            clade_filter.filter_permitted_unique_groups(&mut clade_cache, tax_id, raw_unique_mask);
        expansion.populate_active(
            grouping,
            permitted_unique_mask,
            &unique_lists,
            &mut active_unique_lists,
        );
        let present_chains = usize::from(expansion.present_chains);
        raw_max_subset = raw_max_subset.max(present_chains);
        if present_chains < min_required_chains {
            continue;
        }
        let mut outputs = SpeciesPairingOutputs {
            resolved_vecs: resolved_vecs.as_mut(),
            scratch: &mut scratch,
            winning: &mut winning,
            ambiguous: &mut ambiguous,
        };
        dispatch_species_paralog_pairing(
            &dispatch_ctx,
            tax_id,
            &active_unique_lists[..expansion.active_unique_count],
            &expansion,
            &mut outputs,
        );
    }
    let max_subset = if raw_max_subset >= 2 {
        u8::try_from(raw_max_subset).unwrap_or(u8::MAX)
    } else {
        0
    };
    (winning, ambiguous, max_subset)
}

struct SpeciesAppendSink<'a> {
    scratch: &'a mut SpeciesEnumerationScratch,
    winning: &'a mut WinningParalogSet,
    ambiguous: &'a mut AmbiguousSpeciesCsr,
}

#[cfg(test)]
pub(super) fn append_species_paralog_candidates(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    ctx: SpeciesPairingCtx<'_>,
    winning: &mut WinningParalogSet,
    ambiguous: &mut AmbiguousSpeciesCsr,
) {
    let expansion = SpeciesExpansionMap::identity_complete(chain_lists.len());
    let mut scratch = SpeciesEnumerationScratch::new(chain_lists.len());
    append_species_paralog_candidates_expanded(
        tax_id,
        chain_lists,
        ctx,
        &expansion,
        SpeciesAppendSink {
            scratch: &mut scratch,
            winning,
            ambiguous,
        },
    );
}

fn append_species_paralog_candidates_expanded(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    ctx: SpeciesPairingCtx<'_>,
    expansion: &SpeciesExpansionMap,
    sink: SpeciesAppendSink<'_>,
) {
    let SpeciesAppendSink {
        scratch,
        winning,
        ambiguous,
    } = sink;
    let Some(&first_list) = chain_lists.first() else {
        return;
    };
    let Some(&first_seed) = first_list.first() else {
        return;
    };
    if chain_lists.iter().any(|l| l.is_empty()) {
        return;
    }

    if ctx.operon_gate.is_eligible()
        && let ParalogPairingStrategy::OperonProximity { max_rank_delta } = ctx.strategy
    {
        let extracted = extract_disjoint_operon_tuples(
            tax_id,
            chain_lists,
            max_rank_delta.get(),
            expansion,
            &mut scratch.expanded_tmp,
            winning,
        );
        if extracted > 0 {
            return;
        }
        // Fallback when a prokaryotic species has 0 operon-proximal pairs.
    }

    // Zero-allocation fast path for unambiguous 1-candidate-per-chain species.
    if chain_lists.iter().all(|l| l.len() == 1) {
        let num_active = chain_lists.len();
        scratch.primary_buf.clear();
        for &l in chain_lists {
            let cand = l[0];
            if scratch.primary_buf.iter().any(|p| p.seq_id == cand.seq_id) {
                return;
            }
            scratch.primary_buf.push(cand);
        }
        let mean_pct = expansion.expand_tuple_into(
            &scratch.primary_buf[..num_active],
            &mut scratch.expanded_tmp,
        );
        winning.push_tuple(
            tax_id,
            mean_pct,
            expansion.present_chains,
            expansion.present_chain_mask,
            &scratch.expanded_tmp,
        );
        return;
    }

    enumerate_candidate_paralog_tuples_into(chain_lists, first_seed, ctx, expansion, scratch);
    match scratch.cand_means.as_slice() {
        [] => {}
        &[only_mean] => {
            winning.push_tuple(
                tax_id,
                only_mean,
                expansion.present_chains,
                expansion.present_chain_mask,
                &scratch.cand_tuples_flat[..expansion.num_chains],
            );
        }
        many_means => {
            ambiguous.push_species_flat_tuples(
                tax_id,
                expansion.present_chains,
                expansion.present_chain_mask,
                &scratch.cand_tuples_flat,
                many_means,
            );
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
    let full_mask: u32 = if num_chains >= 32 {
        u32::MAX
    } else {
        (1u32 << num_chains) - 1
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
        let mut mask = 1u32 << anchor.chain_idx;
        while end + 1 < comp.len() && comp[end + 1].serial.serial <= max_serial {
            end += 1;
            mask |= 1u32 << comp[end].chain_idx;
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
    expansion: &SpeciesExpansionMap,
    expanded_tmp: &mut [Option<ChainTaxCandidate>],
    winning: &mut WinningParalogSet,
) -> usize {
    let num_active = chain_lists.len();
    let Some(&first_seed) = chain_lists.first().and_then(|l| l.first()) else {
        return 0;
    };
    if !(2..=MAX_PAIRING_CHAINS).contains(&num_active) || max_delta == 0 {
        return 0;
    }
    let max_delta_u64 = u64::from(max_delta);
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

    let full_mask: u32 = if num_active >= 32 {
        u32::MAX
    } else {
        (1u32 << num_active) - 1
    };
    let mut pool = OperonCandidatePool::new();
    let mut comp_start = 0usize;
    while comp_start < pooled.len() {
        let mut comp_end = comp_start;
        let mut comp_mask = 1u32 << pooled[comp_start].chain_idx;
        while comp_end + 1 < pooled.len() {
            let prev = pooled[comp_end].serial;
            let next = pooled[comp_end + 1].serial;
            if prev.namespace == next.namespace
                && next.serial.saturating_sub(prev.serial) <= max_delta_u64
            {
                comp_end += 1;
                comp_mask |= 1u32 << pooled[comp_end].chain_idx;
            } else {
                break;
            }
        }
        if comp_mask == full_mask {
            search_operon_component(
                &pooled[comp_start..=comp_end],
                num_active,
                max_delta_u64,
                first_seed,
                canonical_rank,
                &mut pool,
            );
        }
        comp_start = comp_end + 1;
    }

    let mut used_seq_ids: Vec<SeqId> =
        Vec::with_capacity(MAX_OPERON_TUPLES_PER_SPECIES * num_active);
    let mut emitted = 0usize;
    for item in pool.items {
        let active = &item.tuple[..num_active];
        if active.iter().any(|c| used_seq_ids.contains(&c.seq_id)) {
            continue;
        }
        used_seq_ids.extend(active.iter().map(|c| c.seq_id));
        let mean_pct = expansion.expand_tuple_into(active, expanded_tmp);
        winning.push_tuple(
            tax_id,
            mean_pct,
            expansion.present_chains,
            expansion.present_chain_mask,
            expanded_tmp,
        );
        emitted += 1;
        if emitted >= MAX_OPERON_TUPLES_PER_SPECIES {
            break;
        }
    }
    emitted
}

fn populate_deduped_sorted_active_slots(
    chain_lists: &[&[ChainTaxCandidate]],
    scratch: &mut SpeciesEnumerationScratch,
) {
    scratch.dedup_cands.clear();
    for (slot, &list) in chain_lists.iter().enumerate().take(MAX_PAIRING_CHAINS) {
        let start = scratch.dedup_cands.len();
        scratch.dedup_cands.extend_from_slice(list);
        let slice = &mut scratch.dedup_cands[start..];
        slice.sort_unstable_by(|a, b| {
            a.seq_id
                .get()
                .cmp(&b.seq_id.get())
                .then_with(|| a.cmp_slot_priority_desc(b))
                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
        });
        let mut write_idx = start;
        let mut prev_seq: Option<SeqId> = None;
        for read_idx in start..scratch.dedup_cands.len() {
            let cand = scratch.dedup_cands[read_idx];
            if prev_seq != Some(cand.seq_id) {
                scratch.dedup_cands[write_idx] = cand;
                write_idx += 1;
                prev_seq = Some(cand.seq_id);
            }
        }
        scratch.dedup_cands.truncate(write_idx);
        scratch.dedup_cands[start..write_idx]
            .sort_unstable_by(ChainTaxCandidate::cmp_slot_priority_desc);
        scratch.dedup_ranges[slot] = (start, write_idx);
    }
}

struct Stage2CanonicalSlotPlan {
    order: [usize; MAX_PAIRING_CHAINS],
    rank: [usize; MAX_PAIRING_CHAINS],
}

fn compute_stage2_canonical_slot_plan(
    num_active: usize,
    expansion: &SpeciesExpansionMap,
    scratch: &SpeciesEnumerationScratch,
) -> Stage2CanonicalSlotPlan {
    let mut order: [usize; MAX_PAIRING_CHAINS] = core::array::from_fn(|i| i);
    if let Some(iranks) = expansion.slot_intrinsic_ranks {
        order[..num_active].sort_unstable_by_key(|&slot| iranks[slot]);
    } else {
        order[..num_active].sort_by(|&a, &b| {
            expansion.slot_multiplicities[a]
                .cmp(&expansion.slot_multiplicities[b])
                .then_with(|| {
                    let la = scratch.dedup_slot(a);
                    let lb = scratch.dedup_slot(b);
                    for (ca, cb) in la.iter().zip(lb.iter()) {
                        let ord = ca.cmp_slot_priority_desc(cb);
                        if ord != std::cmp::Ordering::Equal {
                            return ord;
                        }
                    }
                    la.len().cmp(&lb.len())
                })
        });
    }
    let mut rank = [0usize; MAX_PAIRING_CHAINS];
    for (r, &slot) in order[..num_active].iter().enumerate() {
        rank[slot] = r;
    }
    Stage2CanonicalSlotPlan { order, rank }
}

#[derive(Copy, Clone, Default)]
struct DisjointAccum {
    host_slots: u32,
    pct: u32,
    mem_cov: u32,
}

struct PrimaryDisjointSearch<'a> {
    num_active: usize,
    canonical_order: [usize; MAX_PAIRING_CHAINS],
    slot_caps: [usize; MAX_PAIRING_CHAINS],
    suffix_max_host_slots: [u32; MAX_PAIRING_CHAINS + 1],
    suffix_max_pct: [u32; MAX_PAIRING_CHAINS + 1],
    ctx: SpeciesPairingCtx<'a>,
    expansion: &'a SpeciesExpansionMap,
    scratch: &'a SpeciesEnumerationScratch,
    assigned: [Option<ChainTaxCandidate>; MAX_PAIRING_CHAINS],
    nodes_visited: usize,
    best_acc: DisjointAccum,
    best_operon_span: Option<u64>,
    best_canonical_seq_ids: [u32; MAX_PAIRING_CHAINS],
    best_tuple: [Option<ChainTaxCandidate>; MAX_PAIRING_CHAINS],
}

impl PrimaryDisjointSearch<'_> {
    fn search(&mut self, depth: usize, acc: DisjointAccum) {
        if self.nodes_visited >= MAX_DISJOINT_ASSIGN_NODES {
            return;
        }
        self.nodes_visited += 1;

        if self.best_tuple[0].is_some() {
            let max_host = acc
                .host_slots
                .saturating_add(self.suffix_max_host_slots[depth]);
            let max_pct = acc.pct.saturating_add(self.suffix_max_pct[depth]);
            if (max_host, max_pct) < (self.best_acc.host_slots, self.best_acc.pct) {
                return;
            }
        }

        if depth == self.num_active {
            self.consider_leaf(acc);
            return;
        }

        let slot = self.canonical_order[depth];
        let mult = self.expansion.slot_multiplicities[slot];
        let cands = &self.scratch.dedup_slot(slot)[..self.slot_caps[slot]];
        for &cand in cands {
            if self.nodes_visited >= MAX_DISJOINT_ASSIGN_NODES {
                break;
            }
            if self.is_seq_id_assigned(cand.seq_id, depth) {
                continue;
            }
            self.assigned[slot] = Some(cand);
            let next_acc = DisjointAccum {
                host_slots: acc
                    .host_slots
                    .saturating_add(u32::from(cand.is_native_or_full_host()) * mult),
                pct: acc.pct.saturating_add(u32::from(cand.pct_id) * mult),
                mem_cov: acc.mem_cov.saturating_add(u32::from(cand.mem_cov) * mult),
            };
            self.search(depth + 1, next_acc);
            self.assigned[slot] = None;
        }
    }

    #[inline]
    fn is_seq_id_assigned(&self, seq_id: SeqId, depth: usize) -> bool {
        for d in 0..depth {
            let prev_slot = self.canonical_order[d];
            if self.assigned[prev_slot].is_some_and(|c| c.seq_id == seq_id) {
                return true;
            }
        }
        false
    }

    fn consider_leaf(&mut self, acc: DisjointAccum) {
        let mut canonical_seq_ids = [u32::MAX; MAX_PAIRING_CHAINS];
        for (d, &slot) in self.canonical_order[..self.num_active].iter().enumerate() {
            let Some(cand) = self.assigned[slot] else {
                return;
            };
            canonical_seq_ids[d] = cand.seq_id.get();
        }

        if self.best_tuple[0].is_none() {
            self.best_acc = acc;
            self.best_operon_span = None;
            self.best_canonical_seq_ids = canonical_seq_ids;
            self.best_tuple = self.assigned;
            return;
        }

        let primary_ord =
            (acc.host_slots, acc.pct).cmp(&(self.best_acc.host_slots, self.best_acc.pct));
        match primary_ord {
            std::cmp::Ordering::Greater => {
                self.best_acc = acc;
                self.best_operon_span = None;
                self.best_canonical_seq_ids = canonical_seq_ids;
                self.best_tuple = self.assigned;
                return;
            }
            std::cmp::Ordering::Less => return,
            std::cmp::Ordering::Equal => {}
        }

        // Exact (host_slots, pct) tie: lazily resolve symmetric chromosomal
        // operon span diameter when operon-eligible, then prefer higher mem_cov, then
        // break remaining ties by ascending canonical_seq_ids.
        if self.ctx.operon_gate.is_eligible() {
            let best_span = if let Some(s) = self.best_operon_span {
                s
            } else {
                let s = self.eval_operon_span(&self.best_tuple);
                self.best_operon_span = Some(s);
                s
            };
            let cand_span = self.eval_operon_span(&self.assigned);
            if cand_span < best_span {
                self.best_acc = acc;
                self.best_operon_span = Some(cand_span);
                self.best_canonical_seq_ids = canonical_seq_ids;
                self.best_tuple = self.assigned;
                return;
            }
            if cand_span > best_span {
                return;
            }
        }

        match acc.mem_cov.cmp(&self.best_acc.mem_cov) {
            std::cmp::Ordering::Greater => {
                self.best_acc = acc;
                self.best_canonical_seq_ids = canonical_seq_ids;
                self.best_tuple = self.assigned;
                return;
            }
            std::cmp::Ordering::Less => return,
            std::cmp::Ordering::Equal => {}
        }

        if canonical_seq_ids < self.best_canonical_seq_ids {
            self.best_acc = acc;
            self.best_canonical_seq_ids = canonical_seq_ids;
            self.best_tuple = self.assigned;
        }
    }

    fn eval_operon_span(&self, tuple: &[Option<ChainTaxCandidate>; MAX_PAIRING_CHAINS]) -> u64 {
        let Some(first) = tuple[0] else {
            return u64::MAX;
        };
        let mut dense = [first; MAX_PAIRING_CHAINS];
        for (i, &opt) in tuple[..self.num_active].iter().enumerate() {
            let Some(c) = opt else {
                return u64::MAX;
            };
            dense[i] = c;
        }
        compute_operon_span_diameter(&dense[..self.num_active], self.ctx.lazy_meta)
    }
}

fn select_permutation_invariant_primary_tuple(
    num_active: usize,
    canonical: &Stage2CanonicalSlotPlan,
    ctx: SpeciesPairingCtx<'_>,
    expansion: &SpeciesExpansionMap,
    scratch: &SpeciesEnumerationScratch,
    out_primary: &mut [ChainTaxCandidate],
) -> bool {
    if num_active == 0 || num_active > MAX_PAIRING_CHAINS {
        return false;
    }
    // Zero-lookup O(U) fast path when every slot's top candidate is pairwise distinct and
    // either non-prokaryotic or free of equal-(host_span_class, pct_id) ties at the top.
    let mut fast_ok = true;
    for slot in 0..num_active {
        let list = scratch.dedup_slot(slot);
        let Some(&top) = list.first() else {
            return false;
        };
        if ctx.operon_gate.is_eligible()
            && list
                .get(1)
                .is_some_and(|c| c.host_span_class == top.host_span_class && c.pct_id == top.pct_id)
        {
            fast_ok = false;
            break;
        }
        if out_primary
            .iter()
            .take(slot)
            .any(|prev| prev.seq_id == top.seq_id)
        {
            fast_ok = false;
            break;
        }
        out_primary[slot] = top;
    }
    if fast_ok {
        return true;
    }

    let mut slot_caps = [0usize; MAX_PAIRING_CHAINS];
    for (slot, slot_cap) in slot_caps.iter_mut().enumerate().take(num_active) {
        let list = scratch.dedup_slot(slot);
        if list.is_empty() {
            return false;
        }
        let mut cap = (num_active + 1).min(list.len());
        if ctx.operon_gate.is_eligible() {
            let boundary = list[cap - 1];
            let plateau_cap = list.len().min(MAX_OPERON_TIE_PLATEAU);
            while cap < plateau_cap
                && list[cap].host_span_class == boundary.host_span_class
                && list[cap].pct_id >= boundary.pct_id
            {
                cap += 1;
            }
        }
        *slot_cap = cap;
    }

    let mut suffix_max_host_slots = [0u32; MAX_PAIRING_CHAINS + 1];
    let mut suffix_max_pct = [0u32; MAX_PAIRING_CHAINS + 1];
    for depth in (0..num_active).rev() {
        let slot = canonical.order[depth];
        let top = scratch.dedup_slot(slot)[0];
        let mult = expansion.slot_multiplicities[slot];
        suffix_max_host_slots[depth] = suffix_max_host_slots[depth + 1]
            .saturating_add(u32::from(top.is_native_or_full_host()) * mult);
        suffix_max_pct[depth] =
            suffix_max_pct[depth + 1].saturating_add(u32::from(top.pct_id) * mult);
    }

    let mut searcher = PrimaryDisjointSearch {
        num_active,
        canonical_order: canonical.order,
        slot_caps,
        suffix_max_host_slots,
        suffix_max_pct,
        ctx,
        expansion,
        scratch,
        assigned: [None; MAX_PAIRING_CHAINS],
        nodes_visited: 0,
        best_acc: DisjointAccum::default(),
        best_operon_span: None,
        best_canonical_seq_ids: [u32::MAX; MAX_PAIRING_CHAINS],
        best_tuple: [None; MAX_PAIRING_CHAINS],
    };
    searcher.search(0, DisjointAccum::default());

    for slot in 0..num_active {
        let Some(cand) = searcher.best_tuple[slot] else {
            return false;
        };
        out_primary[slot] = cand;
    }
    true
}

fn build_collision_repaired_alt_tuple(
    primary: &[ChainTaxCandidate],
    vary_slot: usize,
    alt_cand: ChainTaxCandidate,
    dedup_cands: &[ChainTaxCandidate],
    dedup_ranges: &[(usize, usize); MAX_PAIRING_CHAINS],
    out_tuple: &mut Vec<ChainTaxCandidate>,
) -> bool {
    out_tuple.clear();
    out_tuple.extend_from_slice(primary);
    out_tuple[vary_slot] = alt_cand;

    let num_active = out_tuple.len();
    for other in 0..num_active {
        if other == vary_slot || out_tuple[other].seq_id != alt_cand.seq_id {
            continue;
        }
        let (s, e) = dedup_ranges[other];
        let replacement = dedup_cands[s..e]
            .iter()
            .copied()
            .find(|cand| (0..num_active).all(|k| k == other || out_tuple[k].seq_id != cand.seq_id));
        let Some(rep) = replacement else {
            return false;
        };
        out_tuple[other] = rep;
    }
    true
}

fn push_unique_expanded_tuple(
    active_tuple: &[ChainTaxCandidate],
    expansion: &SpeciesExpansionMap,
    cand_tuples_flat: &mut Vec<Option<ChainTaxCandidate>>,
    cand_means: &mut Vec<u8>,
    expanded_tmp: &mut [Option<ChainTaxCandidate>],
) -> bool {
    let mean_pct = expansion.expand_tuple_into(active_tuple, expanded_tmp);
    let is_dup = cand_tuples_flat
        .chunks_exact(expansion.num_chains)
        .any(|existing| existing == expanded_tmp);
    if is_dup {
        return false;
    }
    cand_tuples_flat.extend_from_slice(expanded_tmp);
    cand_means.push(mean_pct);
    true
}

fn enumerate_candidate_paralog_tuples_into(
    chain_lists: &[&[ChainTaxCandidate]],
    first_seed: ChainTaxCandidate,
    ctx: SpeciesPairingCtx<'_>,
    expansion: &SpeciesExpansionMap,
    scratch: &mut SpeciesEnumerationScratch,
) {
    let num_active = chain_lists.len();
    scratch.cand_tuples_flat.clear();
    scratch.cand_means.clear();
    populate_deduped_sorted_active_slots(chain_lists, scratch);

    let canonical = compute_stage2_canonical_slot_plan(num_active, expansion, scratch);
    let mut primary = [first_seed; MAX_PAIRING_CHAINS];
    if !select_permutation_invariant_primary_tuple(
        num_active,
        &canonical,
        ctx,
        expansion,
        scratch,
        &mut primary[..num_active],
    ) {
        return;
    }
    scratch.primary_buf.clear();
    scratch
        .primary_buf
        .extend_from_slice(&primary[..num_active]);
    let primary_mean = expansion.expand_tuple_into(&scratch.primary_buf, &mut scratch.expanded_tmp);
    scratch
        .cand_tuples_flat
        .extend_from_slice(&scratch.expanded_tmp);
    scratch.cand_means.push(primary_mean);

    let varying = (0..num_active)
        .filter(|&slot| scratch.dedup_slot(slot).len() > 1)
        .count();
    if varying == 0 {
        return;
    }

    let budget = MAX_CANDIDATE_TUPLES_PER_SPECIES.saturating_sub(1);
    if varying <= budget {
        let per_chain_cap = (budget / varying).min(MAX_ALT_CANDIDATES_PER_CHAIN);
        for &vary_slot in &canonical.order[..num_active] {
            let (s, e) = scratch.dedup_ranges[vary_slot];
            if e - s <= 1 {
                continue;
            }
            let mut added_for_slot = 0usize;
            for idx in s..e {
                if added_for_slot >= per_chain_cap
                    || scratch.cand_means.len() >= MAX_CANDIDATE_TUPLES_PER_SPECIES
                {
                    break;
                }
                let alt_cand = scratch.dedup_cands[idx];
                if alt_cand.seq_id == scratch.primary_buf[vary_slot].seq_id {
                    continue;
                }
                if !build_collision_repaired_alt_tuple(
                    &scratch.primary_buf,
                    vary_slot,
                    alt_cand,
                    &scratch.dedup_cands,
                    &scratch.dedup_ranges,
                    &mut scratch.repaired_tmp,
                ) {
                    continue;
                }
                if push_unique_expanded_tuple(
                    &scratch.repaired_tmp,
                    expansion,
                    &mut scratch.cand_tuples_flat,
                    &mut scratch.cand_means,
                    &mut scratch.expanded_tmp,
                ) {
                    added_for_slot += 1;
                }
            }
        }
        return;
    }

    append_high_arity_alternative_tuples(num_active, &canonical, expansion, scratch);
}

fn append_high_arity_alternative_tuples(
    num_active: usize,
    canonical: &Stage2CanonicalSlotPlan,
    expansion: &SpeciesExpansionMap,
    scratch: &mut SpeciesEnumerationScratch,
) {
    // High-arity fallback (`varying > budget`): collect the top valid collision-repaired
    // runner-up per varying slot and rank by intrinsic permutation-invariant key.
    scratch.alt_flat.clear();
    scratch.alt_keys.clear();
    for &vary_slot in &canonical.order[..num_active] {
        let (s, e) = scratch.dedup_ranges[vary_slot];
        if e - s <= 1 {
            continue;
        }
        for idx in s..e {
            let alt_cand = scratch.dedup_cands[idx];
            if alt_cand.seq_id == scratch.primary_buf[vary_slot].seq_id {
                continue;
            }
            if !build_collision_repaired_alt_tuple(
                &scratch.primary_buf,
                vary_slot,
                alt_cand,
                &scratch.dedup_cands,
                &scratch.dedup_ranges,
                &mut scratch.repaired_tmp,
            ) {
                continue;
            }
            let base = scratch.alt_flat.len();
            scratch.alt_flat.extend_from_slice(&scratch.repaired_tmp);
            let sum_host_slots: u32 = scratch
                .repaired_tmp
                .iter()
                .enumerate()
                .map(|(slot, c)| {
                    u32::from(c.is_native_or_full_host()) * expansion.slot_multiplicities[slot]
                })
                .sum();
            let sum_pct: u32 = scratch
                .repaired_tmp
                .iter()
                .enumerate()
                .map(|(slot, c)| u32::from(c.pct_id) * expansion.slot_multiplicities[slot])
                .sum();
            scratch.alt_keys.push(AltTupleKey {
                sum_host_slots,
                sum_pct,
                alt_is_native_or_full_host: alt_cand.is_native_or_full_host(),
                alt_pct: alt_cand.pct_id,
                alt_mem_cov: alt_cand.mem_cov,
                alt_seq_id: alt_cand.seq_id.get(),
                canonical_rank: canonical.rank[vary_slot],
                base,
            });
            break;
        }
    }

    scratch.alt_keys.sort_unstable_by(|a, b| {
        b.sum_host_slots
            .cmp(&a.sum_host_slots)
            .then_with(|| b.sum_pct.cmp(&a.sum_pct))
            .then_with(|| {
                b.alt_is_native_or_full_host
                    .cmp(&a.alt_is_native_or_full_host)
            })
            .then_with(|| b.alt_pct.cmp(&a.alt_pct))
            .then_with(|| b.alt_mem_cov.cmp(&a.alt_mem_cov))
            .then_with(|| a.alt_seq_id.cmp(&b.alt_seq_id))
            .then_with(|| a.canonical_rank.cmp(&b.canonical_rank))
    });
    for key in &scratch.alt_keys {
        if scratch.cand_means.len() >= MAX_CANDIDATE_TUPLES_PER_SPECIES {
            break;
        }
        let active = &scratch.alt_flat[key.base..key.base + num_active];
        let _ = push_unique_expanded_tuple(
            active,
            expansion,
            &mut scratch.cand_tuples_flat,
            &mut scratch.cand_means,
            &mut scratch.expanded_tmp,
        );
    }
}

#[cfg(test)]
pub(super) fn append_winning_paralog_tuple(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    ctx: SpeciesPairingCtx<'_>,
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
    let expansion = SpeciesExpansionMap::identity_complete(num_chains);
    let mut chosen = vec![first_seed; num_chains];
    let mut expanded_tmp = vec![None; num_chains];

    let selected = match ctx.strategy {
        ParalogPairingStrategy::BestIdentity => {
            select_best_identity_paralog_tuple(chain_lists, &mut chosen, ctx)
        }
        ParalogPairingStrategy::OperonProximity { max_rank_delta } => {
            if ctx.operon_gate.is_eligible() {
                let extracted = extract_disjoint_operon_tuples(
                    tax_id,
                    chain_lists,
                    max_rank_delta.get(),
                    &expansion,
                    &mut expanded_tmp,
                    winning,
                );
                if extracted > 0 {
                    return;
                }
            }
            select_best_identity_paralog_tuple(chain_lists, &mut chosen, ctx)
        }
    };

    if selected.is_some() {
        let mean_pct = expansion.expand_tuple_into(&chosen, &mut expanded_tmp);
        winning.push_tuple(
            tax_id,
            mean_pct,
            expansion.present_chains,
            expansion.present_chain_mask,
            &expanded_tmp,
        );
    }
}

#[cfg(test)]
fn select_chain_best_identity_candidate(
    list: &[ChainTaxCandidate],
    chosen_prefix: &[ChainTaxCandidate],
    prev_cand: Option<ChainTaxCandidate>,
    ctx: SpeciesPairingCtx<'_>,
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
    if tie_count <= 1 || !ctx.operon_gate.is_eligible() {
        return first_at_max;
    }
    let Some(pr) = prev_cand.and_then(|pc| resolve_optional_operon_serial(pc, ctx.lazy_meta))
    else {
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
            let dist_a = resolve_optional_operon_serial(a, ctx.lazy_meta)
                .and_then(|s| s.distance(pr))
                .unwrap_or(u64::MAX);
            let dist_b = resolve_optional_operon_serial(b, ctx.lazy_meta)
                .and_then(|s| s.distance(pr))
                .unwrap_or(u64::MAX);
            dist_a
                .cmp(&dist_b)
                .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
        })
}

#[cfg(test)]
fn select_best_identity_paralog_tuple(
    chain_lists: &[&[ChainTaxCandidate]],
    chosen: &mut [ChainTaxCandidate],
    ctx: SpeciesPairingCtx<'_>,
) -> Option<u32> {
    let mut sum_pct = 0u32;
    for (chain_idx, &list) in chain_lists.iter().enumerate() {
        let prev_cand = chain_idx.checked_sub(1).map(|i| chosen[i]);
        let best =
            select_chain_best_identity_candidate(list, &chosen[..chain_idx], prev_cand, ctx)?;
        sum_pct += u32::from(best.pct_id);
        chosen[chain_idx] = best;
    }
    Some(sum_pct)
}

#[cfg(test)]
mod admission_tests {
    use super::{
        ChainTaxCandidate, ClassifiedMemberTaxon, CollectedTaxBuckets, PairingMemberTier,
        classify_pairing_member_admission,
    };
    use pvault_core::types::{ClusterId, SeqId, TaxId};

    #[test]
    fn admits_verified_twilight_domain_orthologs_as_secondary_without_displacing_primary() {
        // Mirrors 3U73_AU c1 (269 aa) Chordata orthologs: E <= 1e-12, cov_q = 30..55%, mem_cov = 80..90%, qid ~24%
        assert_eq!(
            classify_pairing_member_admission(269, 210, 50, 1.4e-20, 80, 24),
            PairingMemberTier::SecondaryVerified
        );
        assert_eq!(
            classify_pairing_member_admission(269, 180, 30, 3.2e-12, 85, 22),
            PairingMemberTier::SecondaryVerified
        );
        // Low-coverage (<30%) partial domain hit or weak E-value must NOT be promoted to SecondaryVerified
        assert_ne!(
            classify_pairing_member_admission(269, 180, 20, 1e-6, 85, 22),
            PairingMemberTier::SecondaryVerified
        );
        assert_ne!(
            classify_pairing_member_admission(269, 180, 30, 0.05, 85, 22),
            PairingMemberTier::SecondaryVerified
        );

        // Verify strictly additive species rescue: existing Primary species keeps only Primary candidate
        let mut buckets = CollectedTaxBuckets::default();
        let sp_existing = TaxId::new(9606).expect("taxid");
        let sp_missing = TaxId::new(7955).expect("taxid");
        let c_primary = ChainTaxCandidate::without_operon_serial(
            SeqId::new(1).expect("seq"),
            ClusterId::new(1).expect("cid"),
            28,
        );
        let c_secondary_dup = ChainTaxCandidate::without_operon_serial(
            SeqId::new(2).expect("seq"),
            ClusterId::new(2).expect("cid"),
            34,
        );
        let c_secondary_new = ChainTaxCandidate::without_operon_serial(
            SeqId::new(3).expect("seq"),
            ClusterId::new(2).expect("cid"),
            24,
        );
        buckets.record(
            ClassifiedMemberTaxon::Species(sp_existing),
            PairingMemberTier::Primary,
            c_primary,
        );
        buckets.record(
            ClassifiedMemberTaxon::Species(sp_existing),
            PairingMemberTier::SecondaryVerified,
            c_secondary_dup,
        );
        buckets.record(
            ClassifiedMemberTaxon::Species(sp_missing),
            PairingMemberTier::SecondaryVerified,
            c_secondary_new,
        );
        buckets.merge_secondary_missing_taxa();
        assert_eq!(buckets.pairs.len(), 2);
        assert_eq!(buckets.pairs[0], (sp_existing, c_primary));
        assert_eq!(buckets.pairs[1], (sp_missing, c_secondary_new));
    }

    #[test]
    fn admits_excised_domain_members_on_multidomain_host_centroid() {
        // Mirrors 1NLW_BA (76 aa bHLH) hitting 500 aa host centroid at cov_q = 97%, mem_cov = 19% (~95 aa)
        assert_eq!(
            classify_pairing_member_admission(76, 500, 97, 1e-10, 19, 30),
            PairingMemberTier::SecondaryVerified
        );
        // Tiny fragment (mem_cov = 5% of 500 aa = 25 aa < 35 aa) still rejected
        assert_eq!(
            classify_pairing_member_admission(76, 500, 97, 1e-10, 5, 30),
            PairingMemberTier::Reject
        );
        // Non-finite E-value rejected
        assert_eq!(
            classify_pairing_member_admission(76, 500, 97, f64::NAN, 19, 30),
            PairingMemberTier::Reject
        );
    }
}
