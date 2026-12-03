//! Vault Header Annotation, `.pdom` Inter-Domain Linker, Clade $N_{\text{eff}}$, & Soluble Backup Ortholog Resolution
//! (`pvault_query::service::audit::linkers_orthologs`).

use crate::chain_eval::PrecomputedChainSpine;
use crate::domak_3d::segment_construct_domains_domak_3d;
use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto, ConstructTemplateMutationDto};
use crate::projection::AtomConstructProjection;
use pvault_3d::nerf::dist_sq;
use pvault_core::biophysics::{
    AaComposition, ConstructCompartmentIntent, InterDomainLinkerAuditDto,
    audit_inter_domain_linkers_with_optional_ca, build_engineered_linker_audit_dto,
    contains_core_synthetic_linker_motif,
};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::types::{
    Canonical, CanonicalPos1, ClusterId, Construct, ConstructSpan1, EcNumber, FamilyId,
    FrameProjection, Member, MemberPos0, PolymerGapRun, Residue, SecondaryStructure, SeqId,
    SubcellularLocation, canonicalize_polymer_gap_runs, polymer_sep_slice,
};
use pvault_query::colabfold::{
    ParsedFastaChain, SynthesizedMsaBundle, extract_canonical_query_accession,
    lookup_header_accession_seq_id,
};
use pvault_query::prosite::MatchedCatalogMotifDto;
use pvault_query::reader::VaultConservationExt;
use pvault_query::reader::VaultReader;
use pvault_query::reader::lookup::resolve_unmasked_protein_seed_seq_id_fast;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::extract_bracket_tag;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::global_uniprot_reference;
use pvault_storage::p3d::{AccessionDomainQuery, AfdbModelSelector, CrossTableJoinKey};
use pvault_storage::pdom::{extract_uniprot_protein_stem, is_canonical_uniprot_accession};
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

#[derive(Default)]
pub(crate) struct ChainVaultAnnotations {
    pub(crate) matched_accession: Option<String>,
    pub(crate) matched_seq_id: Option<u32>,
    pub(crate) cluster_id: Option<u32>,
    pub(crate) family_name: Option<String>,
    pub(crate) compartment_hints: Vec<String>,
}

fn push_unique_cofactor_hint(cofactor_hints: &mut Vec<String>, tag: String) {
    if !cofactor_hints.contains(&tag) {
        cofactor_hints.push(tag);
    }
}

pub(crate) fn extract_chain_header_annotations(
    chain: &ParsedFastaChain,
    compartment_hints: &mut Vec<String>,
    cofactor_hints: &mut Vec<String>,
) -> Option<u8> {
    let header_for_tags = if chain.raw_header.is_empty() {
        chain.header.as_str()
    } else {
        chain.raw_header.as_str()
    };
    if let Some(sub) = extract_bracket_tag(header_for_tags, "SUBCELL=") {
        compartment_hints.push(sub);
    }
    let ec = EcNumber::extract_from_description(header_for_tags);
    if let Some(ec_num) = ec {
        push_unique_cofactor_hint(cofactor_hints, format!("EC {}", ec_num.as_str()));
    }
    if let Some(cf) = extract_bracket_tag(header_for_tags, "COFACTOR=") {
        push_unique_cofactor_hint(cofactor_hints, cf);
    }
    ec.map(|e| e.top_level_class())
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum DomainRecordSource {
    PrimaryVault,
    DomainVault(usize),
}

impl DomainRecordSource {
    #[inline]
    fn reader<S: VaultStorage>(self, svc: crate::AuditSvc<'_, S>) -> Option<&VaultReader<S>> {
        match self {
            Self::PrimaryVault => Some(svc.0.reader().as_ref()),
            Self::DomainVault(idx) => svc.0.domain_vaults().get(idx).map(std::sync::Arc::as_ref),
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ResolvedDomainRecord {
    canon_span_1based: ConstructSpan1,
    source: DomainRecordSource,
    seq_id: Option<SeqId>,
    family_name: Option<String>,
    canonical_len_bounds: Option<(u16, u16)>,
}

#[derive(Clone)]
pub(crate) struct LabeledDomainSpan {
    pub(crate) span: ConstructSpan1,
    pub(crate) family_name: Option<String>,
    pub(crate) canonical_len_bounds: Option<(u16, u16)>,
}

/// Authoritative Phase 0B `PVDOM23` canonical Pfam length-bound truncation record (`INV-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PdomDomainTruncation {
    pub(crate) mapped_aa: u16,
    pub(crate) canon_len_aa: u16,
    pub(crate) family_p10_aa: u16,
    pub(crate) family_p50_aa: u16,
    pub(crate) family_label: Option<String>,
}

impl PdomDomainTruncation {
    /// Strict commutative/associative exact-rational total order (`mapped / p50` lower is worse;
    /// ties break by larger `family_p50_aa`, then smaller `mapped_aa`, then smaller `family_p10_aa`).
    #[inline]
    #[must_use]
    fn is_worse_than(&self, other: &Self) -> bool {
        let lhs = u32::from(self.mapped_aa) * u32::from(other.family_p50_aa.max(1));
        let rhs = u32::from(other.mapped_aa) * u32::from(self.family_p50_aa.max(1));
        lhs < rhs
            || (lhs == rhs
                && (self.family_p50_aa > other.family_p50_aa
                    || (self.family_p50_aa == other.family_p50_aa
                        && (self.mapped_aa < other.mapped_aa
                            || (self.mapped_aa == other.mapped_aa
                                && self.family_p10_aa < other.family_p10_aa)))))
    }
}

/// Replaces `slot` (and optional companion `locus_slot`) iff `incoming` is strictly worse than
/// the currently stored truncation (`INV-2`).
fn update_worst_truncation(
    slot: &mut Option<PdomDomainTruncation>,
    locus_slot: Option<&mut Option<ConstructSpan1>>,
    incoming: &PdomDomainTruncation,
    incoming_locus: Option<ConstructSpan1>,
) {
    if slot.as_ref().is_none_or(|cur| incoming.is_worse_than(cur)) {
        *slot = Some(incoming.clone());
        if let Some(loc_out) = locus_slot {
            *loc_out = incoming_locus;
        }
    }
}

/// Cohesive primary sequence anchors replacing unlabeled `(Option<SeqId>, Option<SeqId>)` tuples
/// across `.pdom` domain projection (`INV-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct PrimarySeqAnchors {
    matched_sid: Option<SeqId>,
    centroid_sid: Option<SeqId>,
}

impl PrimarySeqAnchors {
    #[inline]
    fn iter_unique(self) -> impl Iterator<Item = SeqId> {
        [
            self.matched_sid,
            self.centroid_sid.filter(|&s| Some(s) != self.matched_sid),
        ]
        .into_iter()
        .flatten()
    }

    #[inline]
    fn contains(self, sid: SeqId) -> bool {
        Some(sid) == self.matched_sid || Some(sid) == self.centroid_sid
    }
}

/// Closed 1-byte policy governing `PVDOM23` truncation evaluation (`INV-1`, `INV-2`):
/// `WindowedSubSliceVeto` strictly forbids emitting `TruncatedPdom` on a windowed
/// `DomainResidueMap` sub-slice.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum TruncationEvalPolicy {
    FullConstruct = 1,
    WindowedSubSliceVeto = 2,
}

const _: () = assert!(core::mem::size_of::<TruncationEvalPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TruncationEvalPolicy>>() == 1);

impl TruncationEvalPolicy {
    #[inline]
    const fn from_is_full_construct(is_full: bool) -> Self {
        if is_full {
            Self::FullConstruct
        } else {
            Self::WindowedSubSliceVeto
        }
    }

    #[inline]
    const fn allows_truncation(self) -> bool {
        matches!(self, Self::FullConstruct)
    }
}

/// Biologically valid full-length parent length floor (`max(p10, 80% * p50)`), matching
/// `evaluate_pdom_record_truncation` so slightly-below-median intact wild-type domains (e.g.
/// T4 Lysozyme `PF00959` `160 aa` vs `p50 = 162 aa`) qualify while `< 80%` partial-ORF `TrEMBL`
/// fragments do not (`INV-1`).
#[inline]
const fn pdom_full_length_floor_aa(p10: u16, p50: u16) -> usize {
    let p10_u = p10 as usize;
    let eighty_pct = ((p50 as usize).saturating_mul(4)) / 5;
    if p10_u >= eighty_pct {
        p10_u
    } else {
        eighty_pct
    }
}

#[inline]
fn is_classic_6char_uniprot_stem(stem: &str) -> bool {
    extract_canonical_uniprot_stem(stem).is_some_and(|ac| ac.len() == 6)
}

#[inline]
fn has_canonical_uniprot_stem(stem: &str) -> bool {
    extract_canonical_uniprot_stem(stem).is_some()
}

/// Exact integer basis-point ratio `min(num, den) * 10_000 / den` (`0` when `den == 0`).
#[inline]
fn ratio_capped_bp(num: usize, den: usize) -> u32 {
    if den == 0 {
        return 0;
    }
    let capped = num.min(den);
    u32::try_from(capped.saturating_mul(10_000) / den).unwrap_or(10_000)
}

/// Exact sorted-interval union residue coverage of `spans` in construct coordinates.
fn union_span_coverage_aa(spans: &[LabeledDomainSpan]) -> u32 {
    if spans.is_empty() {
        return 0;
    }
    let mut intervals: Vec<(u16, u16)> = spans
        .iter()
        .map(|d| (d.span.start_1based(), d.span.end_1based()))
        .collect();
    intervals.sort_unstable();
    let mut covered = 0u32;
    let mut cur_s = intervals[0].0;
    let mut cur_e = intervals[0].1;
    for &(s, e) in &intervals[1..] {
        if s <= cur_e.saturating_add(1) {
            cur_e = cur_e.max(e);
        } else {
            covered = covered.saturating_add(u32::from(cur_e - cur_s) + 1);
            cur_s = s;
            cur_e = e;
        }
    }
    covered.saturating_add(u32::from(cur_e - cur_s) + 1)
}

fn min_span_completeness_bp(spans: &[LabeledDomainSpan]) -> u32 {
    spans
        .iter()
        .filter_map(|d| {
            let (p10, p50) = d.canonical_len_bounds?;
            (p10 > 0 && p50 >= p10).then(|| ratio_capped_bp(d.span.len(), usize::from(p50)))
        })
        .min()
        .unwrap_or(0)
}

fn deterministic_span_digest(spans: &[LabeledDomainSpan]) -> (std::cmp::Reverse<u16>, u64) {
    let mut ordered: Vec<(u16, u16, &str)> = spans
        .iter()
        .map(|d| {
            (
                d.span.start_1based(),
                d.span.end_1based(),
                d.family_name.as_deref().unwrap_or(""),
            )
        })
        .collect();
    ordered.sort_unstable();
    let first_start = ordered.first().map_or(u16::MAX, |t| t.0);
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (s, e, fam) in ordered {
        for b in s.to_le_bytes().into_iter().chain(e.to_le_bytes()) {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in fam.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (std::cmp::Reverse(first_start), hash)
}

/// Parent-authority tuple `(parent_meets_full_length_floor, exact_id_bp.min(9_500),
/// is_classic_6char_uniprot, exact_id_bp)` gating curated 6-char Swiss-Prot preference strictly
/// to the `[95%, 100%]` same-protein band (`INV-1`).
type PdomParentAuthority = (bool, u32, bool, u32);

/// Closed 1-byte `UniProtKB` accession authority tier for `.pdom` candidate provenance (`INV-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
enum UniProtAccessionTier {
    /// Non-UniProt or unannotated accession stem.
    #[default]
    Other = 0,
    /// Canonical 10-character UniProtKB/TrEMBL accession stem (e.g. `A0A...`).
    Canonical10Char = 1,
    /// Curated classic 6-character Swiss-Prot/UniProtKB accession stem (e.g. `P69905`, `P42212`).
    Classic6Char = 2,
}

const _: () = assert!(core::mem::size_of::<UniProtAccessionTier>() == 1);

impl UniProtAccessionTier {
    #[inline]
    fn from_stem(stem: &str) -> Self {
        if is_classic_6char_uniprot_stem(stem) {
            Self::Classic6Char
        } else if has_canonical_uniprot_stem(stem) {
            Self::Canonical10Char
        } else {
            Self::Other
        }
    }

    #[inline]
    const fn is_canonical(self) -> bool {
        !matches!(self, Self::Other)
    }

    #[inline]
    const fn is_classic_6char(self) -> bool {
        matches!(self, Self::Classic6Char)
    }
}

/// Closed 1-byte span presence tier for `PdomProjectionRank`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
enum PdomSpanPresence {
    Empty = 0,
    NonEmpty = 1,
}

/// Closed 1-byte parent full-length floor status for `PdomProjectionRank` (`INV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
enum PdomParentFloorStatus {
    SubFloorOrUnbounded = 0,
    MeetsFullLengthFloor = 1,
}

/// 10%-wide Rost homology identity band width (`1_000 bp = 10%`), ensuring closer full-length
/// homologs (e.g., `63%` id `PF01547` on `M+MBP[26:]`) are never overridden by distant `< 40%`
/// clan-cousin homologs (`36%` id `PF13416`) solely due to a wider clan-cousin HMM while still
/// keeping same-protein siblings (`>= 90%` id -> band `9`) ranked by construct coverage.
const PDOM_ID_BAND_WIDTH_BP: u32 = 1_000;

/// Closed 1-byte intact full-length `.pdom` status for `PdomProjectionRank`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
enum PdomIntactnessStatus {
    TruncatedOrUnbounded = 0,
    IntactFullLength = 1,
}

const PDOM_SAME_PROTEIN_ID_CAP_BP: u32 = 9_500;

#[derive(Clone, Default)]
struct PdomProjectionResult {
    spans: Vec<LabeledDomainSpan>,
    truncated_domain: Option<PdomDomainTruncation>,
    truncated_locus: Option<ConstructSpan1>,
    has_canonical_bounds: bool,
    parent_meets_full_length_floor: bool,
    exact_id_bp: u32,
    min_parent_canon_len_bp: u32,
    uniprot_tier: UniProtAccessionTier,
}

impl PdomProjectionResult {
    #[inline]
    fn with_stem_provenance(mut self, stem: Option<&str>) -> Self {
        if let Some(s) = stem {
            self.uniprot_tier = self.uniprot_tier.max(UniProtAccessionTier::from_stem(s));
        }
        self
    }

    #[inline]
    const fn parent_authority(&self) -> PdomParentAuthority {
        let capped = if self.exact_id_bp > PDOM_SAME_PROTEIN_ID_CAP_BP {
            PDOM_SAME_PROTEIN_ID_CAP_BP
        } else {
            self.exact_id_bp
        };
        (
            self.parent_meets_full_length_floor,
            capped,
            self.uniprot_tier.is_classic_6char(),
            self.exact_id_bp,
        )
    }

    fn merge_meta_from(&mut self, other: &Self) {
        self.has_canonical_bounds |= other.has_canonical_bounds;
        if let Some(ref incoming) = other.truncated_domain {
            update_worst_truncation(
                &mut self.truncated_domain,
                Some(&mut self.truncated_locus),
                incoming,
                other.truncated_locus,
            );
        }
    }

    fn satisfies_inter_tier_early_exit(&self, construct_len: usize) -> bool {
        !self.spans.is_empty()
            && self.has_canonical_bounds
            && self.truncated_domain.is_none()
            && self.parent_meets_full_length_floor
            && self.uniprot_tier.is_classic_6char()
            && construct_len > 0
            && usize::try_from(union_span_coverage_aa(&self.spans))
                .unwrap_or(0)
                .saturating_mul(100)
                >= construct_len.saturating_mul(85)
    }
}

/// Accumulates construct-overlapping sequence identity and canonical parent length completeness
/// prior to the `>= 70%` intact-span filter (`INV-1`).
#[derive(Default)]
struct PdomCandidateOverlapStats {
    total_mapped: usize,
    total_exact: usize,
    bounded_count: usize,
    all_meet_floor: bool,
    min_parent_canon_len_bp: Option<u32>,
}

impl PdomCandidateOverlapStats {
    fn new() -> Self {
        Self {
            total_mapped: 0,
            total_exact: 0,
            bounded_count: 0,
            all_meet_floor: true,
            min_parent_canon_len_bp: None,
        }
    }

    fn record_overlap(
        &mut self,
        mapped: usize,
        exact: usize,
        canon_len: usize,
        canonical_len_bounds: Option<(u16, u16)>,
    ) {
        self.total_mapped = self.total_mapped.saturating_add(mapped);
        self.total_exact = self.total_exact.saturating_add(exact);
        if let Some((p10, p50)) = canonical_len_bounds
            && p10 > 0
            && p50 >= p10
        {
            self.bounded_count += 1;
            let floor = pdom_full_length_floor_aa(p10, p50);
            self.all_meet_floor &= canon_len >= floor;
            let bp = ratio_capped_bp(canon_len, usize::from(p50));
            self.min_parent_canon_len_bp =
                Some(self.min_parent_canon_len_bp.map_or(bp, |prev| prev.min(bp)));
        }
    }

    fn finalize(&self) -> (bool, u32, u32) {
        let parent_meets_floor = self.bounded_count > 0 && self.all_meet_floor;
        let exact_id_bp = ratio_capped_bp(self.total_exact, self.total_mapped);
        let min_canon_bp = self.min_parent_canon_len_bp.unwrap_or(0);
        (parent_meets_floor, exact_id_bp, min_canon_bp)
    }
}

/// Total, deterministic, permutation-invariant comparator ranking candidate `.pdom` projections
/// across primary stems, cluster siblings, and secondary homolog centroids (`INV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PdomProjectionRank {
    span_presence: PdomSpanPresence,
    parent_floor: PdomParentFloorStatus,
    id_band: u8,
    covered_construct_aa: u32,
    min_completeness_bp: u32,
    capped_exact_id_bp: u32,
    is_classic_6char_uniprot: bool,
    exact_id_bp: u32,
    intact_status: PdomIntactnessStatus,
    min_parent_canon_len_bp: u32,
    is_canonical_uniprot: bool,
    span_count: u16,
    truncation_tie_key: (bool, u16, std::cmp::Reverse<u16>, std::cmp::Reverse<u16>),
    span_digest: (std::cmp::Reverse<u16>, u64),
}

impl PdomProjectionRank {
    fn from_result(res: &PdomProjectionResult) -> Self {
        let trunc_key = match res.truncated_domain {
            Some(ref t) => (
                true,
                t.family_p50_aa,
                std::cmp::Reverse(t.mapped_aa),
                std::cmp::Reverse(t.family_p10_aa),
            ),
            None => (
                false,
                0,
                std::cmp::Reverse(u16::MAX),
                std::cmp::Reverse(u16::MAX),
            ),
        };
        let capped_exact_id_bp = res.exact_id_bp.min(PDOM_SAME_PROTEIN_ID_CAP_BP);
        let id_band = u8::try_from(capped_exact_id_bp / PDOM_ID_BAND_WIDTH_BP).unwrap_or(u8::MAX);
        Self {
            span_presence: if res.spans.is_empty() {
                PdomSpanPresence::Empty
            } else {
                PdomSpanPresence::NonEmpty
            },
            parent_floor: if res.parent_meets_full_length_floor {
                PdomParentFloorStatus::MeetsFullLengthFloor
            } else {
                PdomParentFloorStatus::SubFloorOrUnbounded
            },
            id_band,
            covered_construct_aa: union_span_coverage_aa(&res.spans),
            min_completeness_bp: min_span_completeness_bp(&res.spans),
            capped_exact_id_bp,
            is_classic_6char_uniprot: res.uniprot_tier.is_classic_6char(),
            exact_id_bp: res.exact_id_bp,
            intact_status: if res.has_canonical_bounds
                && res.truncated_domain.is_none()
                && res.parent_meets_full_length_floor
            {
                PdomIntactnessStatus::IntactFullLength
            } else {
                PdomIntactnessStatus::TruncatedOrUnbounded
            },
            min_parent_canon_len_bp: res.min_parent_canon_len_bp,
            is_canonical_uniprot: res.uniprot_tier.is_canonical(),
            span_count: u16::try_from(res.spans.len()).unwrap_or(u16::MAX),
            truncation_tie_key: trunc_key,
            span_digest: deterministic_span_digest(&res.spans),
        }
    }
}

#[derive(Clone)]
struct FullLengthParentTruncation {
    locus: Option<ConstructSpan1>,
    truncation: PdomDomainTruncation,
    from_zero_span_candidate: bool,
    parent_authority: PdomParentAuthority,
}

#[inline]
fn span_is_sub_floor_or_unbounded(sp: &LabeledDomainSpan) -> bool {
    match sp.canonical_len_bounds {
        Some((p10, p50)) if p10 > 0 && p50 >= p10 => {
            sp.span.len() < pdom_full_length_floor_aa(p10, p50)
        }
        _ => true,
    }
}

/// Exhaustive 3-case per-locus batch ranker for `.pdom` candidates (`INV-1`).
#[derive(Default)]
struct PdomBatchRanker {
    best: Option<(PdomProjectionRank, PdomProjectionResult)>,
    full_length_truncations: Vec<FullLengthParentTruncation>,
    fallback_any_truncation: Option<(Option<ConstructSpan1>, PdomDomainTruncation)>,
    any_has_canonical_bounds: bool,
}

impl PdomBatchRanker {
    fn merge_two(a: PdomProjectionResult, b: PdomProjectionResult) -> PdomProjectionResult {
        let mut ranker = Self::default();
        ranker.push(a, None);
        ranker.push(b, None);
        ranker.finish()
    }

    fn push(&mut self, cand: PdomProjectionResult, stem_hint: Option<&str>) {
        let cand = cand.with_stem_provenance(stem_hint);
        self.any_has_canonical_bounds |= cand.has_canonical_bounds;
        if let Some(ref tr) = cand.truncated_domain {
            if self
                .fallback_any_truncation
                .as_ref()
                .is_none_or(|(_, prev)| tr.is_worse_than(prev))
            {
                self.fallback_any_truncation = Some((cand.truncated_locus, tr.clone()));
            }
            if usize::from(tr.canon_len_aa)
                >= pdom_full_length_floor_aa(tr.family_p10_aa, tr.family_p50_aa)
            {
                self.full_length_truncations
                    .push(FullLengthParentTruncation {
                        locus: cand.truncated_locus,
                        truncation: tr.clone(),
                        from_zero_span_candidate: cand.spans.is_empty(),
                        parent_authority: cand.parent_authority(),
                    });
            }
        }
        let rank = PdomProjectionRank::from_result(&cand);
        if self
            .best
            .as_ref()
            .is_none_or(|(best_rank, _)| rank > *best_rank)
        {
            self.best = Some((rank, cand));
        }
    }

    fn adopt_truncation(
        winner: &mut PdomProjectionResult,
        locus: Option<ConstructSpan1>,
        truncation: &PdomDomainTruncation,
    ) {
        winner.has_canonical_bounds = true;
        update_worst_truncation(
            &mut winner.truncated_domain,
            Some(&mut winner.truncated_locus),
            truncation,
            locus,
        );
    }

    fn finish(self) -> PdomProjectionResult {
        let Some((_, mut winner)) = self.best else {
            return PdomProjectionResult::default();
        };
        // Case A: all candidates produced 0 spans — preserve worst full-length-parent truncation.
        if winner.spans.is_empty() {
            winner.has_canonical_bounds |= self.any_has_canonical_bounds;
            let mut adopted = false;
            for entry in &self.full_length_truncations {
                Self::adopt_truncation(&mut winner, entry.locus, &entry.truncation);
                adopted = true;
            }
            if !adopted && let Some((loc, tr)) = self.fallback_any_truncation {
                Self::adopt_truncation(&mut winner, loc, &tr);
            }
            return winner;
        }

        // Cases B & C: preserve disjoint unspanned-domain chops, sub-floor/unbounded overlapped
        // spans, and (in Case B, full-length parent winner) higher-authority 0-span parent overrides.
        let winner_auth = winner.parent_authority();
        let allow_high_auth_override = winner.parent_meets_full_length_floor;
        let single_span = winner.spans.len() == 1;
        let span_retains_entry = |sp: &LabeledDomainSpan, entry: &FullLengthParentTruncation| {
            span_is_sub_floor_or_unbounded(sp)
                || (allow_high_auth_override
                    && entry.from_zero_span_candidate
                    && entry.parent_authority > winner_auth
                    && sp.span.len() < usize::from(entry.truncation.family_p50_aa))
        };
        for entry in &self.full_length_truncations {
            let retain = match entry.locus {
                Some(loc) => {
                    let mut overlapped_any = false;
                    let mut retain_overlap = false;
                    for sp in &winner.spans {
                        if sp.span.overlaps(loc) {
                            overlapped_any = true;
                            if span_retains_entry(sp, entry) {
                                retain_overlap = true;
                            }
                        }
                    }
                    !overlapped_any || retain_overlap
                }
                None => single_span && span_retains_entry(&winner.spans[0], entry),
            };
            if retain {
                Self::adopt_truncation(&mut winner, entry.locus, &entry.truncation);
            }
        }
        winner
    }
}

fn resolve_family_name_in_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    family_id: u32,
    seq_id: SeqId,
) -> Option<String> {
    if let Some(fid) = FamilyId::new(family_id)
        && let Some(name) = reader.metadata().family_name(fid)
        && !name.is_empty()
    {
        return Some(name.to_owned());
    }
    reader
        .index_view()
        .cluster_id_for_seq(seq_id)
        .and_then(|cid| reader.family_for_cluster(cid))
        .map(|(_, name)| name.into_owned())
        .filter(|n| !n.is_empty())
}

fn push_unique_stem(out: &mut Vec<String>, cand: &str) {
    let trimmed = cand.trim();
    if trimmed.is_empty() || trimmed.len() > 96 {
        return;
    }
    if !out.iter().any(|s| s.eq_ignore_ascii_case(trimmed)) {
        out.push(trimmed.to_owned());
    }
}

fn strip_afdb_tile_suffix(s: &str) -> Option<&str> {
    let (prefix, frag) = s.rsplit_once("-F")?;
    if frag.is_empty() || !frag.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    is_canonical_uniprot_accession(prefix).then_some(prefix)
}

#[inline]
fn strip_uniref30_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix("UniRef30_").unwrap_or(trimmed)
}

/// Extracts a canonical 6- or 10-character `UniProtKB` accession stem from `raw`, returning `None`
/// for `UniParc` (`UPI...`) or non-`UniProtKB` accessions (`INV-1B-1`).
#[inline]
pub(crate) fn extract_canonical_uniprot_stem(raw: &str) -> Option<&str> {
    let cleaned = strip_uniref30_prefix(raw);
    if let Some(af) = AfdbModelSelector::parse(cleaned)
        && is_canonical_uniprot_accession(af.ac)
    {
        return Some(af.ac);
    }
    let stem = extract_uniprot_protein_stem(cleaned);
    if is_canonical_uniprot_accession(stem) {
        return Some(stem);
    }
    if let Some(base_ac) = strip_afdb_tile_suffix(stem) {
        return Some(base_ac);
    }
    let pa = AccessionDomainQuery::parse(cleaned);
    if is_canonical_uniprot_accession(pa.bare_accession) {
        return Some(pa.bare_accession);
    }
    strip_afdb_tile_suffix(pa.stem_without_range)
}

/// Returns `true` iff `raw` denotes a `UniParc` (`UPI...`) accession (`INV-1B-1`).
#[cfg(test)]
#[inline]
pub(crate) fn is_uniparc_accession(raw: &str) -> bool {
    let cleaned = strip_uniref30_prefix(raw);
    let stem = extract_uniprot_protein_stem(cleaned);
    stem.len() >= 10
        && stem
            .get(..3)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("UPI"))
}

fn push_expanded_query_stems(out: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(af) = AfdbModelSelector::parse(trimmed) {
        push_unique_stem(out, af.ac);
    }
    let pa = AccessionDomainQuery::parse(trimmed);
    if is_canonical_uniprot_accession(pa.bare_accession) {
        push_unique_stem(out, pa.bare_accession);
    }
    if let Some(base_ac) = strip_afdb_tile_suffix(pa.stem_without_range) {
        push_unique_stem(out, base_ac);
    }
    push_unique_stem(out, pa.stem_without_range);
    let stem = extract_uniprot_protein_stem(trimmed);
    if let Some(base_ac) = strip_afdb_tile_suffix(stem) {
        push_unique_stem(out, base_ac);
    }
    push_unique_stem(out, stem);
    let before_slash = trimmed.split('/').next().unwrap_or(trimmed);
    if let Some((prefix, rest)) = before_slash.split_once('|')
        && (prefix.eq_ignore_ascii_case("sp") || prefix.eq_ignore_ascii_case("tr"))
        && let Some((_ac, entry_tok)) = rest.split_once('|')
        && !entry_tok.is_empty()
        && !entry_tok.contains('|')
    {
        push_unique_stem(out, entry_tok);
    }
    push_unique_stem(out, before_slash);
}

fn matches_protein_stem_entry(acc: &str, stem: &str) -> bool {
    let acc_pa = AccessionDomainQuery::parse(acc);
    let acc_stem = extract_uniprot_protein_stem(acc);
    acc_stem.eq_ignore_ascii_case(stem)
        || acc_pa.stem_without_range.eq_ignore_ascii_case(stem)
        || (is_canonical_uniprot_accession(stem)
            && acc_pa.bare_accession.eq_ignore_ascii_case(stem))
}

fn map_pdom_loci_to_domain_records<S: VaultStorage>(
    reader: &VaultReader<S>,
    source: DomainRecordSource,
    loci: Vec<pvault_query::reader::lookup::PdomResolvedLocus>,
) -> Vec<ResolvedDomainRecord> {
    let dom = reader.domain_sidecar();
    loci.into_iter()
        .filter_map(|locus| {
            let cspan = locus.canon_span_1based?;
            let span = ConstructSpan1::from_raw_1based(cspan.start_1based(), cspan.end_1based())?;
            let canonical_len_bounds =
                dom.and_then(|d| d.family_canonical_len_bounds(locus.family_id));
            Some(ResolvedDomainRecord {
                canon_span_1based: span,
                source,
                seq_id: Some(locus.seq_id),
                family_name: resolve_family_name_in_reader(reader, locus.family_id, locus.seq_id),
                canonical_len_bounds,
            })
        })
        .collect()
}

fn resolve_domain_records_for_seq_id_in_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    source: DomainRecordSource,
    umask: Option<&RoaringBitmap>,
    seq_id: SeqId,
) -> Vec<ResolvedDomainRecord> {
    let Some(loci) =
        pvault_query::reader::lookup::collect_pdom_csr_loci_for_seq_id(reader, seq_id, umask)
    else {
        return Vec::new();
    };
    map_pdom_loci_to_domain_records(reader, source, loci)
}

fn resolve_domain_records_in_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    source: DomainRecordSource,
    umask: Option<&RoaringBitmap>,
    stem: &str,
) -> Vec<ResolvedDomainRecord> {
    if stem.is_empty() {
        return Vec::new();
    }
    let dom = reader.domain_sidecar();
    let mut single_csr: Option<Vec<ResolvedDomainRecord>> = None;
    if let Some(loci) = pvault_query::reader::lookup::collect_pdom_csr_loci_for_stem(
        reader,
        stem,
        &[],
        umask,
        pvault_query::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
    ) {
        let seeded = map_pdom_loci_to_domain_records(reader, source, loci);
        if seeded.len() >= 2 {
            return seeded;
        }
        if seeded.len() == 1 {
            single_csr = Some(seeded);
        }
    }
    let limit = NonZeroU32::new(256).unwrap_or(NonZeroU32::MIN);
    let hits = reader.metadata().scan_accession_prefix(stem, limit);
    if hits.is_empty() {
        return single_csr.unwrap_or_default();
    }
    if dom.is_some_and(|d| d.has_protein_csr()) {
        for (seq_id, acc) in &hits {
            if matches_protein_stem_entry(acc, stem) {
                let csr_spans =
                    resolve_domain_records_for_seq_id_in_reader(reader, source, umask, *seq_id);
                if csr_spans.len() >= 2 {
                    return csr_spans;
                }
                if csr_spans.len() == 1 && single_csr.is_none() {
                    single_csr = Some(csr_spans);
                }
            }
        }
    }
    if let Some(single) = single_csr {
        return single;
    }
    let mut spans = Vec::with_capacity(hits.len());
    for (seq_id, acc) in hits {
        if umask.is_some_and(|m| !m.contains(seq_id.get()))
            || !matches_protein_stem_entry(&acc, stem)
        {
            continue;
        }
        let family_id = dom
            .and_then(|d| d.family_id_for_seq(seq_id))
            .map_or(0, FamilyId::get);
        let canonical_len_bounds = (family_id != 0)
            .then(|| dom.and_then(|d| d.family_canonical_len_bounds(family_id)))
            .flatten();
        let span_opt = dom
            .and_then(|d| d.domain_bounds_for_seq(seq_id))
            .and_then(|(s, e)| ConstructSpan1::from_raw_1based(s.get(), e.get()))
            .or_else(|| {
                pvault_storage::metadata::index::parse_accession_residue_span(&acc).and_then(|sp| {
                    ConstructSpan1::from_raw_1based(sp.start_1based(), sp.end_1based())
                })
            });
        if let Some(span) = span_opt {
            spans.push(ResolvedDomainRecord {
                canon_span_1based: span,
                source,
                seq_id: Some(seq_id),
                family_name: resolve_family_name_in_reader(reader, family_id, seq_id),
                canonical_len_bounds,
            });
        }
    }
    spans.sort_unstable_by_key(|r| r.canon_span_1based);
    spans.dedup_by_key(|r| r.canon_span_1based);
    spans
}

/// Populates reviewed subcellular compartment hints for `sid` from `MetadataIndex` location
/// bitmaps, `[SUBCELL=...]` header tags, and `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10` outer-membrane
/// description heuristics. Shared between `domains_linkers.rs` and `chain_eval/frames.rs`.
pub(crate) fn populate_reviewed_compartment_hints(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    desc: &str,
    compartment_hints: &mut Vec<String>,
) {
    if compartment_hints.is_empty() {
        for loc in SubcellularLocation::ALL {
            if meta.bitmap_for_location(loc).contains(sid.get()) {
                compartment_hints.push(loc.as_str().to_owned());
            }
        }
        if compartment_hints.is_empty()
            && let Some(sub) = extract_bracket_tag(desc, "SUBCELL=")
        {
            compartment_hints.push(sub);
        }
    }
    // INV-D2-OUTER-MEMBRANE-BETA-BARREL-10: preserve explicit `outer_membrane` provenance both
    // from `[SUBCELL=...]` tags (synthetic/custom headers) and from production Swiss-Prot
    // descriptions (`"outer membrane"` / `"porin"`) paired with `CellMembrane`, since `pvault-ingest`
    // maps `cell_outer_membrane` into `SubcellularLocation::CellMembrane` without writing `[SUBCELL=]`.
    let has_outer_hint = compartment_hints.iter().any(|h| {
        h.eq_ignore_ascii_case("outer_membrane") || h.eq_ignore_ascii_case("cell_outer_membrane")
    });
    if !has_outer_hint {
        let subcell_mentions_outer = extract_bracket_tag(desc, "SUBCELL=").is_some_and(|s| {
            let low = s.to_ascii_lowercase();
            low.contains("outer membrane") || low.contains("outer_membrane")
        });
        let desc_lower = desc.to_ascii_lowercase();
        let desc_mentions_outer_barrel = (meta
            .bitmap_for_location(SubcellularLocation::CellMembrane)
            .contains(sid.get())
            || desc_lower.contains("outer membrane"))
            && (desc_lower.contains("outer membrane") || desc_lower.contains("porin"));
        if subcell_mentions_outer || desc_mentions_outer_barrel {
            compartment_hints.push("outer_membrane".to_owned());
        }
    }
}

fn populate_member_vault_annotations(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    matched_accession: &mut Option<String>,
    compartment_hints: &mut Vec<String>,
    cofactor_hints: &mut Vec<String>,
) {
    let Ok((acc, desc)) = meta.get_header(sid) else {
        return;
    };
    *matched_accession = Some(acc);
    populate_reviewed_compartment_hints(meta, sid, &desc, compartment_hints);
    if let Some(ec) = EcNumber::extract_from_description(&desc)
        .map(|e| e.as_str().to_owned())
        .or_else(|| extract_bracket_tag(&desc, "EC="))
    {
        push_unique_cofactor_hint(cofactor_hints, format!("EC {ec}"));
    }
    if let Some(cf) = extract_bracket_tag(&desc, "COFACTOR=") {
        push_unique_cofactor_hint(cofactor_hints, cf);
    }
}

/// Minimum mapped residues (`20 aa`), canonical overlap (`20%`), exact sequence identity
/// (`>= 40%`, strictly above the Rost 1999 twilight zone so unrelated paralog/fusion domains such
/// as `2SRC` SH3 vs `FGR_FSVGR` Actin and de novo helical bundles never cross-trigger), and
/// BLOSUM62 conservation (`>= 50%`) defining the Construct-Overlap Precondition for `PVDOM23`
/// canonical length bounds (`INV-2`).
const PDOM_TRUNC_MIN_MAPPED_AA: usize = 20;
const PDOM_TRUNC_MIN_OVERLAP_PCT: usize = 20;
const PDOM_TRUNC_MIN_EXACT_ID_PCT: usize = 40;
const PDOM_TRUNC_NEAR_EXACT_ID_PCT: usize = 85;
const PDOM_TRUNC_MIN_MISSING_AA: usize = 15;

struct PdomTruncationSample<'a> {
    mapped: usize,
    canon_len: usize,
    exact: usize,
    conserved: usize,
    canonical_len_bounds: Option<(u16, u16)>,
    family_name: Option<&'a str>,
    truncation_policy: TruncationEvalPolicy,
}

#[inline]
fn record_satisfies_overlap_precondition(
    mapped: usize,
    canon_len: usize,
    exact: usize,
    conserved: usize,
    canonical_len_bounds: Option<(u16, u16)>,
) -> bool {
    if mapped < PDOM_TRUNC_MIN_MAPPED_AA
        || canon_len == 0
        || exact.saturating_mul(100) < mapped.saturating_mul(PDOM_TRUNC_MIN_EXACT_ID_PCT)
        || conserved.saturating_mul(2) < mapped
    {
        return false;
    }
    let ref_domain_len = match canonical_len_bounds {
        Some((p10, p50)) if p10 > 0 && p50 >= p10 => canon_len.max(usize::from(p50)),
        _ => canon_len,
    };
    mapped.saturating_mul(100) >= ref_domain_len.saturating_mul(PDOM_TRUNC_MIN_OVERLAP_PCT)
}

/// Evaluates `INV-2` strictly monotonic `.pdom` truncation over the Construct-Overlap & True
/// Homology regime (`mapped >= 20`, `mapped >= 20% * max(canon_len, p50)`, `exact >= 40% * mapped`,
/// `conserved >= 50% * mapped`):
/// - For near-exact same-protein parents (`exact >= 85% * mapped`), `missing >= 15 && mapped < p50`
///   catches genuine terminal chops even when `TrEMBL` partial ORFs pull `p10` down to `37%..48%`
///   of `p50` (e.g., `PF00194` CAH2 `p10=112/p50=235`, `PF01353` GFP `p10=78/p50=211`), while
///   intact wild-type proteins (`missing == 0`) remain unconditionally at 0% FPR.
/// - For divergent homolog parents (`40% <= exact < 85%`), `missing >= 15 && mapped < max(p10, 80% * p50)`
///   absorbs natural inter-species length variation while remaining immune to `TrEMBL`-fragment
///   `p10` deflation.
///
/// Returns `(overlaps_with_valid_bounds, Option<PdomDomainTruncation>)`.
#[must_use]
fn evaluate_pdom_record_truncation(
    sample: &PdomTruncationSample<'_>,
) -> (bool, Option<PdomDomainTruncation>) {
    let Some((p10, p50)) = sample.canonical_len_bounds else {
        return (false, None);
    };
    if p10 == 0 || p50 < p10 || sample.canon_len == 0 {
        return (false, None);
    }
    if !record_satisfies_overlap_precondition(
        sample.mapped,
        sample.canon_len,
        sample.exact,
        sample.conserved,
        sample.canonical_len_bounds,
    ) {
        return (false, None);
    }
    let missing = sample.canon_len.saturating_sub(sample.mapped);
    let floor_aa = if sample.exact.saturating_mul(100)
        >= sample.mapped.saturating_mul(PDOM_TRUNC_NEAR_EXACT_ID_PCT)
    {
        usize::from(p50)
    } else {
        pdom_full_length_floor_aa(p10, p50)
    };
    let allow = sample.truncation_policy.allows_truncation();
    let trunc = if allow && missing >= PDOM_TRUNC_MIN_MISSING_AA && sample.mapped < floor_aa {
        Some(PdomDomainTruncation {
            mapped_aa: u16::try_from(sample.mapped).unwrap_or(u16::MAX),
            canon_len_aa: u16::try_from(sample.canon_len).unwrap_or(u16::MAX),
            family_p10_aa: p10,
            family_p50_aa: p50,
            family_label: sample.family_name.map(str::to_owned),
        })
    } else {
        None
    };
    (allow, trunc)
}

struct MemberTailProjection {
    span: Option<ConstructSpan1>,
    mapped_locus: Option<ConstructSpan1>,
    has_canonical_bounds: bool,
    truncated_domain: Option<PdomDomainTruncation>,
    overlapped: bool,
    mapped: usize,
    exact: usize,
    canon_len: usize,
}

#[derive(Copy, Clone, Default)]
struct MemberBlosum62Stats {
    mapped: usize,
    exact: usize,
    conserved: usize,
    first_rel: Option<usize>,
    last_rel: Option<usize>,
}

fn project_member_blosum62_stats(member: &[Residue], target: &[Residue]) -> MemberBlosum62Stats {
    if member.is_empty() || target.is_empty() {
        return MemberBlosum62Stats::default();
    }
    let proj = FrameProjection::<Member, Construct>::build(member, target);
    let mut stats = MemberBlosum62Stats::default();
    for (m_idx, &m_res) in member.iter().enumerate() {
        if let Some(m0) = MemberPos0::try_from_usize(m_idx)
            && let Some(c0) = proj.project_0based(m0)
        {
            let c_rel = c0.as_usize();
            let Some(&c_res) = target.get(c_rel) else {
                continue;
            };
            stats.mapped += 1;
            if m_res == c_res {
                stats.exact += 1;
                stats.conserved += 1;
            } else if BLOSUM62_SCORES[m_res.as_usize()][c_res.as_usize()] > 0 {
                stats.conserved += 1;
            }
            stats.first_rel = Some(stats.first_rel.map_or(c_rel, |prev| prev.min(c_rel)));
            stats.last_rel = Some(stats.last_rel.map_or(c_rel, |prev| prev.max(c_rel)));
        }
    }
    stats
}

fn project_member_domain_onto_construct_tail(
    member_seq: &[Residue],
    rem_construct: &[Residue],
    offset_0based: usize,
    canonical_len_bounds: Option<(u16, u16)>,
    family_name: Option<&str>,
    truncation_policy: TruncationEvalPolicy,
) -> MemberTailProjection {
    if member_seq.is_empty() || rem_construct.is_empty() {
        return MemberTailProjection {
            span: None,
            mapped_locus: None,
            has_canonical_bounds: false,
            truncated_domain: None,
            overlapped: false,
            mapped: 0,
            exact: 0,
            canon_len: member_seq.len(),
        };
    }
    let stats = project_member_blosum62_stats(member_seq, rem_construct);
    let mapped_locus = stats
        .first_rel
        .zip(stats.last_rel)
        .and_then(|(s_rel, e_rel)| {
            let s1 = u16::try_from(offset_0based.checked_add(s_rel)?.checked_add(1)?).ok()?;
            let e1 = u16::try_from(offset_0based.checked_add(e_rel)?.checked_add(1)?).ok()?;
            ConstructSpan1::from_raw_1based(s1, e1)
        });
    let overlapped = record_satisfies_overlap_precondition(
        stats.mapped,
        member_seq.len(),
        stats.exact,
        stats.conserved,
        canonical_len_bounds,
    );
    // Evaluate PVDOM23 truncation strictly BEFORE the >= 70% intact-domain filter (`INV-2`).
    let (mut has_canonical_bounds, truncated_domain) =
        evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: stats.mapped,
            canon_len: member_seq.len(),
            exact: stats.exact,
            conserved: stats.conserved,
            canonical_len_bounds,
            family_name,
            truncation_policy,
        });
    if stats.mapped * 10 < member_seq.len() * 7 || stats.conserved * 2 < stats.mapped {
        return MemberTailProjection {
            span: None,
            mapped_locus,
            has_canonical_bounds,
            truncated_domain,
            overlapped,
            mapped: stats.mapped,
            exact: stats.exact,
            canon_len: member_seq.len(),
        };
    }
    let span = mapped_locus;
    if span.is_some() && canonical_len_bounds.is_some_and(|(p10, p50)| p10 > 0 && p50 >= p10) {
        has_canonical_bounds = true;
    }
    MemberTailProjection {
        span,
        mapped_locus,
        has_canonical_bounds,
        truncated_domain,
        overlapped: overlapped || span.is_some(),
        mapped: stats.mapped,
        exact: stats.exact,
        canon_len: member_seq.len(),
    }
}

/// Minimum internal unmapped construct jump (`45 aa`) that splits a projected canonical `.pdom`
/// domain into separate constituent segments (e.g., `ADRB2-T4L` ICL3 insertion chimera, `RW-4`).
const PDOM_DISCONTINUOUS_SPLIT_GAP_AA: u16 = 45;
/// Minimum per-segment width (`30 aa`) required when emitting split discontinuous `.pdom` segments.
const PDOM_DISCONTINUOUS_MIN_SEG_LEN: u16 = 30;
/// Maximum boundary-touch overlap (`5 aa`) trimmed at midpoint instead of dropping the second
/// `.pdom` domain during `normalize_non_overlapping_labeled_domains` (`RW-4`).
const PDOM_BOUNDARY_TOUCH_MAX_OVERLAP_AA: u16 = 5;
const PDOM_BOUNDARY_TOUCH_MIN_REMAINING_AA: u16 = 15;

fn push_projected_canonical_runs(
    mapped_q: &mut Vec<u16>,
    rec: &ResolvedDomainRecord,
    prev_end_1b: &mut u16,
    has_canonical_bounds: &mut bool,
    out: &mut Vec<LabeledDomainSpan>,
) -> bool {
    mapped_q.sort_unstable();
    mapped_q.dedup();
    let mut runs: Vec<(u16, u16)> = Vec::with_capacity(2);
    let mut run_s = mapped_q[0];
    let mut run_e = mapped_q[0];
    for &q in &mapped_q[1..] {
        if q.saturating_sub(run_e) >= PDOM_DISCONTINUOUS_SPLIT_GAP_AA {
            runs.push((run_s, run_e));
            run_s = q;
        }
        run_e = q;
    }
    runs.push((run_s, run_e));
    let is_split = runs.len() >= 2;
    let mut emitted = false;
    for (qs, qe) in runs {
        let width = qe.saturating_sub(qs).saturating_add(1);
        if is_split && width < PDOM_DISCONTINUOUS_MIN_SEG_LEN {
            continue;
        }
        if qs > *prev_end_1b
            && let Some(span) = ConstructSpan1::from_raw_1based(qs, qe)
        {
            if rec
                .canonical_len_bounds
                .is_some_and(|(p10, p50)| p10 > 0 && p50 >= p10)
            {
                *has_canonical_bounds = true;
            }
            out.push(LabeledDomainSpan {
                span,
                family_name: rec.family_name.clone(),
                canonical_len_bounds: rec.canonical_len_bounds,
            });
            *prev_end_1b = qe;
            emitted = true;
        }
    }
    emitted
}

fn project_canonical_domains_with_parent(
    parent_seq: &[Residue],
    construct_residues: &[Residue],
    records: &[ResolvedDomainRecord],
    truncation_policy: TruncationEvalPolicy,
) -> PdomProjectionResult {
    let proj = FrameProjection::<Canonical, Construct>::build(parent_seq, construct_residues);
    let mut out: Vec<LabeledDomainSpan> = Vec::with_capacity(records.len());
    let mut truncated_domain: Option<PdomDomainTruncation> = None;
    let mut truncated_locus: Option<ConstructSpan1> = None;
    let mut has_canonical_bounds = false;
    let mut overlap_stats = PdomCandidateOverlapStats::new();
    let mut prev_end_1b = 0u16;
    for rec in records {
        let cs = rec.canon_span_1based.start_1based();
        let ce = rec.canon_span_1based.end_1based();
        if usize::from(ce) > parent_seq.len() {
            continue;
        }
        let canon_len = usize::from(ce - cs) + 1;
        let mut mapped = 0usize;
        let mut exact = 0usize;
        let mut conserved = 0usize;
        let mut mapped_q: Vec<u16> = Vec::with_capacity(canon_len);
        for c_pos in cs..=ce {
            if let Some(cp1) = CanonicalPos1::new(c_pos)
                && let Some(qp1) = proj.project_1based(cp1)
            {
                let q = qp1.get();
                let Some(&p_res) = parent_seq.get(usize::from(c_pos - 1)) else {
                    continue;
                };
                let Some(&c_res) = construct_residues.get(usize::from(q - 1)) else {
                    continue;
                };
                mapped += 1;
                if p_res == c_res {
                    exact += 1;
                    conserved += 1;
                } else if BLOSUM62_SCORES[p_res.as_usize()][c_res.as_usize()] > 0 {
                    conserved += 1;
                }
                mapped_q.push(q);
            }
        }
        let mapped_locus = mapped_q
            .iter()
            .copied()
            .min()
            .zip(mapped_q.iter().copied().max())
            .and_then(|(s, e)| ConstructSpan1::from_raw_1based(s, e));
        let pre_overlapped = record_satisfies_overlap_precondition(
            mapped,
            canon_len,
            exact,
            conserved,
            rec.canonical_len_bounds,
        );
        // Evaluate PVDOM23 truncation strictly BEFORE the >= 70% intact-domain filter (`INV-2`).
        let (ov_bounds, rec_trunc) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped,
            canon_len,
            exact,
            conserved,
            canonical_len_bounds: rec.canonical_len_bounds,
            family_name: rec.family_name.as_deref(),
            truncation_policy,
        });
        has_canonical_bounds |= ov_bounds;
        if let Some(ref incoming) = rec_trunc {
            update_worst_truncation(
                &mut truncated_domain,
                Some(&mut truncated_locus),
                incoming,
                mapped_locus,
            );
        }
        let emitted =
            if mapped * 10 >= canon_len * 7 && conserved * 2 >= mapped && !mapped_q.is_empty() {
                push_projected_canonical_runs(
                    &mut mapped_q,
                    rec,
                    &mut prev_end_1b,
                    &mut has_canonical_bounds,
                    &mut out,
                )
            } else {
                false
            };
        if pre_overlapped || emitted {
            overlap_stats.record_overlap(mapped, exact, canon_len, rec.canonical_len_bounds);
        }
    }
    let (parent_meets_full_length_floor, exact_id_bp, min_parent_canon_len_bp) =
        overlap_stats.finalize();
    PdomProjectionResult {
        spans: out,
        truncated_domain,
        truncated_locus,
        has_canonical_bounds,
        parent_meets_full_length_floor,
        exact_id_bp,
        min_parent_canon_len_bp,
        uniprot_tier: UniProtAccessionTier::Other,
    }
}

fn brick_slice_is_conserved(parent_slice: &[Residue], brick_seq: &[Residue]) -> bool {
    if parent_slice.is_empty() || brick_seq.is_empty() {
        return false;
    }
    if parent_slice.len() == brick_seq.len() {
        let conserved = parent_slice
            .iter()
            .zip(brick_seq)
            .filter(|&(&a, &b)| a == b || BLOSUM62_SCORES[a.as_usize()][b.as_usize()] > 0)
            .count();
        return conserved * 2 >= brick_seq.len();
    }
    let stats = project_member_blosum62_stats(brick_seq, parent_slice);
    let min_len = parent_slice.len().min(brick_seq.len());
    stats.mapped * 5 >= min_len * 3 && stats.conserved * 2 >= stats.mapped
}

/// Compact 3-byte pre-DOMAK `.pdom` family summary preserved strictly prior to DOMAK 3D
/// segmentation (`INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`, `INV-1B-2`, `INV-W1B-COFACTOR-MOTIF-7`,
/// `RW-3`, `RW-11`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PdomFamilySummary {
    flags: u8,
    v_set_count: u8,
    c1_set_count: u8,
}

const _: () = assert!(core::mem::size_of::<PdomFamilySummary>() == 3);

impl PdomFamilySummary {
    const FLAG_OUTER_MEMBRANE_BETA_BARREL: u8 = 1 << 0;
    const FLAG_IG_DOMAIN: u8 = 1 << 1;
    const FLAG_NON_IG_DOMAIN: u8 = 1 << 2;
    const FLAG_CYTOCHROME_C_DOMAIN: u8 = 1 << 3;

    #[inline]
    pub(crate) fn record_family_name(&mut self, fname: &str) {
        let trimmed = fname.trim();
        if trimmed.is_empty() {
            return;
        }
        if pvault_core::types::is_pfam_outer_membrane_beta_barrel(trimmed) {
            self.flags |= Self::FLAG_OUTER_MEMBRANE_BETA_BARREL;
        }
        if is_ig_pfam_family_name(trimmed) {
            self.flags |= Self::FLAG_IG_DOMAIN;
            if is_ig_v_set_pfam_family_name(trimmed) {
                self.v_set_count = self.v_set_count.saturating_add(1);
            } else if is_ig_c1_set_pfam_family_name(trimmed) {
                self.c1_set_count = self.c1_set_count.saturating_add(1);
            }
        } else {
            self.flags |= Self::FLAG_NON_IG_DOMAIN;
        }
        if pvault_core::types::is_pfam_cytochrome_c_family(trimmed) {
            self.flags |= Self::FLAG_CYTOCHROME_C_DOMAIN;
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_outer_membrane_beta_barrel(self) -> bool {
        (self.flags & Self::FLAG_OUTER_MEMBRANE_BETA_BARREL) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_ig_domain(self) -> bool {
        (self.flags & Self::FLAG_IG_DOMAIN) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_non_ig_domain(self) -> bool {
        (self.flags & Self::FLAG_NON_IG_DOMAIN) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_cytochrome_c_domain(self) -> bool {
        (self.flags & Self::FLAG_CYTOCHROME_C_DOMAIN) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn v_set_count(self) -> u8 {
        self.v_set_count
    }

    #[inline]
    #[must_use]
    pub(crate) const fn c1_set_count(self) -> u8 {
        self.c1_set_count
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn from_ig_counts(
        has_ig_domain: bool,
        has_non_ig_domain: bool,
        v_set_count: u8,
        c1_set_count: u8,
    ) -> Self {
        let mut flags = 0u8;
        if has_ig_domain || v_set_count > 0 || c1_set_count > 0 {
            flags |= Self::FLAG_IG_DOMAIN;
        }
        if has_non_ig_domain {
            flags |= Self::FLAG_NON_IG_DOMAIN;
        }
        Self {
            flags,
            v_set_count,
            c1_set_count,
        }
    }
}

/// Provenance of pre-DOMAK `.pdom` spans separating homology-projected spans (which are invariant
/// to mature-core single-point mutations and eligible to anchor `evaluate_chain_predicted_sp_clamp`)
/// from exact-sequence-only `ReviewedReferenceHint` display fallbacks
/// (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum PdomSpanOrigin {
    #[default]
    HomologyProjected = 1,
    ReviewedExactReferenceFallback = 2,
}

const _: () = assert!(core::mem::size_of::<PdomSpanOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PdomSpanOrigin>>() == 1);

#[derive(Clone, Default)]
pub(crate) struct PreDomakPdomResult {
    pub(crate) spans: Vec<LabeledDomainSpan>,
    pub(crate) sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(crate) cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    pub(crate) family_summary: PdomFamilySummary,
    pub(crate) truncated_domain: Option<PdomDomainTruncation>,
    pub(crate) has_canonical_bounds: bool,
    pub(crate) origin: PdomSpanOrigin,
}

impl PreDomakPdomResult {
    /// Derives authoritative Phase 0B `PVDOM23` [`DomainCompleteness`] directly from post-backfill
    /// `PreDomakPdomResult` (`INV-2`).
    #[must_use]
    pub(crate) const fn domain_completeness(&self) -> crate::chain_eval::DomainCompleteness {
        if let Some(ref t) = self.truncated_domain {
            crate::chain_eval::DomainCompleteness::TruncatedPdom {
                mapped_aa: t.mapped_aa,
                family_p10_aa: t.family_p10_aa,
                family_p50_aa: t.family_p50_aa,
            }
        } else if self.has_canonical_bounds {
            crate::chain_eval::DomainCompleteness::Complete
        } else {
            crate::chain_eval::DomainCompleteness::NotApplicable
        }
    }
}

pub(crate) struct ChainDomainsAndLinkers {
    pub(crate) domains: Vec<ConstructDomainSpanDto>,
    pub(crate) pdom_sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(crate) pdom_cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    pub(crate) pdom_summary: PdomFamilySummary,
    pub(crate) template_mutations: Vec<ConstructTemplateMutationDto>,
    pub(crate) inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
}

#[inline]
fn pfam_base_token(name: &str) -> &str {
    let trimmed = name.trim();
    trimmed.split(['.', ' ']).next().unwrap_or(trimmed)
}

#[inline]
fn matches_pfam_family_token(name: &str, accessions: &[&str], short_names: &[&str]) -> bool {
    let trimmed = name.trim();
    let base = pfam_base_token(trimmed);
    accessions.iter().any(|acc| base.eq_ignore_ascii_case(acc))
        || short_names
            .iter()
            .any(|short| trimmed.eq_ignore_ascii_case(short))
}

#[inline]
fn matches_pfam_family_in_delimited_label(
    label: &str,
    accessions: &[&str],
    short_names: &[&str],
) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return false;
    }
    if matches_pfam_family_token(trimmed, accessions, short_names) {
        return true;
    }
    trimmed
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | ';'))
        .any(|tok| !tok.is_empty() && matches_pfam_family_token(tok, accessions, short_names))
}

#[inline]
fn is_sumo_rad60_pfam(name: &str) -> bool {
    matches_pfam_family_token(name, &["PF11976"], &["Rad60-SLD"])
}

#[inline]
fn is_ubiquitin_fold_pfam(name: &str) -> bool {
    matches_pfam_family_token(name, &["PF00240"], &["ubiquitin"])
}

#[inline]
fn is_mbp_pfam(name: &str) -> bool {
    matches_pfam_family_token(name, &["PF01547"], &["SBP_bac_1"])
}

#[inline]
fn is_gst_n_pfam(name: &str) -> bool {
    matches_pfam_family_token(name, &["PF02798"], &["GST_N"])
}

#[inline]
fn is_gst_c_pfam(name: &str) -> bool {
    matches_pfam_family_token(name, &["PF00043", "PF14497"], &["GST_C", "GST_C_3"])
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum LargeFusionTagKind {
    SumoRad60,
    SumoUbiquitinFold,
    Mbp,
    Gst,
}

impl LargeFusionTagKind {
    const fn to_terminal_tag_kind(self) -> pvault_core::biophysics::TerminalTagKind {
        match self {
            Self::SumoRad60 | Self::SumoUbiquitinFold => {
                pvault_core::biophysics::TerminalTagKind::Sumo
            }
            Self::Mbp => pvault_core::biophysics::TerminalTagKind::Mbp,
            Self::Gst => pvault_core::biophysics::TerminalTagKind::Gst,
        }
    }
}

fn has_sumo_c_term_tail(residues: &[Residue], gg_start: usize) -> bool {
    gg_start >= 2
        && matches!(residues[gg_start - 2], Residue::Q | Residue::E | Residue::T)
        && matches!(
            residues[gg_start - 1],
            Residue::I | Residue::T | Residue::V | Residue::A
        )
}

enum Ulp1SumoSite {
    Cleavable {
        cut: usize,
    },
    BlockedProP1Prime {
        cut: usize,
        motif_span: ConstructSpan1,
    },
}

/// Scans the SUMO C-terminal junction window for the first diglycine (`GG`) motif, halting
/// immediately if `P1' == Pro` (`GG|P`, `RW-1`) so a sterically blocked SUMO site can never skip
/// past `GG|P` to falsely match an internal downstream cargo `GG` (e.g., KRAS P-loop `GAGGVG`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "residues.len() is bounded by MAX_AUDIT_RESIDUES <= u16::MAX"
)]
fn find_ulp1_sumo_site(
    residues: &[Residue],
    dom_end_1b: usize,
    require_sumo_tail: bool,
) -> Option<Ulp1SumoSite> {
    let scan_start = dom_end_1b.saturating_sub(2);
    let scan_end = dom_end_1b.saturating_add(20).min(residues.len());
    for pos in scan_start..scan_end {
        if pos + 2 >= residues.len() {
            break;
        }
        if residues[pos] != Residue::G || residues[pos + 1] != Residue::G {
            continue;
        }
        if require_sumo_tail && !has_sumo_c_term_tail(residues, pos) {
            continue;
        }
        let gg_end = pos + 2;
        if residues[pos + 2] == Residue::P {
            let motif_start_1b = if has_sumo_c_term_tail(residues, pos) {
                (pos - 2 + 1) as u16
            } else {
                (pos + 1) as u16
            };
            let motif_span = ConstructSpan1::from_raw_1based(motif_start_1b, gg_end as u16)?;
            return Some(Ulp1SumoSite::BlockedProP1Prime {
                cut: gg_end,
                motif_span,
            });
        }
        return Some(Ulp1SumoSite::Cleavable { cut: gg_end });
    }
    None
}

fn find_downstream_protease_cut(
    residues: &[Residue],
    scan_start: usize,
    scan_end: usize,
    min_scissile_cut: usize,
) -> Option<pvault_core::biophysics::ProteaseCutHit> {
    let limit = scan_end.min(residues.len());
    for pos in scan_start..limit {
        if let Some(hit) = pvault_core::biophysics::match_site_specific_protease_at(residues, pos)
            && hit.scissile_cut > min_scissile_cut
            && hit.motif_recognition_end <= limit
        {
            return Some(hit);
        }
    }
    None
}

fn has_non_tag_downstream_cargo(
    seq_len: usize,
    scissile_cut: usize,
    tag_dom_end: usize,
    tag_cover_end: Option<usize>,
    pdom_spans: &[LabeledDomainSpan],
    domain_cover: &[&TransitiveClusterHit],
) -> bool {
    const MIN_CARGO_AA: usize = 30;
    if seq_len.saturating_sub(scissile_cut) < MIN_CARGO_AA {
        return false;
    }
    let cover_has_downstream_domain = domain_cover.len() >= 2
        && domain_cover
            .iter()
            .any(|h| usize::from(h.query_span.end_1based()) >= scissile_cut + MIN_CARGO_AA);
    let pdom_has_downstream_domain = pdom_spans.iter().any(|d| {
        usize::from(d.span.start_1based()) > tag_dom_end
            && usize::from(d.span.end_1based()) >= scissile_cut + 25
            && !d.family_name.as_deref().is_some_and(is_gst_c_pfam)
    });
    let extends_past_tag_cluster =
        tag_cover_end.is_some_and(|ce| seq_len.saturating_sub(ce) >= MIN_CARGO_AA);
    cover_has_downstream_domain || pdom_has_downstream_domain || extends_past_tag_cluster
}

fn resolve_large_fusion_cut_for_kind(
    kind: LargeFusionTagKind,
    residues: &[Residue],
    tag_dom_end: usize,
    tag_cover_end: Option<usize>,
) -> Option<(
    &'static str,
    usize,
    usize,
    pvault_core::biophysics::LargeFusionCleavageStatus,
)> {
    use pvault_core::biophysics::LargeFusionCleavageStatus;
    match kind {
        LargeFusionTagKind::SumoRad60 | LargeFusionTagKind::SumoUbiquitinFold => {
            let require_tail = kind == LargeFusionTagKind::SumoUbiquitinFold;
            let sumo_site = find_ulp1_sumo_site(residues, tag_dom_end, require_tail);
            if let Some(Ulp1SumoSite::Cleavable { cut }) = sumo_site {
                return Some((
                    "Ulp1 (SUMO GG↓X)",
                    cut,
                    cut,
                    LargeFusionCleavageStatus::Cleavable,
                ));
            }
            // Check downstream cleavable proteases across +32 aa BEFORE falling back to
            // blocked SUMO GG|P so `His6-SUMO-P-TEV-KRAS` resolves cleanly.
            let scan_end = tag_dom_end
                .saturating_add(32)
                .max(tag_cover_end.unwrap_or(0).saturating_add(32));
            if let Some(h) =
                find_downstream_protease_cut(residues, tag_dom_end, scan_end, tag_dom_end)
            {
                return Some((
                    h.label,
                    h.scissile_cut,
                    h.motif_recognition_end,
                    LargeFusionCleavageStatus::Cleavable,
                ));
            }
            match sumo_site {
                Some(Ulp1SumoSite::BlockedProP1Prime { cut, motif_span }) => Some((
                    "Ulp1 (SUMO GG↓X)",
                    cut,
                    cut.saturating_add(1).min(residues.len()),
                    LargeFusionCleavageStatus::BlockedProtease {
                        motif_span,
                        p1_prime: Residue::P,
                    },
                )),
                _ => None,
            }
        }
        LargeFusionTagKind::Mbp | LargeFusionTagKind::Gst => {
            let max_after_dom = if kind == LargeFusionTagKind::Mbp {
                115
            } else {
                85
            };
            let scan_end = tag_dom_end
                .saturating_add(max_after_dom)
                .max(tag_cover_end.unwrap_or(0).saturating_add(32));
            find_downstream_protease_cut(residues, tag_dom_end, scan_end, tag_dom_end).map(|h| {
                (
                    h.label,
                    h.scissile_cut,
                    h.motif_recognition_end,
                    LargeFusionCleavageStatus::Cleavable,
                )
            })
        }
    }
}

/// Deterministic `.pdom`-backed N-terminal large solubility fusion tag detector (`SUMO`, `MBP`,
/// compound `GST_N`+`GST_C`) gated strictly on N-terminal placement + canonical downstream
/// protease cleavage + `>= 30 aa` non-tag downstream cargo (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`).
pub(crate) fn detect_deterministic_large_n_fusion_tag(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    sp_override: pvault_core::biophysics::SignalPeptideOverride,
    pdom_spans: &[LabeledDomainSpan],
    domain_cover: &[&TransitiveClusterHit],
) -> Option<pvault_core::biophysics::LargeFusionTagHit> {
    let residues = construct_slice.residues();
    if residues.len() < 80 || pdom_spans.is_empty() {
        return None;
    }
    let outer_sp =
        pvault_core::biophysics::resolve_construct_sp_cleavage_end(construct_slice, sp_override);
    let cassette = pvault_core::biophysics::scan_terminal_engineering_cassettes(residues, outer_sp);
    let n_cassette_end = cassette
        .n_synthetic_end
        .max(usize::from(outer_sp.unwrap_or(0)));

    let mut ordered: Vec<&LabeledDomainSpan> = pdom_spans.iter().collect();
    ordered.sort_unstable_by_key(|d| d.span);

    for dom in &ordered {
        let Some(fname) = dom.family_name.as_deref() else {
            continue;
        };
        let dom_start = usize::from(dom.span.start_1based());
        let mut tag_dom_end = usize::from(dom.span.end_1based());
        let kind = if is_sumo_rad60_pfam(fname) && dom_start <= n_cassette_end + 30 {
            LargeFusionTagKind::SumoRad60
        } else if is_ubiquitin_fold_pfam(fname) && dom_start <= n_cassette_end + 30 {
            LargeFusionTagKind::SumoUbiquitinFold
        } else if is_mbp_pfam(fname) && dom_start <= n_cassette_end + 45 {
            LargeFusionTagKind::Mbp
        } else if is_gst_n_pfam(fname) && dom_start <= n_cassette_end + 25 {
            if let Some(gst_c) = ordered.iter().find(|other| {
                other.family_name.as_deref().is_some_and(is_gst_c_pfam)
                    && usize::from(other.span.start_1based()) >= tag_dom_end
                    && usize::from(other.span.start_1based()) <= tag_dom_end + 60
            }) {
                tag_dom_end = usize::from(gst_c.span.end_1based());
            }
            LargeFusionTagKind::Gst
        } else {
            continue;
        };

        let tag_cover_end = domain_cover
            .iter()
            .find(|h| {
                usize::from(h.query_span.start_1based()) <= tag_dom_end
                    && usize::from(h.query_span.end_1based()) >= dom_start
            })
            .map(|h| usize::from(h.query_span.end_1based()));

        let cut_opt = resolve_large_fusion_cut_for_kind(kind, residues, tag_dom_end, tag_cover_end);

        if let Some((protease_label, scissile_cut, motif_recognition_end, cleavage_status)) =
            cut_opt
            && has_non_tag_downstream_cargo(
                residues.len(),
                scissile_cut,
                tag_dom_end,
                tag_cover_end,
                pdom_spans,
                domain_cover,
            )
            && let Some(tag_span) = ConstructSpan1::from_raw_1based(
                dom.span.start_1based(),
                u16::try_from(tag_dom_end).unwrap_or(u16::MAX),
            )
        {
            return Some(pvault_core::biophysics::LargeFusionTagHit {
                kind: kind.to_terminal_tag_kind(),
                tag_span,
                protease_label,
                scissile_cut,
                motif_recognition_end,
                cleavage_status,
            });
        }
    }
    None
}

/// Resolves an N-terminal large solubility/purification fusion tag, preferring Wave 1A's
/// vault-independent [`pvault_core::biophysics::BuiltInFusionTagHit`] and falling back to
/// `.pdom`-backed [`detect_deterministic_large_n_fusion_tag`] **strictly** when
/// `builtin_fusion.is_none()` (`INV-W2A-PRESEARCH-FUSION-1`).
pub(crate) fn resolve_large_n_fusion_tag(
    builtin_fusion: Option<pvault_core::biophysics::BuiltInFusionTagHit>,
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    sp_override: pvault_core::biophysics::SignalPeptideOverride,
    pdom_spans: &[LabeledDomainSpan],
    domain_cover: &[&TransitiveClusterHit],
) -> Option<pvault_core::biophysics::LargeFusionTagHit> {
    if let Some(hit) = builtin_fusion {
        return hit.to_large_fusion_tag_hit();
    }
    detect_deterministic_large_n_fusion_tag(construct_slice, sp_override, pdom_spans, domain_cover)
}

#[inline]
fn is_pdom_sea_family_name(name: &str) -> bool {
    matches_pfam_family_token(name, &["PF01390"], &["SEA"])
}

/// Returns `true` iff `name` matches Pfam `PF07686` (`V-set`) across single- or multi-delimiter
/// Pfam domain labels (`INV-1B-2`, `RW-3`).
#[inline]
pub(crate) fn is_ig_v_set_pfam_family_name(name: &str) -> bool {
    matches_pfam_family_in_delimited_label(name, &["PF07686"], &["V-set"])
}

/// Returns `true` iff `name` matches Pfam `PF07654` (`C1-set`) across single- or multi-delimiter
/// Pfam domain labels (`INV-1B-2`, `RW-1`, `coherence.rs` Rule 32).
#[inline]
pub(crate) fn is_ig_c1_set_pfam_family_name(name: &str) -> bool {
    matches_pfam_family_in_delimited_label(name, &["PF07654"], &["C1-set"])
}

/// Returns `true` iff `name` matches an authoritative canonical Ig-fold V-set (`PF07686`) or
/// C1-set (`PF07654`) Pfam family accession or short ID (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
#[inline]
pub(crate) fn is_ig_v_or_c1_pfam_family_name(name: &str) -> bool {
    matches_pfam_family_in_delimited_label(name, &["PF07686", "PF07654"], &["V-set", "C1-set"])
}

/// Returns `true` iff `name` matches an authoritative Pfam immunoglobulin family accession
/// (`PF07686` V-set, `PF07654` C1-set, `PF00047` ig) or canonical Pfam short ID (`INV-1B-2`).
#[inline]
pub(crate) fn is_ig_pfam_family_name(name: &str) -> bool {
    matches_pfam_family_in_delimited_label(
        name,
        &["PF07686", "PF07654", "PF00047"],
        &["V-set", "C1-set", "ig"],
    )
}

/// 0-based residue indices `(c1, w, y)` of one Lefranc et al. (2003) IMGT
/// V-domain invariant framework triad (`Cys23 .. Trp41 .. Y[YF]C104`, `INV-1B-2`, `RW-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImgtVTriadCoord {
    pub(crate) c1: usize,
    pub(crate) w: usize,
    pub(crate) y: usize,
}

impl ImgtVTriadCoord {
    /// Returns the inclusive 1-based construct span `[c1 + 1 ..= y + 3]` (`Cys23..=Cys104`).
    #[inline]
    #[must_use]
    pub(crate) fn construct_span(self) -> Option<ConstructSpan1> {
        let s1 = u16::try_from(self.c1.checked_add(1)?).ok()?;
        let e1 = u16::try_from(self.y.checked_add(3)?).ok()?;
        ConstructSpan1::from_raw_1based(s1, e1)
    }
}

/// Compact 2-byte summary of strictly non-overlapping Lefranc et al. (2003) IMGT V-domain
/// framework triads (`[c1..=y+2]`) detected across a polypeptide chain (`INV-1B-2`, `RW-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct ImgtVTriadSummary {
    count: u8,
    flags: u8,
}

impl ImgtVTriadSummary {
    const FLAG_HEAVY_FR2: u8 = 1 << 0;
    const FLAG_LIGHT_FR2: u8 = 1 << 1;
    const FLAG_VHH_FR2: u8 = 1 << 2;
    const FLAG_NON_VHH_TRIAD: u8 = 1 << 3;

    #[inline]
    const fn has_heavy_fr2(self) -> bool {
        (self.flags & Self::FLAG_HEAVY_FR2) != 0
    }

    #[inline]
    const fn has_light_fr2(self) -> bool {
        (self.flags & Self::FLAG_LIGHT_FR2) != 0
    }

    #[inline]
    const fn has_vhh_fr2_hallmark(self) -> bool {
        (self.flags & Self::FLAG_VHH_FR2) != 0
    }

    #[inline]
    const fn all_triads_are_vhh(self) -> bool {
        self.count > 0 && (self.flags & Self::FLAG_NON_VHH_TRIAD) == 0
    }
}

/// Returns `true` iff `residues` at IMGT `Trp41` (`w`) carries the camelid VHH hydrophilic FR2
/// hallmark tetrad (Vu et al. 1997; Muyldermans 2013, *Annu. Rev. Biochem.* 82:775–797):
/// `IMGT42 (w+1) in {F, Y}`, `IMGT49 (w+8) in {E, Q}`, `IMGT50 (w+9) in {R, C}`, and
/// `IMGT52 (w+11) != W` (`>= 3/4` matches including `IMGT50 in {R, C}`).
#[inline]
fn matches_vhh_fr2_hallmark_tetrad(residues: &[Residue], w: usize) -> bool {
    if w + 11 >= residues.len() || !matches_imgt_heavy_fr2_trp41(residues, w) {
        return false;
    }
    let pos42 = matches!(residues[w + 1], Residue::F | Residue::Y);
    let pos49 = matches!(residues[w + 8], Residue::E | Residue::Q);
    let pos50 = matches!(residues[w + 9], Residue::R | Residue::C);
    let pos52 = residues[w + 11] != Residue::W;
    let score = u8::from(pos42) + u8::from(pos49) + u8::from(pos50) + u8::from(pos52);
    pos50 && score >= 3
}

#[inline]
fn matches_imgt_light_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    w + 2 < residues.len()
        && residues[w] == Residue::W
        && matches!(residues[w + 1], Residue::Y | Residue::F)
        && residues[w + 2] == Residue::Q
}

#[inline]
fn matches_imgt_heavy_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    w + 3 < residues.len()
        && residues[w] == Residue::W
        && matches!(
            residues[w + 1],
            Residue::V | Residue::F | Residue::I | Residue::L | Residue::M | Residue::Y
        )
        && matches!(
            residues[w + 2],
            Residue::R | Residue::K | Residue::Q | Residue::L
        )
        && residues[w + 3] == Residue::Q
}

#[inline]
fn matches_imgt_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    matches_imgt_light_fr2_trp41(residues, w) || matches_imgt_heavy_fr2_trp41(residues, w)
}

#[inline]
fn find_first_imgt_triad_from_c1(residues: &[Residue], c1: usize) -> Option<(usize, usize)> {
    const IMGT_CDR1_MIN_SEP: usize = 11;
    const IMGT_CDR1_MAX_SEP: usize = 18;
    const IMGT_FR2_TO_FR3_MIN_SEP: usize = 45;
    const IMGT_FR2_TO_FR3_MAX_SEP: usize = 70;

    let n = residues.len();
    let w_lo = c1.saturating_add(IMGT_CDR1_MIN_SEP);
    let w_hi = c1
        .saturating_add(IMGT_CDR1_MAX_SEP)
        .min(n.saturating_sub(3));
    if w_lo > w_hi {
        return None;
    }
    for w in w_lo..=w_hi {
        if !matches_imgt_fr2_trp41(residues, w) {
            continue;
        }
        let y_lo = w.saturating_add(IMGT_FR2_TO_FR3_MIN_SEP);
        let y_hi = w
            .saturating_add(IMGT_FR2_TO_FR3_MAX_SEP)
            .min(n.saturating_sub(3));
        if y_lo > y_hi {
            continue;
        }
        for y in y_lo..=y_hi {
            if residues[y] == Residue::Y
                && matches!(residues[y + 1], Residue::Y | Residue::F)
                && residues[y + 2] == Residue::C
            {
                return Some((w, y));
            }
        }
    }
    None
}

/// Scans strictly non-overlapping Lefranc et al. (2003, *Dev. Comp. Immunol.* 27:55-77) IMGT
/// V-domain framework triads `[c1..=y+2]` across `residues`, advancing past `y + 2` on each match
/// so single-domain dromedary VHHs carrying extra CDR1–CDR3 cysteines (e.g. `1MEL`, Muyldermans
/// 2013) contribute at most one triad. Single source of truth shared with `chain_eval/motifs.rs`.
#[must_use]
pub(crate) fn scan_imgt_v_domain_triad_coords(residues: &[Residue]) -> Vec<ImgtVTriadCoord> {
    const MIN_TRIAD_SPAN: usize = 11 + 45 + 3;
    let n = residues.len();
    if n < MIN_TRIAD_SPAN {
        return Vec::new();
    }
    let mut coords = Vec::new();
    let mut c1 = 0usize;
    while c1 + MIN_TRIAD_SPAN <= n {
        if residues[c1] != Residue::C {
            c1 += 1;
            continue;
        }
        if let Some((w, y)) = find_first_imgt_triad_from_c1(residues, c1) {
            coords.push(ImgtVTriadCoord { c1, w, y });
            c1 = y + 3;
        } else {
            c1 += 1;
        }
    }
    coords
}

#[must_use]
fn scan_imgt_v_domain_triads(residues: &[Residue]) -> ImgtVTriadSummary {
    let mut summary = ImgtVTriadSummary::default();
    for coord in scan_imgt_v_domain_triad_coords(residues) {
        let w = coord.w;
        summary.count = summary.count.saturating_add(1);
        if matches_imgt_light_fr2_trp41(residues, w) {
            summary.flags |= ImgtVTriadSummary::FLAG_LIGHT_FR2;
        }
        if matches_imgt_heavy_fr2_trp41(residues, w) {
            summary.flags |= ImgtVTriadSummary::FLAG_HEAVY_FR2;
        }
        if matches_vhh_fr2_hallmark_tetrad(residues, w) {
            summary.flags |= ImgtVTriadSummary::FLAG_VHH_FR2;
        } else {
            summary.flags |= ImgtVTriadSummary::FLAG_NON_VHH_TRIAD;
        }
    }
    summary
}

/// Lefranc et al. (2003, *Dev. Comp. Immunol.* 27:55-77) IMGT V-domain invariant framework triad:
/// `1st-CYS` (`Cys23`) in FR1, `10..=17` intervening CDR1-IMGT residues (`w - c1 in 11..=18`,
/// covering full 5-12 aa CDR1-IMGT including human `IGKV4-1`), `CONSERVED-TRP` (`Trp41`) in FR2
/// (`W[YF]Q` light-chain or `W[VFILMY][RKQL]Q` heavy-chain/VHH/`IGKV2`), and `2nd-CYS` (`Cys104`)
/// `45..=70` residues downstream (`y - w in 45..=70`) in FR3 (`Y[YF]C`) (`INV-1B-2`).
#[must_use]
pub(crate) fn has_imgt_v_domain_framework_triad(residues: &[Residue]) -> bool {
    scan_imgt_v_domain_triads(residues).count > 0
}

/// Returns `true` iff 1-based position `pos_1based` in `residues` lies inside the `IgG` inter-domain
/// core-hinge window (`38%..=65%` of chain length, between CH1 and CH2/Fc) AND participates in a
/// proline-containing `C-x(2)-C` core-hinge HC–HC disulfide motif (`C-x1-x2-C` with `x1 == P || x2 == P`,
/// covering `IgG1`/`IgG2`/`IgG4`-S228P `CPPC`, wild-type `IgG4` `CPSC`, `IgG3` `CPRC`, and murine `CGPC`/`CKPC`;
/// Vidarsson et al. 2014, *Front. Immunol.* 5:520; Liu & May 2012, *mAbs* 4:17–23).
#[must_use]
pub(crate) fn is_igg_core_hinge_cys(
    residues: &[Residue],
    pos_1based: pvault_core::types::ConstructPos1,
) -> bool {
    let n = residues.len();
    if n < 350 {
        return false;
    }
    let pos1 = usize::from(pos_1based.get());
    let pos0 = pos1 - 1;
    if pos0 >= n || residues[pos0] != Residue::C {
        return false;
    }
    if pos1.saturating_mul(100) < n.saturating_mul(38)
        || pos1.saturating_mul(100) > n.saturating_mul(65)
    {
        return false;
    }
    let fwd = pos0 + 3 < n
        && residues[pos0 + 3] == Residue::C
        && (residues[pos0 + 1] == Residue::P || residues[pos0 + 2] == Residue::P);
    let bwd = pos0 >= 3
        && residues[pos0 - 3] == Residue::C
        && (residues[pos0 - 2] == Residue::P || residues[pos0 - 1] == Residue::P);
    fwd || bwd
}

/// Returns `true` iff `residues` (`>= 380 aa`) carries a canonical `IgG` proline-containing core-hinge
/// `C-x(2)-C` motif in the inter-domain CH1–CH2 hinge band (`38%..=65%` of sequence length).
#[must_use]
fn has_igg_core_hinge_motif(residues: &[Residue]) -> bool {
    let n = residues.len();
    if n < 380 {
        return false;
    }
    let lo0 = n.saturating_mul(38) / 100;
    let hi0 = (n.saturating_mul(65) / 100).min(n.saturating_sub(4));
    for i in lo0..=hi0 {
        if residues[i] == Residue::C
            && residues[i + 3] == Residue::C
            && (residues[i + 1] == Residue::P || residues[i + 2] == Residue::P)
        {
            return true;
        }
    }
    false
}

#[inline]
fn contains_ascii_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || nlen > bytes.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + nlen;
        let prev_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let next_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if prev_ok && next_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Compact bitmask of unambiguous immunoglobulin metadata cues (`INV-1B-2`, `RW-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct IgAnnotationCueFlags(u8);

impl IgAnnotationCueFlags {
    const ANY_IG_V: u8 = 1 << 0;
    const VHH: u8 = 1 << 1;
    const SCFV: u8 = 1 << 2;
    const HEAVY: u8 = 1 << 3;
    const LIGHT: u8 = 1 << 4;

    fn from_cues(annotation_cues: &[Option<&str>]) -> Self {
        let mut flags = 0u8;
        for cue in annotation_cues.iter().flatten() {
            let lower = cue.to_ascii_lowercase();
            if lower.contains("binding protein") || lower.contains("receptor") {
                continue;
            }
            if contains_ascii_token(&lower, "vhh") || lower.contains("nanobody") {
                flags |= Self::ANY_IG_V | Self::VHH;
            }
            if contains_ascii_token(&lower, "scfv") || lower.contains("single-chain fv") {
                flags |= Self::ANY_IG_V | Self::SCFV;
            }
            if lower.contains("heavy chain variable")
                || lower.contains("immunoglobulin heavy")
                || lower.contains("ig heavy chain v")
            {
                flags |= Self::ANY_IG_V | Self::HEAVY;
            }
            if lower.contains("light chain variable")
                || lower.contains("immunoglobulin light")
                || lower.contains("immunoglobulin kappa")
                || lower.contains("immunoglobulin lambda")
                || lower.contains("ig kappa chain v")
                || lower.contains("ig lambda chain v")
            {
                flags |= Self::ANY_IG_V | Self::LIGHT;
            }
        }
        Self(flags)
    }

    #[inline]
    const fn has_any_ig_v(self) -> bool {
        (self.0 & Self::ANY_IG_V) != 0
    }

    #[inline]
    const fn has_vhh(self) -> bool {
        (self.0 & Self::VHH) != 0
    }

    #[inline]
    const fn has_scfv(self) -> bool {
        (self.0 & Self::SCFV) != 0
    }

    #[inline]
    const fn has_heavy(self) -> bool {
        (self.0 & Self::HEAVY) != 0
    }

    #[inline]
    const fn has_light(self) -> bool {
        (self.0 & Self::LIGHT) != 0
    }
}

/// Cohesive input context for single-authority [`classify_ig_biology_class`] (`INV-1B-2`, `RW-3`).
pub(crate) struct IgClassifyInput<'a> {
    pub(crate) pdom_summary: PdomFamilySummary,
    pub(crate) domains: &'a [ConstructDomainSpanDto],
    pub(crate) matched_motifs: &'a [MatchedCatalogMotifDto],
    pub(crate) residues: &'a [Residue],
    pub(crate) annotation_cues: &'a [Option<&'a str>],
}

/// Single-authority closed immunoglobulin biology classifier (`INV-1B-2`, `INV-W1B-IGV-PROSS-5`,
/// `RW-3`) shared across Stage 3 (`ChainEvoCrop3dContext`) and Stage 4 (`ChainBiologyClass`).
///
/// Evaluated strictly in total precedence order:
/// `None` -> `FullIgHeavy` -> `ScFv` -> `Vhh` -> `FabLight` -> `FabHeavy` -> `OtherIgDomain`.
#[must_use]
pub(crate) fn classify_ig_biology_class(
    inp: &IgClassifyInput<'_>,
) -> crate::chain_eval::IgBiologyClass {
    use crate::chain_eval::IgBiologyClass;

    let n = inp.residues.len();
    if n < 70 {
        return IgBiologyClass::None;
    }

    let mut dom_has_ig = false;
    let mut dom_v_set = 0u8;
    let mut dom_c1_set = 0u8;
    for d in inp.domains {
        if is_ig_pfam_family_name(&d.label) {
            dom_has_ig = true;
            if is_ig_v_set_pfam_family_name(&d.label) {
                dom_v_set = dom_v_set.saturating_add(1);
            } else if is_ig_c1_set_pfam_family_name(&d.label) {
                dom_c1_set = dom_c1_set.saturating_add(1);
            }
        }
    }
    let has_ps00290 = inp.matched_motifs.iter().any(|m| {
        m.id.eq_ignore_ascii_case("PS00290")
            || m.secondary_id
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("PS00290"))
    });
    let triads = scan_imgt_v_domain_triads(inp.residues);
    let cues = IgAnnotationCueFlags::from_cues(inp.annotation_cues);
    let has_authoritative_ig = inp.pdom_summary.has_ig_domain()
        || dom_has_ig
        || has_ps00290
        || triads.count > 0
        || cues.has_any_ig_v();
    if !has_authoritative_ig {
        return IgBiologyClass::None;
    }

    let v_set_count = inp.pdom_summary.v_set_count().max(dom_v_set);
    let c1_set_count = inp.pdom_summary.c1_set_count().max(dom_c1_set);

    // 1. FullIgHeavy: strictly requires `len >= 380` and C1-set or heavy-chain antibody authority.
    let is_full_ig_heavy = n >= 380
        && (c1_set_count >= 2
            || (triads.has_heavy_fr2()
                && (c1_set_count >= 1
                    || cues.has_heavy()
                    || has_igg_core_hinge_motif(inp.residues)))
            || (n >= 400 && cues.has_heavy()));
    if is_full_ig_heavy {
        return IgBiologyClass::FullIgHeavy;
    }

    // 2. ScFv: `<= 360 aa`, zero C1-set, scFv cue or >= 2 non-VHH V-set/triad domains
    //    (guards `.pdom`-annotated tandem VHHs with `v_set_count >= 2` -> `OtherIgDomain`).
    if n <= 360
        && c1_set_count == 0
        && (cues.has_scfv()
            || (!triads.all_triads_are_vhh()
                && !cues.has_vhh()
                && (v_set_count >= 2 || triads.count >= 2)))
    {
        return IgBiologyClass::ScFv;
    }

    // 3. Vhh: `<= 180 aa`, zero C1-set, VHH/nanobody cue or single V-triad with VHH FR2 hallmark.
    if n <= 180
        && c1_set_count == 0
        && (cues.has_vhh() || (triads.count == 1 && triads.has_vhh_fr2_hallmark()))
    {
        return IgBiologyClass::Vhh;
    }

    // 4 & 5. FabLight / FabHeavy: strictly single-V, non-camelid-VHH subunits (`<= 1` C1-set).
    let single_non_vhh_v = triads.count <= 1
        && v_set_count <= 1
        && c1_set_count <= 1
        && !triads.has_vhh_fr2_hallmark()
        && !cues.has_vhh();
    if single_non_vhh_v
        && (180..=285).contains(&n)
        && (cues.has_light() || (triads.count == 1 && triads.has_light_fr2() && !cues.has_heavy()))
    {
        return IgBiologyClass::FabLight;
    }
    if single_non_vhh_v
        && (180..=300).contains(&n)
        && (cues.has_heavy() || (triads.count == 1 && triads.has_heavy_fr2() && !cues.has_light()))
    {
        return IgBiologyClass::FabHeavy;
    }

    // 6. OtherIgDomain: tandem VHH, VHH-enzyme chimeras, standalone VH/VL, Fc-only, RTKs, Ig-CAMs.
    IgBiologyClass::OtherIgDomain
}

/// Authoritative external-evidence Ig-V / Ig-C1 detector (`INV-1B-2`, `INV-W1B-IGV-PROSS-5`,
/// `INV-SCI-EXTERNAL-ORACLE-1`): returns `true` on `.pdom` (`PF07686`/`PF07654`/`PF00047`
/// preserved pre-DOMAK), PROSITE `PS00290` (`IG_MHC`), or Lefranc (2003) IMGT V-domain triad.
#[cfg(test)]
#[must_use]
pub(crate) fn is_authoritative_ig_domain_chain(
    pdom_has_ig_domain: bool,
    domains: &[ConstructDomainSpanDto],
    matched_motifs: &[MatchedCatalogMotifDto],
    residues: &[Residue],
) -> bool {
    classify_ig_biology_class(&IgClassifyInput {
        pdom_summary: PdomFamilySummary::from_ig_counts(pdom_has_ig_domain, false, 0, 0),
        domains,
        matched_motifs,
        residues,
        annotation_cues: &[],
    })
    .is_antibody_ig_v()
}

/// Multi-signal Ig-V / scFv / VHH detector combining [`is_authoritative_ig_domain_chain`] with
/// unambiguous variable-domain/engineered-antibody metadata cues (`INV-W1B-IGV-PROSS-5`).
#[cfg(test)]
#[must_use]
pub(crate) fn is_authoritative_ig_domain_chain_with_cues(
    pdom_has_ig_domain: bool,
    domains: &[ConstructDomainSpanDto],
    matched_motifs: &[MatchedCatalogMotifDto],
    residues: &[Residue],
    annotation_cues: &[Option<&str>],
) -> bool {
    classify_ig_biology_class(&IgClassifyInput {
        pdom_summary: PdomFamilySummary::from_ig_counts(pdom_has_ig_domain, false, 0, 0),
        domains,
        matched_motifs,
        residues,
        annotation_cues,
    })
    .is_antibody_ig_v()
}

/// Closed 1-byte compartment-hint classification shared by cytosolic SP gating (`INV-1B-5`,
/// `INV-S3B-COMPARTMENT-TOPOLOGY-3`) and multimer compartment-conflict detection
/// (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CompartmentHintClass {
    Empty = 1,
    PureCytoplasmic = 2,
    PureIntracellularOrganelle = 3,
    PureExtracellular = 4,
    MembraneOrSecretoryOrganelle = 5,
    MixedOrUnknown = 6,
}

const _: () = assert!(core::mem::size_of::<CompartmentHintClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CompartmentHintClass>>() == 1);

impl CompartmentHintClass {
    /// Classifies pre-parsed [`crate::chain_eval::biology::CompartmentHintFlags`] in $O(1)$
    /// bitwise operations with exact precedence:
    /// 1. `Empty` if `!flags.is_non_empty()`
    /// 2. `MembraneOrSecretoryOrganelle` if only membrane/ER/Golgi/lysosome/vacuole/endosome/exosome hints exist
    /// 3. `PureExtracellular` if only secreted/extracellular/periplasm hints exist
    /// 4. `PureCytoplasmic` if cytoplasmic/cytosolic/intracellular hints exist with zero extracellular/membrane/secretory-organelle hints (preserving nucleocytoplasmic `["Cytoplasm", "Nucleus"]` and `["intracellular"]`)
    /// 5. `PureIntracellularOrganelle` if only nucleus/mitochondrion/chloroplast/peroxisome hints exist
    /// 6. `MixedOrUnknown` otherwise.
    #[inline]
    #[must_use]
    pub(crate) const fn from_flags(
        flags: crate::chain_eval::biology::CompartmentHintFlags,
    ) -> Self {
        use crate::chain_eval::biology::CompartmentHintFlags as F;
        if !flags.is_non_empty() {
            return Self::Empty;
        }
        let has_extra = flags.contains(F::SECRETED | F::PERIPLASM);
        let has_mem = flags.contains(
            F::PLASMA_MEMBRANE
                | F::OTHER_MEMBRANE
                | F::OUTER_MEMBRANE
                | F::ER_GOLGI
                | F::LYSOSOME
                | F::SECRETORY_VESICLE_LUMEN,
        );
        let has_cyto = flags.contains(F::CYTOPLASM | F::INTRACELLULAR_EXPLICIT);
        let has_organelle =
            flags.contains(F::NUCLEUS | F::MITOCHONDRIA | F::CHLOROPLAST | F::PEROXISOME);
        if has_mem && !has_extra && !has_cyto && !has_organelle {
            Self::MembraneOrSecretoryOrganelle
        } else if has_extra && !has_mem && !has_cyto && !has_organelle {
            Self::PureExtracellular
        } else if has_cyto && !has_extra && !has_mem {
            Self::PureCytoplasmic
        } else if has_organelle && !has_extra && !has_mem {
            Self::PureIntracellularOrganelle
        } else {
            Self::MixedOrUnknown
        }
    }

    /// Classifies `hints` deterministically by delegating through [`CompartmentHintFlags`].
    #[must_use]
    pub(crate) fn classify(hints: &[String]) -> Self {
        Self::from_flags(crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(hints))
    }
}

/// Returns `true` iff `hints` confirms a cytosolic/cytoplasmic/intracellular compartment with zero
/// secretory, extracellular, membrane, or secretory-organelle-lumen hints (`INV-1B-5`,
/// `INV-S3B-COMPARTMENT-TOPOLOGY-3`).
#[inline]
#[must_use]
pub(crate) fn is_pure_cytoplasm_compartment_hint(hints: &[String]) -> bool {
    CompartmentHintClass::classify(hints) == CompartmentHintClass::PureCytoplasmic
}

pub(crate) struct PreDomakPdomAnnotations {
    pub(crate) sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(crate) cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    pub(crate) family_summary: PdomFamilySummary,
}

/// Preserves pre-DOMAK `.pdom` Pfam annotations (`PF01390` SEA spans, obligate prosthetic
/// cofactor families, outer-membrane β-barrel families, Ig-V/C1 + non-Ig family counts, and
/// c-type cytochrome families) before DOMAK 3D segmentation (`INV-D1-COFACTOR-SEA-5`,
/// `INV-D2-PFAM-PDOM-COFACTOR-2`, `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`, `INV-1B-2`,
/// `INV-W1B-COFACTOR-MOTIF-7`).
pub(crate) fn extract_pre_domak_pdom_annotations(
    pdom_spans: &[LabeledDomainSpan],
) -> PreDomakPdomAnnotations {
    let mut sea_spans = Vec::new();
    let mut cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor> = Vec::new();
    let mut family_summary = PdomFamilySummary::default();
    for item in pdom_spans {
        let Some(fname) = item.family_name.as_deref() else {
            continue;
        };
        if is_pdom_sea_family_name(fname) {
            sea_spans.push(item.span);
        }
        if let Some(cf) = pvault_core::types::lookup_pfam_obligate_cofactor(fname)
            && !cofactors.iter().any(|ex| ex.accession == cf.accession)
        {
            cofactors.push(cf);
        }
        family_summary.record_family_name(fname);
    }
    PreDomakPdomAnnotations {
        sea_spans,
        cofactors,
        family_summary,
    }
}

pub(crate) fn normalize_non_overlapping_labeled_domains(
    raw_spans: Vec<LabeledDomainSpan>,
    seq_len: usize,
) -> Vec<LabeledDomainSpan> {
    let max_pos = u16::try_from(seq_len).unwrap_or(u16::MAX);
    if max_pos == 0 {
        return Vec::new();
    }
    let mut clamped: Vec<LabeledDomainSpan> = raw_spans
        .into_iter()
        .filter_map(|item| {
            let cs = item.span.start_1based().min(max_pos);
            let ce = item.span.end_1based().min(max_pos);
            let span = ConstructSpan1::from_raw_1based(cs, ce)?;
            Some(LabeledDomainSpan {
                span,
                family_name: item.family_name,
                canonical_len_bounds: item.canonical_len_bounds,
            })
        })
        .collect();
    clamped.sort_unstable_by_key(|d| d.span);
    let mut out: Vec<LabeledDomainSpan> = Vec::with_capacity(clamped.len());
    for mut item in clamped {
        if let Some(prev) = out.last_mut()
            && item.span.start_1based() <= prev.span.end_1based()
        {
            let overlap = prev
                .span
                .end_1based()
                .saturating_sub(item.span.start_1based())
                .saturating_add(1);
            if overlap <= PDOM_BOUNDARY_TOUCH_MAX_OVERLAP_AA {
                let prev_new_e = item
                    .span
                    .start_1based()
                    .saturating_add(overlap / 2)
                    .saturating_sub(1);
                let item_new_s = prev_new_e.saturating_add(1);
                let prev_rem = prev_new_e
                    .saturating_sub(prev.span.start_1based())
                    .saturating_add(1);
                let item_rem = item
                    .span
                    .end_1based()
                    .saturating_sub(item_new_s)
                    .saturating_add(1);
                if prev_rem >= PDOM_BOUNDARY_TOUCH_MIN_REMAINING_AA
                    && item_rem >= PDOM_BOUNDARY_TOUCH_MIN_REMAINING_AA
                    && let Some(prev_span) =
                        ConstructSpan1::from_raw_1based(prev.span.start_1based(), prev_new_e)
                    && let Some(item_span) =
                        ConstructSpan1::from_raw_1based(item_new_s, item.span.end_1based())
                {
                    prev.span = prev_span;
                    item.span = item_span;
                    out.push(item);
                    continue;
                }
            }
            continue;
        }
        out.push(item);
    }
    out
}

fn build_domain_span_dtos(
    spans: &[LabeledDomainSpan],
    source: Option<ConstructDomainSource>,
) -> Vec<ConstructDomainSpanDto> {
    let Some(src) = source else {
        return Vec::new();
    };
    spans
        .iter()
        .enumerate()
        .map(|(idx, item)| {
            let label = match src {
                ConstructDomainSource::PfamPdom => item
                    .family_name
                    .as_deref()
                    .filter(|n| !n.is_empty())
                    .map_or_else(|| format!("Domain {}", idx + 1), str::to_owned),
                ConstructDomainSource::Domak3d => format!("Domain {}", idx + 1),
            };
            ConstructDomainSpanDto {
                span: item.span,
                source: src,
                label,
            }
        })
        .collect()
}

const MIN_TEMPLATE_IDENTITY_PCT: usize = 85;
const MAX_TEMPLATE_SUBSTITUTIONS: usize = 8;

/// Computes exact point substitutions relative to an authoritative experimental PDB template
/// reference sequence (`INV-PR3-RW11-TEMPLATE-MUTATIONS-9`: arbitrary sequence-cluster centroid
/// diffing is retired; production callers must pass experimental PDB template residues):
/// identity `>= 85%` over aligned core, `<= 8` substitutions, and zero internal indels in the
/// aligned core.
#[must_use]
pub(crate) fn evaluate_template_mutations_against_reference(
    construct_residues: &[Residue],
    ref_seq: &[Residue],
) -> Vec<ConstructTemplateMutationDto> {
    if construct_residues.is_empty()
        || ref_seq.is_empty()
        || construct_residues.len() > usize::from(u16::MAX)
    {
        return Vec::new();
    }
    let proj = FrameProjection::<Member, Construct>::build(ref_seq, construct_residues);
    let Some((first_q, first_r)) = (0..construct_residues.len()).find_map(|q| {
        proj.project_back_raw_0based(q)
            .map(|r| (q, usize::from(r.get())))
    }) else {
        return Vec::new();
    };
    let Some((last_q, last_r)) = (0..construct_residues.len()).rev().find_map(|q| {
        proj.project_back_raw_0based(q)
            .map(|r| (q, usize::from(r.get())))
    }) else {
        return Vec::new();
    };
    let aligned_len = last_q.saturating_sub(first_q).saturating_add(1);
    if aligned_len == 0 || last_r.saturating_sub(first_r).saturating_add(1) != aligned_len {
        return Vec::new();
    }

    let mut matches = 0usize;
    let mut mutations = Vec::new();
    for (offset, q_idx) in (first_q..=last_q).enumerate() {
        let expected_r = first_r + offset;
        let Some(mapped_r) = proj.project_back_raw_0based(q_idx) else {
            return Vec::new();
        };
        if usize::from(mapped_r.get()) != expected_r {
            return Vec::new();
        }
        let r_res = ref_seq[expected_r];
        let q_res = construct_residues[q_idx];
        if r_res == q_res {
            matches += 1;
        } else {
            let ref_ch = char::from(r_res.to_ascii_upper());
            let alt_ch = char::from(q_res.to_ascii_upper());
            let Some(pos_1based) = pvault_core::types::ConstructPos1::try_from_usize(q_idx + 1)
            else {
                return Vec::new();
            };
            mutations.push(ConstructTemplateMutationDto {
                pos_1based,
                ref_residue: ref_ch,
                alt_residue: alt_ch,
                hgvs_short: format!("{ref_ch}{pos_1based}{alt_ch}"),
            });
            if mutations.len() > MAX_TEMPLATE_SUBSTITUTIONS {
                return Vec::new();
            }
        }
    }
    if matches.saturating_mul(100) < aligned_len.saturating_mul(MIN_TEMPLATE_IDENTITY_PCT) {
        return Vec::new();
    }
    mutations
}

#[derive(Copy, Clone)]
pub(crate) struct DomainEvalChainContext<'a> {
    pub(crate) matched_seq_id: Option<u32>,
    pub(crate) matched_accession: Option<&'a str>,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) exact_member_sid: Option<SeqId>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) cluster_hits: &'a [TransitiveClusterHit],
    pub(crate) header_agnostic: bool,
}

impl<'a> DomainEvalChainContext<'a> {
    pub(crate) fn from_audit(
        input: &crate::chain_eval::SingleChainAuditInput<'a>,
        annotations: &'a ChainVaultAnnotations,
    ) -> Self {
        Self {
            matched_seq_id: annotations.matched_seq_id,
            matched_accession: annotations.matched_accession.as_deref(),
            seeded_unique_member_sid: (input.idx == 0)
                .then_some(input.seeded_unique_member_sid)
                .flatten(),
            exact_member_sid: input.exact_member_anchor.map(|a| a.seq_id),
            intent: input.query.intent,
            cluster_hits: input.cluster_hits,
            header_agnostic: input.is_multi_copy_expressed_class,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GapRunDomainOwner {
    Unassigned = 0,
    DomainA = 1,
    DomainB = 2,
}

const _: () = assert!(core::mem::size_of::<Option<GapRunDomainOwner>>() == 1);

const MAX_3D_GAP_TIGHTEN_AA: usize = 120;
const TERTIARY_CONTACT_CUTOFF_SQ_A2: f32 = 64.0;
/// Non-local tertiary sequence-separation floor (`|i - j| >= 8` in both construct and polymer
/// coordinates) excluding intra-helix/curved-helix local neighbors (`i +- 1..7`) so un-packed
/// helical rods and solvent-exposed `(EAAAK)_n` linkers register zero tertiary contacts.
const TERTIARY_MIN_SEQ_SEP: usize = 8;

#[inline]
fn is_short_synthetic_gs_linker(slice: &[Residue]) -> bool {
    (2..=12).contains(&slice.len())
        && slice.iter().all(|&r| matches!(r, Residue::G | Residue::S))
        && slice.contains(&Residue::G)
        && (slice.contains(&Residue::S) || slice.len() >= 3)
}

#[inline]
fn contains_gs_digram(slice: &[Residue]) -> bool {
    slice.windows(2).any(|w| {
        matches!(
            (w[0], w[1]),
            (Residue::G, Residue::S | Residue::G) | (Residue::S, Residue::G)
        )
    })
}

#[inline]
const fn is_dssp_structured(ss: SecondaryStructure) -> bool {
    matches!(ss, SecondaryStructure::Helix | SecondaryStructure::Sheet)
}

struct ProjectedDsspBackbone<'a> {
    residues: &'a [Residue],
    canon_gaps: Vec<PolymerGapRun>,
    ss: Vec<SecondaryStructure>,
    ca: Vec<Option<[f32; 3]>>,
    atom_idx: Vec<Option<usize>>,
}

impl<'a> ProjectedDsspBackbone<'a> {
    fn build(
        p3d: &PrecomputedCluster3d,
        proj: &AtomConstructProjection,
        residues: &'a [Residue],
    ) -> Self {
        let n_atoms = p3d.atoms0.len();
        let canon_gaps =
            canonicalize_polymer_gap_runs(&p3d.resolved_3d.ensemble.state0.gap_runs, n_atoms)
                .into_owned();
        let dssp = p3d.dssp();

        let n = residues.len();
        let mut ss = vec![SecondaryStructure::Loop; n];
        let mut ca = vec![None; n];
        let mut atom_idx = vec![None; n];
        for q0 in 0..n {
            if let Some(a_idx) = proj.construct_to_atom_usize(q0)
                && let Some(atom) = p3d.atoms0.get(a_idx)
                && atom.ca.iter().all(|v| v.is_finite())
            {
                ca[q0] = Some(atom.ca);
                atom_idx[q0] = Some(a_idx);
                ss[q0] = dssp
                    .states
                    .get(a_idx)
                    .copied()
                    .unwrap_or(SecondaryStructure::Loop);
            }
        }
        Self {
            residues,
            canon_gaps,
            ss,
            ca,
            atom_idx,
        }
    }

    fn count_non_local_tertiary_contacts(
        &self,
        run_range_0b: std::ops::RangeInclusive<usize>,
        dom_range_0b: std::ops::RangeInclusive<usize>,
    ) -> usize {
        let mut contacts = 0usize;
        for q_run in run_range_0b {
            let (Some(ca_run), Some(a_run)) = (self.ca[q_run], self.atom_idx[q_run]) else {
                continue;
            };
            for q_dom in dom_range_0b.clone() {
                if q_run.abs_diff(q_dom) < TERTIARY_MIN_SEQ_SEP {
                    continue;
                }
                let (Some(ca_dom), Some(a_dom)) = (self.ca[q_dom], self.atom_idx[q_dom]) else {
                    continue;
                };
                if polymer_sep_slice(&self.canon_gaps, a_run, a_dom) < TERTIARY_MIN_SEQ_SEP {
                    continue;
                }
                if dist_sq(ca_run, ca_dom) <= TERTIARY_CONTACT_CUTOFF_SQ_A2 {
                    contacts += 1;
                }
            }
        }
        contacts
    }

    fn classify_gap_run(
        &self,
        run_0b: (usize, usize),
        dom_a_0b: (usize, usize),
        dom_b_0b: (usize, usize),
    ) -> GapRunDomainOwner {
        let (r_s, r_e) = run_0b;
        let (a_s, a_e) = dom_a_0b;
        let (b_s, b_e) = dom_b_0b;
        // INV-1B-3: explicit full-gap bridging exclusion preserves N<->C symmetry.
        if r_s == a_e + 1 && r_e + 1 == b_s {
            return GapRunDomainOwner::Unassigned;
        }
        // Strictly require non-local tertiary 3D packing (`|i - j| >= 8`, `d <= 8.0 Å`) against
        // Domain A vs. Domain B so un-packed synthetic rods and solvent-exposed rigid helical
        // linkers (`EAAAK`) remain `Unassigned` with exact N<->C symmetry.
        let contacts_a = self.count_non_local_tertiary_contacts(r_s..=r_e, a_s..=a_e);
        let contacts_b = self.count_non_local_tertiary_contacts(r_s..=r_e, b_s..=b_e);
        if contacts_a >= 2 && contacts_a > contacts_b {
            GapRunDomainOwner::DomainA
        } else if contacts_b >= 2 && contacts_b > contacts_a {
            GapRunDomainOwner::DomainB
        } else {
            GapRunDomainOwner::Unassigned
        }
    }

    fn tighten_domain_pair_bounds(
        &self,
        dom_a: ConstructSpan1,
        dom_b: ConstructSpan1,
    ) -> (u16, u16) {
        let a_s1 = dom_a.start_1based();
        let a_e1 = dom_a.end_1based();
        let b_s1 = dom_b.start_1based();
        let b_e1 = dom_b.end_1based();
        let n = self.residues.len();
        if a_e1 >= b_s1 || usize::from(b_e1) > n {
            return (a_e1, b_s1);
        }
        let raw_gap = usize::from(b_s1 - a_e1).saturating_sub(1);
        if raw_gap == 0 || raw_gap > MAX_3D_GAP_TIGHTEN_AA {
            return (a_e1, b_s1);
        }

        let dom_a_0b = (usize::from(a_s1 - 1), usize::from(a_e1 - 1));
        let dom_b_0b = (usize::from(b_s1 - 1), usize::from(b_e1 - 1));
        let gap_s0 = usize::from(a_e1);
        let gap_e0_excl = usize::from(b_s1 - 1);

        let mut runs: Vec<(usize, usize, GapRunDomainOwner)> = Vec::new();
        let mut cursor = gap_s0;
        while cursor < gap_e0_excl {
            if !is_dssp_structured(self.ss[cursor]) {
                cursor += 1;
                continue;
            }
            let r_s = cursor;
            while cursor < gap_e0_excl && is_dssp_structured(self.ss[cursor]) {
                cursor += 1;
            }
            let r_e = cursor - 1;
            let owner = self.classify_gap_run((r_s, r_e), dom_a_0b, dom_b_0b);
            runs.push((r_s, r_e, owner));
        }

        // N<->C-symmetric non-crossing sweeps (`INV-1B-3`).
        let first_b_idx = runs
            .iter()
            .position(|&(_, _, o)| o == GapRunDomainOwner::DomainB)
            .unwrap_or(runs.len());
        let last_a_idx = runs
            .iter()
            .rposition(|&(_, _, o)| o == GapRunDomainOwner::DomainA);

        let tight_a_end = runs[..first_b_idx]
            .iter()
            .filter(|&&(_, _, o)| o == GapRunDomainOwner::DomainA)
            .map(|&(_, r_e, _)| u16::try_from(r_e + 1).unwrap_or(a_e1))
            .max()
            .unwrap_or(a_e1);

        let suffix_start = last_a_idx.map_or(0, |idx| idx + 1);
        let tight_b_start = runs[suffix_start..]
            .iter()
            .filter(|&&(_, _, o)| o == GapRunDomainOwner::DomainB)
            .map(|&(r_s, _, _)| u16::try_from(r_s + 1).unwrap_or(b_s1))
            .min()
            .unwrap_or(b_s1);

        if tight_a_end < tight_b_start {
            (tight_a_end, tight_b_start)
        } else {
            (a_e1, b_s1)
        }
    }

    fn tighten_domain_spans(&self, spans: &[ConstructSpan1]) -> Vec<ConstructSpan1> {
        if spans.len() < 2 {
            return spans.to_vec();
        }
        let mut raw: Vec<[u16; 2]> = spans
            .iter()
            .map(|s| [s.start_1based(), s.end_1based()])
            .collect();
        for idx in 0..(spans.len() - 1) {
            let (tight_a_end, tight_b_start) =
                self.tighten_domain_pair_bounds(spans[idx], spans[idx + 1]);
            raw[idx][1] = tight_a_end;
            raw[idx + 1][0] = tight_b_start;
        }
        raw.into_iter()
            .filter_map(|[s, e]| ConstructSpan1::from_raw_1based(s, e))
            .collect()
    }

    fn has_3d_delta_loop_deletion(
        &self,
        anchor_a0: usize,
        anchor_b0: usize,
        gap_len: usize,
    ) -> bool {
        let (Some(atom_a), Some(atom_b)) = (
            self.atom_idx.get(anchor_a0).copied().flatten(),
            self.atom_idx.get(anchor_b0).copied().flatten(),
        ) else {
            return false;
        };
        if atom_b <= atom_a {
            return false;
        }
        let template_polymer_gap =
            polymer_sep_slice(&self.canon_gaps, atom_a, atom_b).saturating_sub(1);
        template_polymer_gap >= gap_len.saturating_add(3)
    }
}

fn build_tightened_synthetic_linker_entry(
    backbone: &ProjectedDsspBackbone<'_>,
    gap_span: ConstructSpan1,
    anchor_a0: usize,
    anchor_b0: usize,
    intent: ConstructCompartmentIntent,
) -> Option<InterDomainLinkerAuditDto> {
    let gap_s0 = usize::from(gap_span.start_1based() - 1);
    let gap_e0 = usize::from(gap_span.end_1based());
    let slice = backbone.residues.get(gap_s0..gap_e0)?;
    let comp = AaComposition::from_residues(slice);
    let linker_class = if slice.len() >= 8 && comp.gravy() > 0.50 {
        pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk
    } else {
        pvault_core::biophysics::LinkerClass::FlexibleGs
    };
    let anchor_ca_pair = backbone
        .ca
        .get(anchor_a0)
        .copied()
        .flatten()
        .zip(backbone.ca.get(anchor_b0).copied().flatten());
    build_engineered_linker_audit_dto(
        backbone.residues,
        gap_span,
        linker_class,
        intent,
        anchor_ca_pair,
    )
}

/// Evaluates inter-domain linkers with optional 3D-DSSP domain boundary tightening, short
/// synthetic GS (`2..=12 aa`) classification, and `PolymerGapRun`-aware 3D `Δloop` (`2..=15 aa`)
/// tautness auditing while reconciling cleanly with `pvault-core` (`INV-1B-3`,
/// `INV-AUDIT-COMMERCIAL-SUITE`).
pub(crate) fn evaluate_3d_anchored_inter_domain_linkers(
    residues: &[Residue],
    projected_spans: &[ConstructSpan1],
    p3d_and_proj: Option<(&PrecomputedCluster3d, &AtomConstructProjection)>,
    intent: ConstructCompartmentIntent,
    tm_spans: &[ConstructSpan1],
) -> Vec<InterDomainLinkerAuditDto> {
    let backbone = p3d_and_proj
        .filter(|_| projected_spans.len() >= 2)
        .map(|(p3d, proj)| ProjectedDsspBackbone::build(p3d, proj, residues));
    let tightened_spans = backbone.as_ref().map_or_else(
        || projected_spans.to_vec(),
        |b| b.tighten_domain_spans(projected_spans),
    );
    let fallback_ca: Option<Vec<Option<[f32; 3]>>> = if backbone.is_none() {
        p3d_and_proj.map(|(p3d, proj)| {
            (0..residues.len())
                .map(|q_idx| {
                    proj.construct_to_atom_usize(q_idx)
                        .and_then(|a_idx| p3d.atoms0.get(a_idx))
                        .map(|a| a.ca)
                })
                .collect()
        })
    } else {
        None
    };
    let ca_slice = backbone
        .as_ref()
        .map(|b| b.ca.as_slice())
        .or(fallback_ca.as_deref());
    let domain_slice: &[ConstructSpan1] = if tightened_spans.len() >= 2 {
        &tightened_spans
    } else {
        &[]
    };
    let mut linkers =
        audit_inter_domain_linkers_with_optional_ca(residues, domain_slice, ca_slice, intent);
    // INV-P2-6-LINKER-DOMAIN-GUARD: when `< 2` domains are resolved, retain fallback synthetic
    // linkers only when flanked by `>= 20 aa` on BOTH sides (two distinct unannotated domains),
    // preventing pure synthetic repeats or short terminal tags from emitting `INTER_DOMAIN_LINKER_PASS`.
    if domain_slice.is_empty() {
        let seq_len = residues.len();
        linkers.retain(|lnk| {
            usize::from(lnk.span.start_1based().saturating_sub(1)) >= 20
                && seq_len.saturating_sub(usize::from(lnk.span.end_1based())) >= 20
        });
    }

    // INV-AUDIT-STAGE-SSOT-2: any inter-domain gap overlapping a Stage-1 transmembrane helix
    // span is a transmembrane connector and MUST NEVER be classified as an inter-domain linker
    // (eliminating hydrophobic_collapse_risk false positives on multi-pass TM proteins under any
    // expression intent).
    if !tm_spans.is_empty() {
        linkers.retain(|lnk| !tm_spans.iter().any(|tm| lnk.span.overlaps(*tm)));
    }

    let Some(ref b) = backbone else {
        return linkers;
    };
    let mut inserted = false;
    for pair in tightened_spans.windows(2) {
        let a_end_1 = pair[0].end_1based();
        let b_start_1 = pair[1].start_1based();
        if b_start_1 <= a_end_1.saturating_add(1) {
            continue;
        }
        let gap_start_1 = a_end_1.saturating_add(1);
        let gap_end_1 = b_start_1.saturating_sub(1);
        let Some(gap_span) = ConstructSpan1::from_raw_1based(gap_start_1, gap_end_1) else {
            continue;
        };
        if tm_spans.iter().any(|tm| gap_span.overlaps(*tm)) {
            continue;
        }
        let gap_s0 = usize::from(gap_start_1 - 1);
        let gap_e0 = usize::from(gap_end_1);
        if gap_e0 > residues.len() {
            continue;
        }
        let gap_slice = &residues[gap_s0..gap_e0];
        let anchor_a0 = usize::from(a_end_1 - 1);
        let anchor_b0 = usize::from(b_start_1 - 1);
        let qualifies = is_short_synthetic_gs_linker(gap_slice)
            || ((2..=15).contains(&gap_slice.len())
                && contains_gs_digram(gap_slice)
                && b.has_3d_delta_loop_deletion(anchor_a0, anchor_b0, gap_slice.len()));
        if !qualifies {
            continue;
        }
        let Some(upgraded) =
            build_tightened_synthetic_linker_entry(b, gap_span, anchor_a0, anchor_b0, intent)
        else {
            continue;
        };
        if let Some(existing) = linkers.iter_mut().find(|l| l.span == gap_span) {
            let is_upgradeable_natural = existing.linker_class
                == pvault_core::biophysics::LinkerClass::NaturalInterdomain
                || (existing.linker_class
                    == pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk
                    && !contains_core_synthetic_linker_motif(gap_slice));
            if is_upgradeable_natural {
                *existing = upgraded;
            }
        } else if !linkers.iter().any(|l| l.span.overlaps(gap_span)) {
            linkers.push(upgraded);
            inserted = true;
        }
    }
    if inserted {
        linkers.sort_unstable_by_key(|l| l.span);
    }
    linkers
}

#[derive(Copy, Clone)]
struct DomainProjectionSpec<'a> {
    construct_residues: &'a [Residue],
    primary_anchors: PrimarySeqAnchors,
    active_stem: Option<&'a str>,
    candidate_stems: &'a [String],
    spine: &'a PrecomputedChainSpine,
    /// Governs whether `PVDOM23` truncation evaluation is enabled (`FullConstruct`) or vetoed on a
    /// windowed `DomainResidueMap` sub-slice (`WindowedSubSliceVeto`; `INV-1`, `INV-2`).
    truncation_policy: TruncationEvalPolicy,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn is_header_sid_homologous_to_construct(
        self,
        sid: SeqId,
        construct_residues: &[Residue],
        matched_sid: Option<SeqId>,
    ) -> bool {
        if Some(sid) == matched_sid {
            return true;
        }
        if construct_residues.is_empty() {
            return false;
        }
        let Ok(cand_seq) = self.reader().decode_sequence(sid) else {
            return false;
        };
        if cand_seq.is_empty() {
            return false;
        }
        let stats = project_member_blosum62_stats(&cand_seq, construct_residues);
        let min_len = cand_seq.len().min(construct_residues.len());
        stats.mapped >= 20.min(min_len)
            && stats.mapped * 5 >= min_len * 2
            && stats.conserved * 2 >= stats.mapped
            && stats.conserved * 3 >= min_len
    }

    fn resolve_preferred_exact_chain_sid(
        self,
        chain: &ParsedFastaChain,
        seeded_unique_member_sid: Option<SeqId>,
        exact_member_sid: Option<SeqId>,
        matched_sid: Option<SeqId>,
        header_agnostic: bool,
    ) -> Option<SeqId> {
        let umask = self.universe_mask();
        let in_mask = |sid: SeqId| umask.is_none_or(|u| u.contains(sid.get()));
        if let Some(sid) = seeded_unique_member_sid.filter(|&sid| in_mask(sid)) {
            return Some(sid);
        }
        if let Some(sid) = exact_member_sid.filter(|&sid| in_mask(sid)) {
            return Some(sid);
        }
        if header_agnostic {
            return None;
        }
        let verify = |sid: SeqId| {
            in_mask(sid)
                && self.is_header_sid_homologous_to_construct(sid, &chain.residues, matched_sid)
        };
        lookup_header_accession_seq_id(self.reader().metadata(), &chain.header)
            .filter(|&sid| verify(sid))
            .or_else(|| {
                extract_canonical_query_accession(&chain.header)
                    .and_then(|ac| {
                        resolve_unmasked_protein_seed_seq_id_fast(self.reader().as_ref(), ac)
                    })
                    .filter(|&sid| verify(sid))
            })
    }

    fn collect_high_id_cluster_sibling_stems(
        self,
        cluster_id: ClusterId,
        exclude_sid: Option<SeqId>,
    ) -> Vec<String> {
        struct RankedSiblingStem {
            priority: (bool, bool, u8, u8),
            canon_stem: String,
            acc: String,
        }
        const SIBLING_SCAN_CAP: usize = 256;
        const MAX_SIBLING_UNIPROT_STEMS: usize = 12;

        let view = self.reader().index_view();
        let meta = self.reader().metadata();
        let range = view.cluster_seq_id_range(cluster_id);
        let first_raw_sid = range.start;
        // Collect prioritized candidates across the bounded O(1) scan window, ordering full-length
        // classic 6-char Swiss-Prot/UniProtKB siblings (`cov >= 95%, pct_id >= 80%`) strictly ahead
        // of lower-coverage 10-char `TrEMBL` entries (`INV-1`).
        let mut ranked: Vec<RankedSiblingStem> = Vec::with_capacity(32);
        for raw_sid in range.take(SIBLING_SCAN_CAP) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if Some(sid) == exclude_sid {
                continue;
            }
            let Some(entry) = view.seq_entry(sid) else {
                continue;
            };
            let (pct_id, cov) = if raw_sid == first_raw_sid {
                (100u8, 100u8)
            } else {
                (entry.pct_id_to_centroid, entry.cov_to_centroid)
            };
            if cov < 80 || pct_id < 50 {
                continue;
            }
            let Ok(acc) = meta.get_accession(sid) else {
                continue;
            };
            let Some(canon_stem) = extract_canonical_uniprot_stem(&acc) else {
                continue;
            };
            if ranked
                .iter()
                .any(|item| item.canon_stem.eq_ignore_ascii_case(canon_stem))
            {
                continue;
            }
            let is_tier1 = pct_id >= 80;
            let is_full_classic = is_tier1 && cov >= 95 && canon_stem.len() == 6;
            ranked.push(RankedSiblingStem {
                priority: (
                    is_full_classic,
                    is_tier1 && canon_stem.len() == 6,
                    cov,
                    pct_id,
                ),
                canon_stem: canon_stem.to_owned(),
                acc,
            });
        }
        ranked.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.canon_stem.cmp(&b.canon_stem))
        });
        let mut stems = Vec::with_capacity(MAX_SIBLING_UNIPROT_STEMS * 2);
        for item in ranked.into_iter().take(MAX_SIBLING_UNIPROT_STEMS) {
            push_unique_stem(&mut stems, &item.canon_stem);
            push_expanded_query_stems(&mut stems, &item.acc);
        }
        stems
    }
}

/// Maximum number of qualifying secondary `cluster_hits` scanned during generalized `.pdom`
/// homolog alignment projection (`INV-P3A-PDOM-HOMOLOG-PROJ-1`).
const MAX_SECONDARY_HOMOLOG_PDOM_HITS: usize = 8;
/// Strict Karlin–Altschul E-value ceiling for secondary homolog `.pdom` projection.
const SECONDARY_HOMOLOG_PDOM_MAX_E_VALUE: f64 = 1e-3;
/// Rost (1999) safe homology identity floor (`>= 35%`) preventing de novo / twilight false domains.
const SECONDARY_HOMOLOG_PDOM_MIN_PCT_ID: u8 = 35;
/// Minimum full-construct query coverage (`>= 60%`) for full-chain secondary `.pdom` projection.
const SECONDARY_HOMOLOG_PDOM_MIN_FULL_COV: u8 = 60;

#[inline]
fn is_qualifying_secondary_pdom_homolog(hit: &TransitiveClusterHit) -> bool {
    hit.e_value.is_finite()
        && hit.e_value <= SECONDARY_HOMOLOG_PDOM_MAX_E_VALUE
        && hit.pct_id_aligned >= SECONDARY_HOMOLOG_PDOM_MIN_PCT_ID
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_secondary_homolog_hit_pdom(
        self,
        residues: &[Residue],
        hit: &TransitiveClusterHit,
        centroid_acc: &str,
        spine: &PrecomputedChainSpine,
        truncation_policy: TruncationEvalPolicy,
    ) -> PdomProjectionResult {
        let mut hit_stems = Vec::with_capacity(6);
        if let Some(canon) = extract_canonical_uniprot_stem(centroid_acc) {
            push_unique_stem(&mut hit_stems, canon);
        }
        push_expanded_query_stems(&mut hit_stems, centroid_acc);
        self.expand_stem_bridges_into(&mut hit_stems, 0);
        self.resolve_pdom_with_sibling_fallback(
            residues,
            PrimarySeqAnchors {
                matched_sid: None,
                centroid_sid: Some(hit.centroid_seq_id),
            },
            &hit_stems,
            Some(hit.cluster_id),
            spine,
            truncation_policy,
        )
    }

    fn try_secondary_homolog_centroids_pdom(
        self,
        residues: &[Residue],
        cluster_hits: &[TransitiveClusterHit],
        spine: &PrecomputedChainSpine,
        truncation_policy: TruncationEvalPolicy,
        domain_map_filter: Option<(&crate::structural_model::DomainResidueMap, usize)>,
    ) -> PdomProjectionResult {
        if let Some((residue_map, _)) = domain_map_filter
            && residue_map.domain_len() == 0
        {
            return PdomProjectionResult::default();
        }
        let meta = self.reader().metadata();
        let mut ranker = PdomBatchRanker::default();
        // 2-pass priority scan (`INV-P3A-PDOM-HOMOLOG-PROJ-1`, `INV-1`):
        // Pass 1 checks qualifying homologs with canonical UniProtKB centroids first so expression-tag
        // PDB fusion chimeras (`1-member UniRef100_UPI*` clusters, e.g., 60+ MBP fusions) never starve
        // the `MAX_SECONDARY_HOMOLOG_PDOM_HITS` budget. Pass 2 checks multi-member non-UniProtKB
        // clusters (`member_count > 1`) whose siblings may carry `.pdom` stems. Exhaustively ranks
        // all checked hits via `PdomBatchRanker` with zero first-hit partial-fragment short-circuit.
        for canonical_centroid_pass in [true, false] {
            let mut checked = 0usize;
            for hit in cluster_hits.iter().skip(1) {
                if checked >= MAX_SECONDARY_HOMOLOG_PDOM_HITS {
                    break;
                }
                if !is_qualifying_secondary_pdom_homolog(hit)
                    || (domain_map_filter.is_none()
                        && hit.cov_query < SECONDARY_HOMOLOG_PDOM_MIN_FULL_COV)
                {
                    continue;
                }
                let Ok(acc) = meta.get_accession(hit.centroid_seq_id) else {
                    continue;
                };
                let has_canonical_stem = extract_canonical_uniprot_stem(&acc).is_some();
                if canonical_centroid_pass {
                    if !has_canonical_stem {
                        continue;
                    }
                } else if has_canonical_stem || hit.member_count <= 1 {
                    continue;
                }
                if let Some((residue_map, seq_len)) = domain_map_filter {
                    let dom_len = residue_map.domain_len();
                    let hit_topo =
                        crate::chain_eval::extract_effective_domain_topology(hit, seq_len);
                    let mut local_ov = 0usize;
                    for &hsp in hit_topo.segments() {
                        let hs0 = usize::from(hsp.start_1based().saturating_sub(1)).min(seq_len);
                        let he0 = usize::from(hsp.end_1based()).min(seq_len).max(hs0);
                        for seg in residue_map.segments() {
                            local_ov += he0
                                .min(seg.construct_end0())
                                .saturating_sub(hs0.max(seg.construct_start0));
                        }
                    }
                    if local_ov.saturating_mul(10) < dom_len.saturating_mul(7) {
                        continue;
                    }
                }
                checked += 1;
                let res = self.resolve_secondary_homolog_hit_pdom(
                    residues,
                    hit,
                    &acc,
                    spine,
                    truncation_policy,
                );
                ranker.push(res, Some(&acc));
            }
        }
        ranker.finish()
    }

    fn resolve_pdom_with_sibling_fallback(
        self,
        residues: &[Residue],
        primary_anchors: PrimarySeqAnchors,
        candidate_stems: &[String],
        cluster_id: Option<ClusterId>,
        spine: &PrecomputedChainSpine,
        truncation_policy: TruncationEvalPolicy,
    ) -> PdomProjectionResult {
        let primary = self.resolve_and_project_pdom_domains(
            residues,
            primary_anchors,
            candidate_stems,
            spine,
            truncation_policy,
        );
        // Inter-tier short-circuit ONLY after exhaustively ranking the primary batch (`INV-1`).
        if primary.satisfies_inter_tier_early_exit(residues.len()) {
            return primary;
        }
        let Some(cid) = cluster_id.or_else(|| {
            primary_anchors
                .centroid_sid
                .and_then(|sid| self.reader().index_view().cluster_id_for_seq(sid))
        }) else {
            return primary;
        };
        let sib_stems =
            self.collect_high_id_cluster_sibling_stems(cid, primary_anchors.centroid_sid);
        if sib_stems.is_empty() {
            return primary;
        }
        let sib = self.resolve_and_project_pdom_domains(
            residues,
            primary_anchors,
            &sib_stems,
            spine,
            truncation_policy,
        );
        PdomBatchRanker::merge_two(primary, sib)
    }
}

/// Returns `true` iff `pdom_spans` already substantially covers the 0-based construct interval
/// `[seg_s0, seg_e0)` (`overlap >= 15 aa` or `>= 25%` of segment width), avoiding spurious skips
/// caused by `1..=5 aa` boundary touches (`RW-4`).
fn pdom_spans_substantially_cover_segment(
    pdom_spans: &[LabeledDomainSpan],
    seg_s0: usize,
    seg_e0: usize,
) -> bool {
    let seg_len = seg_e0.saturating_sub(seg_s0);
    if seg_len == 0 {
        return true;
    }
    let mut covered = 0usize;
    for d in pdom_spans {
        let ds0 = usize::from(d.span.start_1based().saturating_sub(1));
        let de0 = usize::from(d.span.end_1based());
        let ov = de0.min(seg_e0).saturating_sub(ds0.max(seg_s0));
        covered = covered.saturating_add(ov);
    }
    let capped = covered.min(seg_len);
    capped >= 15 || capped.saturating_mul(4) >= seg_len
}

fn pdom_spans_cover_all_map_segments(
    pdom_spans: &[LabeledDomainSpan],
    residue_map: &crate::structural_model::DomainResidueMap,
) -> bool {
    residue_map.segments().iter().all(|seg| {
        pdom_spans_substantially_cover_segment(
            pdom_spans,
            seg.construct_start0,
            seg.construct_end0(),
        )
    })
}

fn push_mapped_local_pdom_spans(
    win_spans: Vec<LabeledDomainSpan>,
    residue_map: &crate::structural_model::DomainResidueMap,
    seq_len: usize,
    out: &mut Vec<LabeledDomainSpan>,
) -> bool {
    let mut added = false;
    for sp in win_spans {
        for proj_sp in residue_map.project_local_span_to_construct_segments(sp.span, seq_len) {
            out.push(LabeledDomainSpan {
                span: proj_sp,
                family_name: sp.family_name.clone(),
                canonical_len_bounds: sp.canonical_len_bounds,
            });
            added = true;
        }
    }
    added
}

/// Windowed Sub-Slice Veto (`INV-2`): merges per-window canonical bounds and truncation evidence
/// into `(has_canonical_bounds, truncated_domain, truncated_locus)`, invoking `full_check_fn`
/// strictly on FULL construct residues whenever a sub-slice window produced zero intact spans.
fn record_windowed_pdom_truncation_meta(
    win_res: &PdomProjectionResult,
    is_full_construct: bool,
    has_canonical_bounds: &mut bool,
    truncated_domain: &mut Option<PdomDomainTruncation>,
    truncated_locus: Option<&mut Option<ConstructSpan1>>,
    full_check_fn: impl FnOnce() -> PdomProjectionResult,
) {
    if is_full_construct {
        *has_canonical_bounds |= win_res.has_canonical_bounds;
        if let Some(ref tr) = win_res.truncated_domain {
            update_worst_truncation(
                truncated_domain,
                truncated_locus,
                tr,
                win_res.truncated_locus,
            );
        }
    } else {
        *has_canonical_bounds |= win_res
            .spans
            .iter()
            .any(|s| s.canonical_len_bounds.is_some());
        if win_res.spans.is_empty() {
            let full_check = full_check_fn();
            *has_canonical_bounds |= full_check.has_canonical_bounds;
            if let Some(ref tr) = full_check.truncated_domain {
                update_worst_truncation(
                    truncated_domain,
                    truncated_locus,
                    tr,
                    full_check.truncated_locus,
                );
            }
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Stage 1 (pre-crop / pre-cleavage): resolves pre-DOMAK `.pdom` Pfam domains across the
    /// primary match and (on multi-domain chimeras) across all `domain_cover` [`DomainResidueMap`]
    /// segments, projecting domain-local spans strictly via `DomainResidueMap`
    /// (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`,
    /// `INV-P3A-PDOM-HOMOLOG-PROJ-1`, `INV-1`).
    pub(crate) fn resolve_pre_domak_pdom_domains(
        self,
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        spine: &PrecomputedChainSpine,
        domain_cover: &[&TransitiveClusterHit],
    ) -> PreDomakPdomResult {
        let matched_sid = ctx.matched_seq_id.and_then(SeqId::new);
        let preferred_exact_sid = self.resolve_preferred_exact_chain_sid(
            chain,
            ctx.seeded_unique_member_sid,
            ctx.exact_member_sid,
            matched_sid,
            ctx.header_agnostic,
        );
        let primary_anchors = PrimarySeqAnchors {
            matched_sid: preferred_exact_sid,
            centroid_sid: matched_sid,
        };
        let candidate_stems =
            self.collect_domain_lookup_stems(chain, ctx, preferred_exact_sid, spine);
        let primary_cid = ctx.cluster_hits.first().map(|h| h.cluster_id);

        let mut merged = if domain_cover.len() > 1 {
            self.resolve_multidomain_map_pdom_spans(
                chain,
                ctx,
                spine,
                domain_cover,
                primary_anchors,
                &candidate_stems,
            )
        } else {
            PdomProjectionResult::default()
        };
        if merged.spans.is_empty() {
            let primary = self.resolve_pdom_with_sibling_fallback(
                &chain.residues,
                primary_anchors,
                &candidate_stems,
                primary_cid,
                spine,
                TruncationEvalPolicy::FullConstruct,
            );
            let combined = if primary.spans.is_empty() || !primary.parent_meets_full_length_floor {
                let sec = self.try_secondary_homolog_centroids_pdom(
                    &chain.residues,
                    ctx.cluster_hits,
                    spine,
                    TruncationEvalPolicy::FullConstruct,
                    None,
                );
                PdomBatchRanker::merge_two(primary, sec)
            } else {
                primary
            };
            merged.merge_meta_from(&combined);
            merged.spans = combined.spans;
        }

        let ann = extract_pre_domak_pdom_annotations(&merged.spans);
        PreDomakPdomResult {
            spans: merged.spans,
            sea_spans: ann.sea_spans,
            cofactors: ann.cofactors,
            family_summary: ann.family_summary,
            truncated_domain: merged.truncated_domain,
            has_canonical_bounds: merged.has_canonical_bounds,
            origin: PdomSpanOrigin::HomologyProjected,
        }
    }

    fn resolve_multidomain_map_pdom_spans(
        self,
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        spine: &PrecomputedChainSpine,
        domain_cover: &[&TransitiveClusterHit],
        primary_anchors: PrimarySeqAnchors,
        primary_stems: &[String],
    ) -> PdomProjectionResult {
        let seq_len = chain.residues.len();
        let topos_and_maps =
            crate::chain_eval::compute_domain_cover_topologies(domain_cover, seq_len);
        let mut pdom_spans = Vec::new();
        let mut merged_meta = PdomProjectionResult::default();
        for (idx, (&hit, (_, residue_map))) in domain_cover.iter().zip(&topos_and_maps).enumerate()
        {
            if residue_map.is_empty() || pdom_spans_cover_all_map_segments(&pdom_spans, residue_map)
            {
                continue;
            }
            let dom_residues = residue_map.extract_residues(&chain.residues);
            let is_full_construct = residue_map.domain_len() >= seq_len;
            let win_policy = TruncationEvalPolicy::from_is_full_construct(is_full_construct);
            let centroid_acc = self
                .reader()
                .metadata()
                .get_accession(hit.centroid_seq_id)
                .ok();
            let mut win_stems = if idx == 0 {
                primary_stems.to_vec()
            } else {
                Vec::new()
            };
            if let Some(ref acc) = centroid_acc {
                push_expanded_query_stems(&mut win_stems, acc);
            }
            self.expand_stem_bridges_into(&mut win_stems, 0);
            let anchors = if idx == 0 {
                primary_anchors
            } else {
                PrimarySeqAnchors {
                    matched_sid: None,
                    centroid_sid: Some(hit.centroid_seq_id),
                }
            };
            let mut win_res = self.resolve_pdom_with_sibling_fallback(
                &dom_residues,
                anchors,
                &win_stems,
                Some(hit.cluster_id),
                spine,
                win_policy,
            );
            if win_res.spans.is_empty() || !win_res.parent_meets_full_length_floor {
                let sec_map = self.try_secondary_homolog_centroids_pdom(
                    &dom_residues,
                    ctx.cluster_hits,
                    spine,
                    TruncationEvalPolicy::WindowedSubSliceVeto,
                    Some((residue_map, seq_len)),
                );
                win_res = PdomBatchRanker::merge_two(win_res, sec_map);
            }
            record_windowed_pdom_truncation_meta(
                &win_res,
                is_full_construct,
                &mut merged_meta.has_canonical_bounds,
                &mut merged_meta.truncated_domain,
                Some(&mut merged_meta.truncated_locus),
                || {
                    self.verify_empty_window_truncation_on_full_construct(
                        &chain.residues,
                        anchors,
                        &win_stems,
                        hit.cluster_id,
                        ctx.cluster_hits,
                        spine,
                    )
                },
            );
            let _ =
                push_mapped_local_pdom_spans(win_res.spans, residue_map, seq_len, &mut pdom_spans);
        }
        PdomProjectionResult {
            spans: normalize_non_overlapping_labeled_domains(pdom_spans, seq_len),
            truncated_domain: merged_meta.truncated_domain,
            truncated_locus: merged_meta.truncated_locus,
            has_canonical_bounds: merged_meta.has_canonical_bounds,
            ..PdomProjectionResult::default()
        }
    }

    /// Windowed Sub-Slice Veto (`INV-2`): when a multi-domain window produced no intact span,
    /// evaluate truncation strictly against FULL `chain_residues` so artificial window splits never
    /// emit false truncations.
    fn verify_empty_window_truncation_on_full_construct(
        self,
        chain_residues: &[Residue],
        anchors: PrimarySeqAnchors,
        win_stems: &[String],
        cluster_id: ClusterId,
        cluster_hits: &[TransitiveClusterHit],
        spine: &PrecomputedChainSpine,
    ) -> PdomProjectionResult {
        let full_check = self.resolve_pdom_with_sibling_fallback(
            chain_residues,
            anchors,
            win_stems,
            Some(cluster_id),
            spine,
            TruncationEvalPolicy::FullConstruct,
        );
        if !full_check.has_canonical_bounds || !full_check.parent_meets_full_length_floor {
            let sec_full = self.try_secondary_homolog_centroids_pdom(
                chain_residues,
                cluster_hits,
                spine,
                TruncationEvalPolicy::FullConstruct,
                None,
            );
            PdomBatchRanker::merge_two(full_check, sec_full)
        } else {
            full_check
        }
    }

    /// **Phase 3A Pre-Rescue `.pdom` Backfill (`Plan §1.3`)**: backfills missing `.pdom` Pfam
    /// annotations from admitted 3D templates' `UniProt` `secondary_accession`/`primary_accession`
    /// projected strictly through each domain's [`DomainResidueMap`] (preventing bleed across
    /// insertion seams or linkers), then immediately re-runs [`extract_pre_domak_pdom_annotations`]
    /// so Stage 3B rescue and Stage 4 diagnostics observe synchronized
    /// `has_outer_membrane_beta_barrel`, `has_ig_domain`, `cofactors`, `sea_spans`,
    /// `truncated_domain`, and `has_canonical_bounds`.
    pub(crate) fn backfill_pre_domak_pdom_from_3d_templates(
        self,
        construct_residues: &[Residue],
        spine: &PrecomputedChainSpine,
        templates: &[(
            &PrecomputedCluster3d,
            &crate::structural_model::DomainResidueMap,
        )],
        pre_domak: &mut PreDomakPdomResult,
    ) -> bool {
        if construct_residues.is_empty() || templates.is_empty() {
            return false;
        }
        let seq_len = construct_residues.len();
        let mut added = false;
        for &(p3d, residue_map) in templates {
            if residue_map.is_empty()
                || pdom_spans_cover_all_map_segments(&pre_domak.spans, residue_map)
            {
                continue;
            }
            let mut stems = Vec::with_capacity(6);
            if let Some(sec) = p3d.resolved_3d.secondary_accession.as_deref() {
                push_expanded_query_stems(&mut stems, sec);
            }
            if let Some(prim) = p3d.resolved_3d.primary_accession.as_deref() {
                push_expanded_query_stems(&mut stems, prim);
            }
            if stems.is_empty() {
                continue;
            }
            self.expand_stem_bridges_into(&mut stems, 0);
            let dom_residues = residue_map.extract_residues(construct_residues);
            let is_full_construct = residue_map.domain_len() >= seq_len;
            let found = self.resolve_and_project_pdom_domains(
                &dom_residues,
                PrimarySeqAnchors::default(),
                &stems,
                spine,
                TruncationEvalPolicy::from_is_full_construct(is_full_construct),
            );
            record_windowed_pdom_truncation_meta(
                &found,
                is_full_construct,
                &mut pre_domak.has_canonical_bounds,
                &mut pre_domak.truncated_domain,
                None,
                || {
                    self.resolve_and_project_pdom_domains(
                        construct_residues,
                        PrimarySeqAnchors::default(),
                        &stems,
                        spine,
                        TruncationEvalPolicy::FullConstruct,
                    )
                },
            );
            if push_mapped_local_pdom_spans(found.spans, residue_map, seq_len, &mut pre_domak.spans)
            {
                added = true;
            }
        }
        if added {
            pre_domak.spans = normalize_non_overlapping_labeled_domains(
                std::mem::take(&mut pre_domak.spans),
                seq_len,
            );
            let ann = extract_pre_domak_pdom_annotations(&pre_domak.spans);
            pre_domak.sea_spans = ann.sea_spans;
            pre_domak.cofactors = ann.cofactors;
            pre_domak.family_summary = ann.family_summary;
        }
        added
    }

    /// Stage 2 (post-cleavage): runs DOMAK 3D segmentation when `.pdom` has `< 2` domains (and not
    /// superseded by composite 3D), normalizes domain DTOs, evaluates inter-domain linkers bounded
    /// by `target_core_bounds`, and computes template point mutations.
    pub(crate) fn finalize_chain_domains_and_linkers(
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        spine: &PrecomputedChainSpine,
        pre_domak: PreDomakPdomResult,
        target_core_bounds: Option<pvault_core::types::ConstructSpan1>,
        is_composite_3d: bool,
        tm_spans: &[ConstructSpan1],
    ) -> ChainDomainsAndLinkers {
        let PreDomakPdomResult {
            spans: pdom_spans,
            sea_spans: pdom_sea_spans,
            cofactors: pdom_cofactors,
            family_summary: pdom_summary,
            ..
        } = pre_domak;
        let mut domain_source = (!pdom_spans.is_empty()).then_some(ConstructDomainSource::PfamPdom);
        let mut raw_labeled = pdom_spans;

        if !is_composite_3d
            && raw_labeled.len() < 2
            && let (Some(p3d), Some(proj)) = (
                spine.pre_resolved_3d.as_deref(),
                spine.core.projection.as_ref(),
            )
        {
            let domak_spans = segment_construct_domains_domak_3d(p3d, proj, chain.residues.len());
            if domak_spans.len() >= 2 {
                domain_source = Some(ConstructDomainSource::Domak3d);
                raw_labeled = domak_spans
                    .into_iter()
                    .map(|span| LabeledDomainSpan {
                        span,
                        family_name: None,
                        canonical_len_bounds: None,
                    })
                    .collect();
            }
        }

        let normalized =
            normalize_non_overlapping_labeled_domains(raw_labeled, chain.residues.len());
        let domains = build_domain_span_dtos(&normalized, domain_source);
        let projected_spans: Vec<pvault_core::types::ConstructSpan1> =
            normalized.iter().map(|d| d.span).collect();

        // Suppress superseded single-template 3D coordinates and template_mutations on composite
        // multi-domain chains (`Plan §1.3`).
        let p3d_and_proj = (!is_composite_3d)
            .then(|| {
                spine
                    .pre_resolved_3d
                    .as_deref()
                    .zip(spine.core.projection.as_ref())
            })
            .flatten();
        let mut linkers = evaluate_3d_anchored_inter_domain_linkers(
            &chain.residues,
            &projected_spans,
            p3d_and_proj,
            ctx.intent,
            tm_spans,
        );
        if let Some(core) = target_core_bounds {
            linkers.retain(|lnk| {
                lnk.span.start_1based() >= core.start_1based()
                    && lnk.span.end_1based() <= core.end_1based()
            });
        }
        let template_mutations = if is_composite_3d {
            Vec::new()
        } else {
            spine
                .pre_resolved_3d
                .as_deref()
                .filter(|p3d| {
                    p3d.resolved_3d
                        .structure_source
                        .is_some_and(pvault_core::types::StructureSource::is_experimental)
                })
                .map_or_else(Vec::new, |p3d| {
                    evaluate_template_mutations_against_reference(
                        &chain.residues,
                        p3d.active_3d_residues(),
                    )
                })
        };
        ChainDomainsAndLinkers {
            domains,
            pdom_sea_spans,
            pdom_cofactors,
            pdom_summary,
            template_mutations,
            inter_domain_linkers: linkers,
        }
    }

    fn collect_domain_lookup_stems(
        self,
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        preferred_exact_sid: Option<SeqId>,
        spine: &PrecomputedChainSpine,
    ) -> Vec<String> {
        let mut stems = Vec::with_capacity(8);
        let preferred_hdr_acc =
            preferred_exact_sid.and_then(|sid| self.reader().metadata().get_accession(sid).ok());
        let matched_hdr_acc = ctx
            .matched_seq_id
            .and_then(SeqId::new)
            .and_then(|sid| self.reader().metadata().get_accession(sid).ok());
        let non_exp_3d = spine.pre_resolved_3d.as_ref().filter(|p| {
            !p.resolved_3d
                .structure_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        });
        let p3d_prim_acc = non_exp_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref());
        let p3d_sec_acc = non_exp_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref());
        let raw_hdr_ac = (!ctx.header_agnostic)
            .then(|| extract_canonical_query_accession(&chain.header))
            .flatten();
        let raw_hdr_tok = (!ctx.header_agnostic)
            .then(|| chain.header.split_whitespace().next())
            .flatten();

        for raw in [
            preferred_hdr_acc.as_deref(),
            preferred_exact_sid.and(raw_hdr_ac),
            preferred_exact_sid.and(raw_hdr_tok),
            ctx.matched_accession,
            matched_hdr_acc.as_deref(),
            p3d_prim_acc,
            p3d_sec_acc,
        ]
        .into_iter()
        .flatten()
        {
            push_expanded_query_stems(&mut stems, raw);
        }
        self.expand_stem_bridges_into(&mut stems, 0);

        if preferred_exact_sid.is_none() {
            let tail_start = stems.len();
            for raw in [raw_hdr_ac, raw_hdr_tok].into_iter().flatten() {
                push_expanded_query_stems(&mut stems, raw);
            }
            if stems.len() > tail_start {
                self.expand_stem_bridges_into(&mut stems, tail_start);
            }
        }
        stems
    }

    fn expand_stem_bridges_into(self, stems: &mut Vec<String>, start_idx: usize) {
        let seed_snapshot: Vec<String> = stems[start_idx..].to_vec();
        let ref_table = global_uniprot_reference();
        for seed in &seed_snapshot {
            if let Some(ref rt) = ref_table
                && let Some(rec) = rt.lookup_member(seed, "")
            {
                push_expanded_query_stems(stems, rec.primary_acc.as_str());
                push_expanded_query_stems(stems, rec.entry_name.as_str());
            }
            if let Some(p3d) = self.structure_vault() {
                let p3d_view = p3d.index_view();
                let soa = p3d_view.soa_3d();
                for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(seed)) {
                    if soa
                        .source(cid.get() as usize)
                        .is_some_and(pvault_core::types::StructureSource::is_experimental)
                    {
                        continue;
                    }
                    if let Some(sec) = p3d.secondary_accession(cid) {
                        push_expanded_query_stems(stems, sec);
                    }
                    if let Some(sid) = SeqId::new(cid.get())
                        && let Ok(prim) = p3d.metadata().get_accession(sid)
                    {
                        push_expanded_query_stems(stems, &prim);
                    }
                }
            }
        }
        let bridged_snapshot: Vec<String> = stems[start_idx..].to_vec();
        for seed in &bridged_snapshot {
            for (_, full_acc) in self
                .reader()
                .metadata()
                .lookup_accession_stem_fast(seed, NonZeroU32::MIN)
            {
                push_expanded_query_stems(stems, &full_acc);
            }
        }
    }

    fn resolve_and_project_pdom_domains(
        self,
        construct_residues: &[Residue],
        primary_anchors: PrimarySeqAnchors,
        candidate_stems: &[String],
        spine: &PrecomputedChainSpine,
        truncation_policy: TruncationEvalPolicy,
    ) -> PdomProjectionResult {
        let primary_mask = self.universe_mask();
        let mut ranker = PdomBatchRanker::default();
        let mut seen_sets: Vec<(DomainRecordSource, Option<SeqId>, usize)> = Vec::new();
        let mut eval_records = |records: Vec<ResolvedDomainRecord>, active_stem: Option<&str>| {
            if records.is_empty() {
                return;
            }
            let key = (records[0].source, records[0].seq_id, records.len());
            if seen_sets.contains(&key) {
                return;
            }
            seen_sets.push(key);
            let projected = self.project_domain_records_onto_construct(
                &records,
                DomainProjectionSpec {
                    construct_residues,
                    primary_anchors,
                    active_stem,
                    candidate_stems,
                    spine,
                    truncation_policy,
                },
            );
            let stem_acc = active_stem.map(str::to_owned).or_else(|| {
                records[0].seq_id.and_then(|sid| {
                    records[0]
                        .source
                        .reader(self)
                        .and_then(|r| r.metadata().get_accession(sid).ok())
                })
            });
            ranker.push(projected, stem_acc.as_deref());
        };

        for sid in primary_anchors.iter_unique() {
            let found = resolve_domain_records_for_seq_id_in_reader(
                self.reader().as_ref(),
                DomainRecordSource::PrimaryVault,
                primary_mask,
                sid,
            );
            eval_records(found, None);
        }
        for stem in candidate_stems {
            let found = resolve_domain_records_in_reader(
                self.reader().as_ref(),
                DomainRecordSource::PrimaryVault,
                primary_mask,
                stem,
            );
            eval_records(found, Some(stem));
        }
        for (idx, dv) in self.domain_vaults().iter().enumerate() {
            for stem in candidate_stems {
                let found = resolve_domain_records_in_reader(
                    dv.as_ref(),
                    DomainRecordSource::DomainVault(idx),
                    None,
                    stem,
                );
                eval_records(found, Some(stem));
            }
        }
        ranker.finish()
    }

    fn parent_matches_domain_records(
        self,
        parent_seq: &[Residue],
        ordered: &[ResolvedDomainRecord],
    ) -> bool {
        let mut checked = 0usize;
        let mut matched = 0usize;
        for rec in ordered {
            let cs = rec.canon_span_1based.start_1based();
            let ce = rec.canon_span_1based.end_1based();
            let Some(sid) = rec.seq_id else {
                continue;
            };
            if usize::from(ce) > parent_seq.len() {
                continue;
            }
            let Some(target_reader) = rec.source.reader(self) else {
                continue;
            };
            let Ok(brick_seq) = target_reader.decode_sequence(sid) else {
                continue;
            };
            checked += 1;
            let parent_slice = &parent_seq[usize::from(cs - 1)..usize::from(ce)];
            if brick_slice_is_conserved(parent_slice, &brick_seq) {
                matched += 1;
            }
        }
        checked == 0 || matched > 0
    }

    fn decode_full_length_parent_in_primary_vault(
        self,
        sid: SeqId,
        max_canon_end: usize,
    ) -> Option<Vec<Residue>> {
        if self
            .reader()
            .domain_sidecar()
            .and_then(|d| d.domain_bounds_for_seq(sid))
            .is_some()
        {
            return None;
        }
        if let Ok(acc) = self.reader().metadata().get_accession(sid)
            && pvault_storage::metadata::index::parse_accession_residue_span(&acc).is_some()
        {
            return None;
        }
        self.reader()
            .decode_sequence(sid)
            .ok()
            .filter(|seq| seq.len() >= max_canon_end)
    }

    fn resolve_canonical_parent_in_primary_vault(
        self,
        active_stem: Option<&str>,
        candidate_stems: &[String],
        max_canon_end: usize,
        ordered: &[ResolvedDomainRecord],
        skip_anchors: PrimarySeqAnchors,
    ) -> Option<Vec<Residue>> {
        for stem in active_stem
            .into_iter()
            .chain(candidate_stems.iter().map(String::as_str))
        {
            let Some(sid) = resolve_unmasked_protein_seed_seq_id_fast(self.reader().as_ref(), stem)
            else {
                continue;
            };
            if skip_anchors.contains(sid) {
                continue;
            }
            if let Some(seq) = self.decode_full_length_parent_in_primary_vault(sid, max_canon_end)
                && self.parent_matches_domain_records(&seq, ordered)
            {
                return Some(seq);
            }
        }
        None
    }

    fn project_domain_records_onto_construct(
        self,
        records: &[ResolvedDomainRecord],
        spec: DomainProjectionSpec<'_>,
    ) -> PdomProjectionResult {
        let mut ordered = records.to_vec();
        ordered.sort_unstable_by_key(|r| r.canon_span_1based);
        ordered.dedup_by_key(|r| r.canon_span_1based);

        let max_canon_end = ordered
            .iter()
            .map(|r| usize::from(r.canon_span_1based.end_1based()))
            .max()
            .unwrap_or(0);
        let mut ranker = PdomBatchRanker::default();
        if max_canon_end > 0 {
            let parent_res = self.try_project_parent_domain_tiers(&ordered, spec, max_canon_end);
            if parent_res.spans.len() >= 2 {
                return parent_res;
            }
            ranker.push(parent_res, spec.active_stem);
        }

        // Fallback Tier 5: reader-scoped per-brick decoding onto construct tail
        let member_res = self.project_member_bricks_onto_construct(
            &ordered,
            spec.construct_residues,
            spec.truncation_policy,
        );
        ranker.push(member_res, spec.active_stem);
        ranker.finish()
    }

    fn try_project_parent_domain_tiers(
        self,
        ordered: &[ResolvedDomainRecord],
        spec: DomainProjectionSpec<'_>,
        max_canon_end: usize,
    ) -> PdomProjectionResult {
        let mut ranker = PdomBatchRanker::default();
        let mut push_tier = |res: PdomProjectionResult| -> bool {
            let is_multi = res.spans.len() >= 2;
            ranker.push(res, spec.active_stem);
            is_multi
        };

        // Tier 1: exact chain header / seeded unique member ahead of cluster centroid matched_seq_id
        for cand_sid in spec.primary_anchors.iter_unique() {
            if let Some(parent_seq) =
                self.decode_full_length_parent_in_primary_vault(cand_sid, max_canon_end)
                && self.parent_matches_domain_records(&parent_seq, ordered)
                && push_tier(project_canonical_domains_with_parent(
                    &parent_seq,
                    spec.construct_residues,
                    ordered,
                    spec.truncation_policy,
                ))
            {
                return ranker.finish();
            }
        }
        // Tier 2: exact canonical-accession lookup in primary vault (active_stem first)
        if let Some(parent_seq) = self.resolve_canonical_parent_in_primary_vault(
            spec.active_stem,
            spec.candidate_stems,
            max_canon_end,
            ordered,
            spec.primary_anchors,
        ) && push_tier(project_canonical_domains_with_parent(
            &parent_seq,
            spec.construct_residues,
            ordered,
            spec.truncation_policy,
        )) {
            return ranker.finish();
        }
        // Tier 3: pre-resolved 3D template with canonical origin == 0
        if let Some(p3d) = spec.spine.pre_resolved_3d.as_ref()
            && p3d.resolved_3d.span.is_none_or(|s| s.start().get() == 0)
            && p3d.active_3d_residues().len() >= max_canon_end
            && self.parent_matches_domain_records(p3d.active_3d_residues(), ordered)
            && push_tier(project_canonical_domains_with_parent(
                p3d.active_3d_residues(),
                spec.construct_residues,
                ordered,
                spec.truncation_policy,
            ))
        {
            return ranker.finish();
        }
        // Tier 4: multi-tile <AC> + <AC>-F2..FN stitched reference from P3dPackedResidueTable
        if let Some(p3d) = self.structure_vault() {
            for stem in spec
                .active_stem
                .into_iter()
                .chain(spec.candidate_stems.iter().map(String::as_str))
            {
                if let Some(stitched) = p3d.stitch_canonical_reference_residues(stem)
                    && stitched.len() >= max_canon_end
                    && self.parent_matches_domain_records(&stitched, ordered)
                    && push_tier(project_canonical_domains_with_parent(
                        &stitched,
                        spec.construct_residues,
                        ordered,
                        spec.truncation_policy,
                    ))
                {
                    return ranker.finish();
                }
            }
        }
        ranker.finish()
    }

    fn project_member_bricks_onto_construct(
        self,
        ordered: &[ResolvedDomainRecord],
        construct_residues: &[Residue],
        truncation_policy: TruncationEvalPolicy,
    ) -> PdomProjectionResult {
        let mut member_spans: Vec<LabeledDomainSpan> = Vec::with_capacity(ordered.len());
        let mut truncated_domain: Option<PdomDomainTruncation> = None;
        let mut truncated_locus: Option<ConstructSpan1> = None;
        let mut has_canonical_bounds = false;
        let mut overlap_stats = PdomCandidateOverlapStats::new();
        let mut search_offset = 0usize;
        for rec in ordered {
            if search_offset >= construct_residues.len() {
                break;
            }
            let Some(sid) = rec.seq_id else {
                continue;
            };
            let Some(target_reader) = rec.source.reader(self) else {
                continue;
            };
            let Ok(member_seq) = target_reader.decode_sequence(sid) else {
                continue;
            };
            let proj = project_member_domain_onto_construct_tail(
                &member_seq,
                &construct_residues[search_offset..],
                search_offset,
                rec.canonical_len_bounds,
                rec.family_name.as_deref(),
                truncation_policy,
            );
            has_canonical_bounds |= proj.has_canonical_bounds;
            if let Some(ref incoming) = proj.truncated_domain {
                update_worst_truncation(
                    &mut truncated_domain,
                    Some(&mut truncated_locus),
                    incoming,
                    proj.mapped_locus,
                );
            }
            if proj.overlapped {
                overlap_stats.record_overlap(
                    proj.mapped,
                    proj.exact,
                    proj.canon_len,
                    rec.canonical_len_bounds,
                );
            }
            if let Some(span) = proj.span {
                let end1 = span.end_1based();
                member_spans.push(LabeledDomainSpan {
                    span,
                    family_name: rec.family_name.clone(),
                    canonical_len_bounds: rec.canonical_len_bounds,
                });
                search_offset = usize::from(end1);
            }
        }
        let (parent_meets_full_length_floor, exact_id_bp, min_parent_canon_len_bp) =
            overlap_stats.finalize();
        PdomProjectionResult {
            spans: member_spans,
            truncated_domain,
            truncated_locus,
            has_canonical_bounds,
            parent_meets_full_length_floor,
            exact_id_bp,
            min_parent_canon_len_bp,
            uniprot_tier: UniProtAccessionTier::Other,
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct VaultAnnotationLookupSpec<'a> {
    pub(crate) chain: &'a ParsedFastaChain,
    pub(crate) top_hit: Option<&'a TransitiveClusterHit>,
    pub(crate) cluster_pin: crate::ClusterPin,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(crate) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(crate) header_agnostic: bool,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_annotation_member_sid(
        self,
        spec: &VaultAnnotationLookupSpec<'_>,
        hit: &TransitiveClusterHit,
    ) -> Option<SeqId> {
        let index_view = self.reader().index_view();
        let meta = self.reader().metadata();
        let sid_allowed = |sid: SeqId| spec.filtered_seqs.is_none_or(|bm| bm.contains(sid.get()));
        spec.seeded_unique_member_sid
            .filter(|&sid| {
                sid_allowed(sid) && index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id)
            })
            .or_else(|| {
                spec.exact_member_anchor.and_then(|anchor| {
                    let in_cluster =
                        index_view.cluster_id_for_seq(anchor.seq_id) == Some(hit.cluster_id);
                    let guarded_wt = anchor.scope
                        == crate::ExactAnchorClusterScope::CrossClusterFragmentGuarded
                        && !spec.cluster_pin.is_user_explicit();
                    (sid_allowed(anchor.seq_id) && (in_cluster || guarded_wt))
                        .then_some(anchor.seq_id)
                })
            })
            .or_else(|| {
                (!spec.header_agnostic)
                    .then(|| lookup_header_accession_seq_id(meta, &spec.chain.header))
                    .flatten()
                    .filter(|&sid| {
                        sid_allowed(sid)
                            && index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id)
                    })
            })
            .or_else(|| sid_allowed(hit.centroid_seq_id).then_some(hit.centroid_seq_id))
            .or_else(|| {
                let bm = spec.filtered_seqs?;
                let meta = index_view.cluster_meta(hit.cluster_id)?;
                bm.range(meta.seq_id_range()).next().and_then(SeqId::new)
            })
    }

    pub(crate) fn resolve_chain_vault_annotations(
        self,
        spec: &VaultAnnotationLookupSpec<'_>,
        cofactor_hints: &mut Vec<String>,
    ) -> ChainVaultAnnotations {
        let chain = spec.chain;
        let top_hit = spec.top_hit;
        let forced_cid = spec.cluster_pin.cluster_id();
        let seeded_unique_member_sid = spec.seeded_unique_member_sid;
        let exact_member_anchor = spec.exact_member_anchor;
        let header_agnostic = spec.header_agnostic;
        let meta = self.reader().metadata();
        let mut matched_accession = None;
        let mut matched_seq_id = None;
        let mut cluster_id = None;
        let mut family_name = None;
        let mut compartment_hints = Vec::new();
        if !header_agnostic {
            extract_chain_header_annotations(chain, &mut compartment_hints, cofactor_hints);
        }

        // P1-6: Minimum alignment acceptance gate before committing unanchored vault cluster/family
        // annotations, preventing 3-col 10%-id bogus matches (e.g., `ACDEFGHIKLMNPQRSTVWY * 2`)
        // from stamping a `cluster_id` / `matched_accession`.
        let top_hit_accepted = top_hit.filter(|hit| {
            let is_anchored = forced_cid.is_some()
                || exact_member_anchor.is_some()
                || seeded_unique_member_sid.is_some();
            if is_anchored {
                return true;
            }
            let aligned_cols = usize::from(hit.query_span.len_u16());
            let q_len = chain.residues.len().max(1);
            let cov_pct = aligned_cols.saturating_mul(100) / q_len;
            aligned_cols >= 15 && hit.pct_id_to_query >= 20 && cov_pct >= 20
        });

        if let Some(hit) = top_hit_accepted {
            cluster_id = Some(hit.cluster_id.get());
            family_name = self
                .reader()
                .family_for_cluster(hit.cluster_id)
                .map(|(_, name)| name.into_owned());
            if let Some(member_sid) = self.resolve_annotation_member_sid(spec, hit) {
                matched_seq_id = Some(member_sid.get());
                populate_member_vault_annotations(
                    meta,
                    member_sid,
                    &mut matched_accession,
                    &mut compartment_hints,
                    cofactor_hints,
                );
            }
            if compartment_hints.is_empty()
                && hit.pct_id_to_query >= 40
                && let Some((consensus, _agreement_pct, _annotated_count)) =
                    self.cluster_compartment_consensus(hit.cluster_id)
            {
                compartment_hints.push(consensus.as_hint_str().to_owned());
            }
        } else {
            if let Some(cid) = forced_cid {
                cluster_id = Some(cid.get());
                family_name = self
                    .reader()
                    .family_for_cluster(cid)
                    .map(|(_, name)| name.into_owned());
            }
            if let Some(sid) = seeded_unique_member_sid {
                matched_seq_id = Some(sid.get());
                populate_member_vault_annotations(
                    meta,
                    sid,
                    &mut matched_accession,
                    &mut compartment_hints,
                    cofactor_hints,
                );
            }
        }
        ChainVaultAnnotations {
            matched_accession,
            matched_seq_id,
            cluster_id,
            family_name,
            compartment_hints,
        }
    }

    /// Computes `(homolog_count, neff)` strictly over the single evaluated clade or synthesized
    /// MSA sequence set that produced `neff` (`INV-W3C-HOMOLOG-NEFF-PARITY-1`), never summing
    /// unrelated supplemental `cluster_hits` into `homolog_count`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "homolog_count upper bound is clamped to (1 << 24) = 16_777_216, the exact IEEE-754 binary32 integer mantissa ceiling"
    )]
    pub(crate) fn compute_chain_homolog_count_and_neff(
        self,
        bundle_opt: Option<&SynthesizedMsaBundle>,
        primary_cid: Option<ClusterId>,
        primary_clade_neff: Option<f32>,
        primary_clade_total_seqs: Option<usize>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (usize, f32) {
        if let Some(b) = bundle_opt {
            let count = b.member_slab.len();
            if let Some(n) = primary_clade_neff.filter(|v| v.is_finite()) {
                let raw = n.max(1.0);
                return (count, (raw * 10.0).round() / 10.0);
            }
            if b.matched_clusters.is_empty() {
                return (count, 1.0);
            }
            let best_neff = b
                .matched_clusters
                .first()
                .and_then(|hit| {
                    self.reader()
                        .compute_filtered_column_profile(hit.cluster_id, candidate_seqs)
                        .ok()
                        .map(|c| c.neff)
                })
                .unwrap_or(1.0)
                .max(1.0);
            return (count, (best_neff * 10.0).round() / 10.0);
        }
        let count = if let Some(total) = primary_clade_total_seqs {
            total
        } else if let Some(cid) = primary_cid {
            self.reader()
                .cluster_meta(cid)
                .map_or(1, |m| m.member_count as usize)
        } else {
            return (0, 1.0);
        };
        let raw_neff = primary_clade_neff
            .filter(|v| v.is_finite())
            .or_else(|| {
                primary_cid.and_then(|cid| {
                    self.reader()
                        .compute_filtered_column_profile(cid, candidate_seqs)
                        .ok()
                        .map(|c| c.neff)
                })
            })
            .unwrap_or(1.0);
        let upper = (count.min(1 << 24) as f32).max(1.0);
        let clamped = raw_neff.clamp(1.0, upper);
        (count, (clamped * 10.0).round() / 10.0)
    }
}

/// Closed 1-byte origin classifier for [`pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk`]
/// entries (`size_of::<Option<Self>>() == 1`), separating native inter-domain hydrophobic hinges
/// (`Info`) from engineered synthetic hydrophobic linkers (`Warning`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HydrophobicLinkerOrigin {
    NaturalDomainGap = 1,
    EngineeredSynthetic = 2,
}

const _: () = assert!(core::mem::size_of::<HydrophobicLinkerOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HydrophobicLinkerOrigin>>() == 1);

/// Classifies a `HydrophobicCollapseRisk` inter-domain linker as either an engineered synthetic
/// spacer or a native domain-gap hydrophobic hinge.
#[must_use]
pub(crate) fn classify_hydrophobic_linker_origin(
    domains: &[crate::dto::ConstructDomainSpanDto],
    lnk: &pvault_core::biophysics::InterDomainLinkerAuditDto,
) -> HydrophobicLinkerOrigin {
    let has_synthetic_spacer_motif = lnk.sequence.contains("GGGGS")
        || lnk.sequence.contains("EAAAK")
        || lnk.sequence.contains("GSAGSA");
    if has_synthetic_spacer_motif || domains.len() < 2 {
        return HydrophobicLinkerOrigin::EngineeredSynthetic;
    }
    let mut intervals: Vec<(u16, u16)> = domains
        .iter()
        .map(|d| (d.span.start_1based(), d.span.end_1based()))
        .collect();
    intervals.sort_unstable();
    let mut merged: Vec<(u16, u16)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    let in_natural_domain_gap = merged.windows(2).any(|w| {
        let gap_start = w[0].1.saturating_add(1);
        let gap_end = w[1].0.saturating_sub(1);
        let exact_gap = gap_start <= gap_end
            && lnk.span.start_1based() >= gap_start
            && lnk.span.end_1based() <= gap_end;
        let dssp_tightened_gap = lnk.span.start_1based() > w[0].0
            && lnk.span.end_1based() < w[1].1
            && lnk.span.start_1based() <= w[1].0
            && lnk.span.end_1based() >= w[0].1;
        exact_gap || dssp_tightened_gap
    });
    if in_natural_domain_gap {
        HydrophobicLinkerOrigin::NaturalDomainGap
    } else {
        HydrophobicLinkerOrigin::EngineeredSynthetic
    }
}

/// Closed 1-byte severity authority for protease-bearing inter-domain linkers (`AUDIT-KI-04`
/// Part 1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum ProteaseLinkerOrigin {
    NaturalSingleTemplate = 1,
    EngineeredOrCompositeChimera = 2,
}

const _: () = assert!(core::mem::size_of::<ProteaseLinkerOrigin>() == 1);

impl ProteaseLinkerOrigin {
    #[inline]
    #[must_use]
    pub(crate) fn classify(
        linker_class: pvault_core::biophysics::LinkerClass,
        protease_liability: &str,
    ) -> Self {
        use pvault_core::biophysics::LinkerClass;

        match linker_class {
            LinkerClass::NaturalInterdomain => {
                if protease_liability == crate::chain_eval::COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL
                {
                    Self::EngineeredOrCompositeChimera
                } else {
                    Self::NaturalSingleTemplate
                }
            }
            LinkerClass::FlexibleGs
            | LinkerClass::RigidHelicalEaaak
            | LinkerClass::RigidProlinePapap
            | LinkerClass::HydrophobicCollapseRisk => Self::EngineeredOrCompositeChimera,
        }
    }
}

#[cfg(test)]
mod pdom_truncation_tests {
    use super::*;

    #[test]
    fn inv2_pdom_truncation_monotonic_and_construct_overlap_precondition() {
        let bounds = Some((150u16, 162u16));

        // 1. Excised sibling domain (mapped == 0) MUST leave has_canonical_bounds == false and no truncation
        let (has_b0, tr0) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 0,
            canon_len: 160,
            exact: 0,
            conserved: 0,
            canonical_len_bounds: bounds,
            family_name: Some("PF00959"),
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
        assert!(!has_b0 && tr0.is_none());

        // 2. Intact natural short WT member (canon_len = 140 < p10 = 150, mapped = 140, missing = 0) -> 0% FPR!
        let (has_b_wt, tr_wt) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 140,
            canon_len: 140,
            exact: 140,
            conserved: 140,
            canonical_len_bounds: bounds,
            family_name: Some("PF00959"),
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
        assert!(has_b_wt && tr_wt.is_none());

        // 3. Monotonic chop on T4L-like domain (canon_len = 160, p10 = 150, p50 = 162):
        //    mapped = 115 (missing = 45 >= 15, mapped < 150) -> TruncatedPdom
        let (has_b_chop, tr_chop) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 115,
            canon_len: 160,
            exact: 115,
            conserved: 115,
            canonical_len_bounds: bounds,
            family_name: Some("PF00959"),
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
        assert!(has_b_chop);
        let tr = tr_chop.expect("truncated");
        assert_eq!(
            (tr.mapped_aa, tr.family_p10_aa, tr.family_p50_aa),
            (115, 150, 162)
        );

        // 4. Deeper chop (mapped = 80) is strictly worse than shallower chop (mapped = 115)
        let (_, tr_deep) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 80,
            canon_len: 160,
            exact: 80,
            conserved: 80,
            canonical_len_bounds: bounds,
            family_name: Some("PF00959"),
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
        let tr_deep = tr_deep.expect("deep truncated");
        assert!(tr_deep.is_worse_than(&tr));
        assert!(!tr.is_worse_than(&tr_deep));

        // 5. Windowed sub-slice veto (`WindowedSubSliceVeto`) NEVER emits truncation
        let (has_b_win, tr_win) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 80,
            canon_len: 160,
            exact: 80,
            conserved: 80,
            canonical_len_bounds: bounds,
            family_name: Some("PF00959"),
            truncation_policy: TruncationEvalPolicy::WindowedSubSliceVeto,
        });
        assert!(!has_b_win && tr_win.is_none());
    }

    #[test]
    fn inv2_pdom_truncation_deflated_p10_and_viral_fusion_guard() {
        // TrEMBL-fragment-deflated p10 (CAH2-like p10=112, p50=235): half-domain chop (120/249)
        // and Nchop50 (209/249) at high identity MUST trigger, while low-identity twilight-zone
        // alignment (2SRC SH3 vs FGR_FSVGR Actin: exact=8/37 = 21%) MUST NOT trigger.
        let cah2_bounds = Some((112u16, 235u16));
        let (has_cah2_half, tr_cah2_half) =
            evaluate_pdom_record_truncation(&PdomTruncationSample {
                mapped: 120,
                canon_len: 249,
                exact: 120,
                conserved: 120,
                canonical_len_bounds: cah2_bounds,
                family_name: Some("PF00194"),
                truncation_policy: TruncationEvalPolicy::FullConstruct,
            });
        assert!(has_cah2_half && tr_cah2_half.is_some());

        let (_, tr_cah2_chop50) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 209,
            canon_len: 249,
            exact: 209,
            conserved: 209,
            canonical_len_bounds: cah2_bounds,
            family_name: Some("PF00194"),
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
        assert!(tr_cah2_chop50.is_some());

        let (has_twilight, tr_twilight) = evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 37,
            canon_len: 141,
            exact: 8,
            conserved: 20,
            canonical_len_bounds: Some((132u16, 354u16)),
            family_name: Some("PF00022"),
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
        assert!(!has_twilight && tr_twilight.is_none());

        // 7. Viral-fusion partial-domain overlap below 20% of canonical family p50
        //    (2SRC_A SH3-SH2 linker tail overlapping 37 aa of FGR_FSVGR's 141-aa Actin fragment
        //    where PF00022 p50 = 354 -> 37/354 = 10.5% < 20%) MUST NOT falsely flag truncation.
        let (has_fusion_tail, tr_fusion_tail) =
            evaluate_pdom_record_truncation(&PdomTruncationSample {
                mapped: 37,
                canon_len: 141,
                exact: 18,
                conserved: 25,
                canonical_len_bounds: Some((132u16, 354u16)),
                family_name: Some("PF00022"),
                truncation_policy: TruncationEvalPolicy::FullConstruct,
            });
        assert!(!has_fusion_tail && tr_fusion_tail.is_none());
    }

    fn mk_span(s: u16, e: u16, fam: &str, bounds: Option<(u16, u16)>) -> LabeledDomainSpan {
        LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(s, e).expect("valid span"),
            family_name: Some(fam.to_owned()),
            canonical_len_bounds: bounds,
        }
    }

    fn mk_trunc(mapped: u16, canon: u16, p10: u16, p50: u16, fam: &str) -> PdomDomainTruncation {
        PdomDomainTruncation {
            mapped_aa: mapped,
            canon_len_aa: canon,
            family_p10_aa: p10,
            family_p50_aa: p50,
            family_label: Some(fam.to_owned()),
        }
    }

    #[test]
    fn inv1_pdom_ranker_hba_full_sibling_beats_partial_fragment_both_orders() {
        let partial = PdomProjectionResult {
            spans: vec![mk_span(27, 102, "PF00042", Some((105, 111)))],
            truncated_domain: Some(mk_trunc(76, 111, 105, 111, "PF00042")),
            truncated_locus: ConstructSpan1::from_raw_1based(27, 102),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: false,
            exact_id_bp: 9_800,
            min_parent_canon_len_bp: 6_846,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        let full = PdomProjectionResult {
            spans: vec![mk_span(27, 137, "PF00042", Some((105, 111)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_900,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        for pair in [
            [(partial.clone(), "A0A1234567"), (full.clone(), "P69905")],
            [(full.clone(), "P69905"), (partial.clone(), "A0A1234567")],
        ] {
            let mut r = PdomBatchRanker::default();
            for (cand, stem) in pair {
                r.push(cand, Some(stem));
            }
            let win = r.finish();
            assert_eq!(win.spans.len(), 1);
            assert_eq!(
                (
                    win.spans[0].span.start_1based(),
                    win.spans[0].span.end_1based()
                ),
                (27, 137)
            );
            assert!(
                win.truncated_domain.is_none(),
                "losing fragment must not pollute full winner"
            );
        }
    }

    #[test]
    fn inv1_pdom_ranker_preserves_below_median_wt_and_trembl_high_id_wt() {
        // 1. Intact below-median T4L WT (P00720, 160 aa < p50 162, floor 129, 100% id) vs longer sibling
        let t4l_wt = PdomProjectionResult {
            spans: vec![mk_span(1, 160, "PF00959", Some((121, 162)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 9_876,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let longer_sib = PdomProjectionResult {
            spans: vec![mk_span(1, 160, "PF00959", Some((121, 162)))],
            truncated_domain: Some(mk_trunc(160, 178, 121, 162, "PF00959")),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 160),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 8_800,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r1 = PdomBatchRanker::default();
        r1.push(longer_sib, Some("P00721"));
        r1.push(t4l_wt, Some("P00720"));
        assert!(r1.finish().truncated_domain.is_none());

        // 2. Intact 100%-id 10-char TrEMBL WT (160 < p50 175) vs divergent 86%-id longer 6-char Swiss-Prot
        let trembl_wt = PdomProjectionResult {
            spans: vec![mk_span(1, 160, "PF09999", Some((120, 175)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 9_142,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        let div_sp = PdomProjectionResult {
            spans: vec![mk_span(1, 160, "PF09999", Some((120, 175)))],
            truncated_domain: Some(mk_trunc(160, 185, 120, 175, "PF09999")),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 160),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 8_600,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r2 = PdomBatchRanker::default();
        r2.push(div_sp, Some("P12345"));
        r2.push(trembl_wt, Some("A0A9999999"));
        assert!(
            r2.finish().truncated_domain.is_none(),
            "divergent 86%-id Swiss-Prot sibling must never override 100%-id TrEMBL WT"
        );
    }

    #[test]
    fn inv1_pdom_ranker_strict_monotonicity_across_moderate_and_severe_70pct_chops() {
        // 1. Moderate chop (CAH2 Nchop50: mapped 210, p50 235): exact parent P00918 (100% id, trunc)
        //    vs lower-identity shorter 6-char sibling (92% id, canon_len 220, missing 10 < 15 -> no trunc).
        let exact_parent = PdomProjectionResult {
            spans: vec![mk_span(1, 210, "PF00194", Some((112, 235)))],
            truncated_domain: Some(mk_trunc(210, 257, 112, 235, "PF00194")),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 210),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let shorter_div_sp = PdomProjectionResult {
            spans: vec![mk_span(1, 210, "PF00194", Some((112, 235)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_200,
            min_parent_canon_len_bp: 9_361,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r_mod = PdomBatchRanker::default();
        r_mod.push(shorter_div_sp, Some("P00919"));
        r_mod.push(exact_parent, Some("P00918"));
        assert!(r_mod.finish().truncated_domain.is_some());

        // 2. Severe <70% cliff (GFP_N70: mapped 157 < floor 168): 0-span P42212 vs >=80%*p50 TrEMBL ORF
        let gfp_zero_span = PdomProjectionResult {
            spans: Vec::new(),
            truncated_domain: Some(mk_trunc(157, 227, 78, 211, "PF01353")),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 157),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let gfp_orf_sib = PdomProjectionResult {
            spans: vec![mk_span(1, 157, "PF01353", Some((78, 211)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_800,
            min_parent_canon_len_bp: 8_009,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        let mut r_sev = PdomBatchRanker::default();
        r_sev.push(gfp_orf_sib, Some("A0A0000001"));
        r_sev.push(gfp_zero_span, Some("P42212"));
        assert!(r_sev.finish().truncated_domain.is_some());

        // 3. Case B.3 same-tier 0-span parent override when mapped >= floor (canon_len > (0.80/0.70)*p50)
        //    e.g. p50=200, floor=160, true parent canon_len=250 (mapped=170 < 70%*250=175 -> 0 spans, 100% id)
        //    vs same-tier shorter sibling canon_len=180 (mapped=170, missing=10<15, 96% id).
        let true_0span = PdomProjectionResult {
            spans: Vec::new(),
            truncated_domain: Some(mk_trunc(170, 250, 140, 200, "PF08888")),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 170),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let same_tier_sib = PdomProjectionResult {
            spans: vec![mk_span(1, 170, "PF08888", Some((140, 200)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_600,
            min_parent_canon_len_bp: 9_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r_b3 = PdomBatchRanker::default();
        r_b3.push(same_tier_sib, Some("P88889"));
        r_b3.push(true_0span, Some("P88888"));
        assert!(
            r_b3.finish().truncated_domain.is_some(),
            "Case B.3 same-tier 0-span parent with higher exact_id_bp must preserve TruncatedPdom"
        );
    }

    #[test]
    fn inv1_pdom_ranker_disjoint_multidomain_and_unbounded_case_c() {
        // Case B disjoint multi-domain locus preservation + Case C unbounded winner preservation
        let dom1_only = PdomProjectionResult {
            spans: vec![mk_span(1, 100, "PF00001", Some((80, 100)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_900,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let two_dom_chop = PdomProjectionResult {
            spans: vec![mk_span(1, 100, "PF00001", Some((80, 100)))],
            truncated_domain: Some(mk_trunc(50, 120, 90, 110, "PF00002")),
            truncated_locus: ConstructSpan1::from_raw_1based(110, 159),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_900,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r_multi = PdomBatchRanker::default();
        r_multi.push(dom1_only, Some("P11111"));
        r_multi.push(two_dom_chop, Some("P11112"));
        let res_multi = r_multi.finish();
        assert!(
            res_multi.truncated_domain.is_some(),
            "1-domain winner must retain disjoint Domain 2 severe chop"
        );

        let unbounded_win = PdomProjectionResult {
            spans: vec![mk_span(1, 100, "PF07777", None)],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: false,
            parent_meets_full_length_floor: false,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 0,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let bounded_0span = PdomProjectionResult {
            spans: Vec::new(),
            truncated_domain: Some(mk_trunc(100, 200, 150, 180, "PF07777")),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 100),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 10_000,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r_unb = PdomBatchRanker::default();
        r_unb.push(unbounded_win, Some("P77777"));
        r_unb.push(bounded_0span, Some("P77778"));
        assert!(
            r_unb.finish().truncated_domain.is_some(),
            "Case C unbounded winner must preserve overlapping full-length TruncatedPdom"
        );
    }

    #[test]
    fn inv1_pdom_ranker_strict_permutation_invariance_with_two_high_cov_swissprot() {
        let sp_a = PdomProjectionResult {
            spans: vec![mk_span(1, 125, "PF00042", Some((105, 111)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_900,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let sp_b = PdomProjectionResult {
            spans: vec![mk_span(1, 132, "PF00042", Some((105, 111)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 9_900,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Classic6Char,
        };
        let mut r_ab = PdomBatchRanker::default();
        r_ab.push(sp_a.clone(), Some("P69905"));
        r_ab.push(sp_b.clone(), Some("P69906"));
        let mut r_ba = PdomBatchRanker::default();
        r_ba.push(sp_b, Some("P69906"));
        r_ba.push(sp_a, Some("P69905"));
        assert_eq!(r_ab.finish().spans[0].span, r_ba.finish().spans[0].span);
    }

    #[test]
    fn inv1_pdom_ranker_exact_parent_pf01547_beats_wider_divergent_clan_homolog() {
        // M+MBP[26:] (P0AEX9): closer 63%-id homolog A0A5F0K7H3 (PF01547, 279 aa) must beat a
        // distant 36%-id clan-cousin homolog A0A0K2SJ43 (PF13416, 328 aa) in both insertion orders.
        let mbp_pf01547 = PdomProjectionResult {
            spans: vec![mk_span(13, 291, "PF01547", Some((240, 295)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 6_300,
            min_parent_canon_len_bp: 9_457,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        let distant_pf13416 = PdomProjectionResult {
            spans: vec![mk_span(23, 350, "PF13416", Some((260, 320)))],
            truncated_domain: None,
            truncated_locus: None,
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 3_600,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        for pair in [
            [
                (distant_pf13416.clone(), "A0A0K2SJ43"),
                (mbp_pf01547.clone(), "A0A5F0K7H3"),
            ],
            [
                (mbp_pf01547.clone(), "A0A5F0K7H3"),
                (distant_pf13416.clone(), "A0A0K2SJ43"),
            ],
        ] {
            let mut r = PdomBatchRanker::default();
            for (cand, stem) in pair {
                r.push(cand, Some(stem));
            }
            let win = r.finish();
            assert_eq!(win.spans.len(), 1);
            assert_eq!(win.spans[0].family_name.as_deref(), Some("PF01547"));
        }
    }

    #[test]
    fn ig_pfam_multi_delimiter_tokenization_and_negative_controls() {
        for c1_lbl in [
            "C1-set (Immunoglobulin C1-set domain)",
            "PF07654, C1-set",
            "PF07654.22 (C1-set) [DOMAK]",
            "Immunoglobulin C1-set",
        ] {
            assert!(
                is_ig_c1_set_pfam_family_name(c1_lbl),
                "expected C1-set match: {c1_lbl}"
            );
            assert!(is_ig_v_or_c1_pfam_family_name(c1_lbl));
            assert!(is_ig_pfam_family_name(c1_lbl));
            assert!(crate::chain_eval::is_ig_c1_set_domain_label(c1_lbl));
        }
        for v_lbl in [
            "V-set (Immunoglobulin domain)",
            "PF07686.20; V-set",
            "Immunoglobulin V-set",
        ] {
            assert!(
                is_ig_v_set_pfam_family_name(v_lbl),
                "expected V-set match: {v_lbl}"
            );
            assert!(is_ig_v_or_c1_pfam_family_name(v_lbl));
            assert!(is_ig_pfam_family_name(v_lbl));
            assert!(!is_ig_c1_set_pfam_family_name(v_lbl));
        }
        assert!(is_ig_pfam_family_name("PF00047.25 (ig)"));
        for neg in [
            "PF00106",
            "FabI",
            "adh_short",
            "PF00959 (Phage_lysozyme)",
            "MY_V-SET_FAKE",
            "AC1-SET",
        ] {
            assert!(!is_ig_pfam_family_name(neg), "false positive on {neg}");
            assert!(!is_ig_v_set_pfam_family_name(neg), "false V-set on {neg}");
            assert!(!is_ig_c1_set_pfam_family_name(neg), "false C1-set on {neg}");
        }
    }

    #[test]
    fn pdom_batch_ranker_merge_two_and_case_b_c_truncation_parity() {
        let mk_trunc = |mapped: u16, p10: u16, p50: u16| PdomDomainTruncation {
            mapped_aa: mapped,
            canon_len_aa: p50,
            family_p10_aa: p10,
            family_p50_aa: p50,
            family_label: Some("PF00069".to_owned()),
        };
        let cand_a = PdomProjectionResult {
            spans: Vec::new(),
            truncated_domain: Some(mk_trunc(80, 150, 200)),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 80),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 5_000,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        let cand_b = PdomProjectionResult {
            spans: Vec::new(),
            truncated_domain: Some(mk_trunc(40, 150, 200)),
            truncated_locus: ConstructSpan1::from_raw_1based(1, 40),
            has_canonical_bounds: true,
            parent_meets_full_length_floor: true,
            exact_id_bp: 8_000,
            min_parent_canon_len_bp: 10_000,
            uniprot_tier: UniProtAccessionTier::Canonical10Char,
        };
        let merged = PdomBatchRanker::merge_two(cand_a, cand_b);
        assert!(merged.spans.is_empty());
        assert!(merged.has_canonical_bounds);
        // Case B: best identity candidate wins (exact_id_bp 8_000, mapped 40)
        assert_eq!(
            merged.truncated_domain.as_ref().map(|t| t.mapped_aa),
            Some(40)
        );
    }

    #[test]
    fn imgt_v_domain_triad_coords_match_span_and_summary() {
        let vh = crate::tests::fixtures::parse_res(concat!(
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
            "LQMNSLRAEDTAVYYCSRWGGDGFYANDTWGQGTLVTVSS"
        ));
        let coords = scan_imgt_v_domain_triad_coords(&vh);
        assert_eq!(coords.len(), 1);
        let span = coords[0].construct_span().expect("valid span");
        assert_eq!(vh[coords[0].c1], Residue::C);
        assert_eq!(vh[coords[0].w], Residue::W);
        assert_eq!(vh[coords[0].y + 2], Residue::C);
        assert_eq!(usize::from(span.start_1based()), coords[0].c1 + 1);
        assert_eq!(usize::from(span.end_1based()), coords[0].y + 3);
        let summary = scan_imgt_v_domain_triads(&vh);
        assert_eq!(summary.count, 1);
        assert!(summary.has_heavy_fr2());
        assert!(scan_imgt_v_domain_triad_coords(&[Residue::A; 120]).is_empty());
    }
}
