//! First-Principles `tax.pvtax` Clade-Purity & Transgenic / Expression-Vector Outlier Filter
//! (`pvault_query::colabfold::multimer::clade_purity`, `RM-130` Part 2 / `P1-9`).
//!
//! Rejects synthetic/expression-vector taxa (`TaxId(32630)`, `TaxId(32644)`, and the entire
//! `TaxId(28384)` `"other sequences"` subtree via $O(1)$ Euler-tour containment) alongside
//! isolated cross-clade transgenic/vector outliers using purely empirical per-chain clade-mass
//! statistics (`ChainTaxonCladeProfile`) and bounded cross-chain phylogenetic discordance
//! (`CrossChainDiscordanceMatrix`), with zero hardcoded species exceptions.

use super::super::MAX_PAIRING_CHAINS;
use pvault_core::types::TaxId;
use pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE;
use pvault_storage::taxonomy::{EulerInterval, TaxPvtaxView, TaxRankKind};

/// NCBI `TaxId` for `"other sequences"` (artificial constructs, cloning/expression vectors,
/// plasmids, and synthetic sequences; `20,427` nodes in NCBI `2026_01`).
pub const TAX_ID_OTHER_SEQUENCES_ROOT: u32 = 28_384;

/// NCBI `TaxId` for `"synthetic construct"`.
pub const TAX_ID_SYNTHETIC_CONSTRUCT: u32 = 32_630;

/// NCBI `TaxId` for `"unidentified"`.
pub const TAX_ID_UNIDENTIFIED: u32 = 32_644;

/// NCBI `TaxId` for `"Eukaryota"` (subdivided by Eukaryotic `Phylum` to separate cross-phylum
/// transgenic contamination within `Metazoa` while grouping prokaryotes/viruses at domain rank).
const TAX_ID_EUKARYOTA: u32 = 2_759;

/// Minimum distinct non-synthetic sub-order taxonomic units (`N_c`) required on a chain before
/// clade-mass outlier rejection activates.
pub const MIN_CLADE_PROFILE_SPECIES: u32 = 10;

/// Maximum distinct taxon count (`n_sub(k)`) in a foreign clade for single-chain Layer 1
/// deep-tail rejection (preserving genuine `>= 3`-species clades on single chains).
pub const MAX_ISOLATED_OUTLIER_CLADE_SPECIES: u32 = 2;

/// Finite absolute species-count ceiling for Layer 2 cross-chain phylogenetic discordance,
/// rejecting multi-host laboratory transgenic/vector sets while protecting genuine multi-dozen
/// Eukaryotic radiations inside Bacterial-dominated superfamilies under sampling skew.
pub const MAX_DISCORDANT_OUTLIER_CLADE_SPECIES: u32 = 16;

/// Exact integer denominator for `p_c(k) < 0.02` (`50 * n_sub(k) < N_c`).
pub const OUTLIER_CLADE_FRACTION_INV: u64 = 50;

/// Exact integer ratio (`9/10 = 0.90`) for Layer 1 mono-clade dominance in medium clusters
/// (`10 <= N_c <= 50`).
const MONO_CLADE_DOMINANCE_NUM: u64 = 9;
const MONO_CLADE_DOMINANCE_DEN: u64 = 10;

/// Maximum ancestor climb depth in `tax.pvtax` (NCBI `2026_01` lineages reach ~45 hops).
const MAX_TAX_ANCESTOR_HOPS: usize = 64;

/// Upper bound on cached Eukaryotic `Phylum` Euler intervals (`79` exist in NCBI `2026_01`).
const MAX_CACHED_EUK_PHYLA: usize = 128;

/// Upper bound on cached non-Eukaryotic superkingdom/domain Euler intervals (`Bacteria`,
/// `Archaea`, `Viruses`, etc.).
const MAX_CACHED_DOMAIN_EULERS: usize = 8;

/// Closed domain ADT classifying a candidate organism's taxonomic clade support relative to a
/// protein chain's homologous cluster distribution (`RM-130` / `P1-9`).
///
/// Non-zero `u8` discriminants (`1..=4`) provide a niche for `Option<TaxonCladeSupport>`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TaxonCladeSupport {
    /// Taxon belongs to a well-supported clade (or an ancestral/descendant clade of the dominant
    /// clade, or the chain lacks sufficient taxonomic depth) and is not synthetic/vector.
    CongruentClade = 1,
    /// Taxon belongs to a foreign Euler-disjoint clade classified as an isolated transgenic or
    /// expression-vector outlier relative to the chain's dominant native clade.
    IsolatedOutlierTaxon {
        dominant_clade_tax_id: TaxId,
        outlier_clade_fraction: f32,
    } = 2,
    /// Taxon is an NCBI synthetic construct (`32630`), unidentified (`32644`), or descendant of
    /// `"other sequences"` (`28384`).
    SyntheticOrVectorTaxon = 3,
    /// Companion `tax.pvtax` side-table is not attached; only scalar synthetic/unidentified
    /// guards (`32630`, `32644`, `28384`) were evaluated.
    TaxonomyUnavailable = 4,
}

const _: () = assert!(
    std::mem::size_of::<Option<TaxonCladeSupport>>() == std::mem::size_of::<TaxonCladeSupport>()
);

impl TaxonCladeSupport {
    /// Returns `true` iff this taxon is permitted for multimer pairing and backup-ortholog selection.
    #[inline]
    #[must_use]
    pub const fn is_permitted(self) -> bool {
        matches!(self, Self::CongruentClade | Self::TaxonomyUnavailable)
    }
}

/// Resolved major taxonomic division (`Phylum` for Eukaryota with `Kingdom`/`Domain` fallback;
/// `Superkingdom`/`Domain` for prokaryotes and viruses) paired with its cached `EulerInterval`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MajorCladeAnchor {
    pub tax_id: TaxId,
    pub euler: Option<EulerInterval>,
}

impl MajorCladeAnchor {
    /// Symmetric ancestor/descendant congruence: returns `true` iff `self` and `other` are the
    /// same clade or one lies inside the other's Euler-tour subtree.
    ///
    /// Used exclusively for `(candidate, dominant)` congruence and `(dominant_a, dominant_b)`
    /// disjointness tests so ancestral fallbacks (`Metazoa`, `Eukaryota`) never misclassify as
    /// foreign outliers inside their own descendant phyla.
    #[inline]
    #[must_use]
    pub const fn is_congruent_with(self, other: Self) -> bool {
        if self.tax_id.get() == other.tax_id.get() {
            return true;
        }
        match (self.euler, other.euler) {
            (Some(a), Some(b)) => a.contains(b.start) || b.contains(a.start),
            _ => false,
        }
    }

    /// Directional equal-or-descendant subtree containment: returns `true` iff `descendant` is
    /// equal to `self` or lies strictly inside `self`'s Euler-tour subtree.
    ///
    /// Preserves simplex mass conservation across disjoint phyla so basal `Eukaryota`/`Metazoa`
    /// fallback species never inflate unrelated foreign phyla.
    #[inline]
    #[must_use]
    pub const fn contains_or_equals(self, descendant: Self) -> bool {
        if self.tax_id.get() == descendant.tax_id.get() {
            return true;
        }
        match (self.euler, descendant.euler) {
            (Some(parent), Some(child)) => parent.contains(child.start),
            _ => false,
        }
    }
}

/// Scalar taxonomy-free synthetic/unidentified guard covering `TaxId(28384)`, `TaxId(32630)`, and
/// `TaxId(32644)`.
#[inline]
#[must_use]
pub const fn is_scalar_synthetic_or_unidentified_tax_id(raw_tax_id: u32) -> bool {
    matches!(
        raw_tax_id,
        TAX_ID_OTHER_SEQUENCES_ROOT | TAX_ID_SYNTHETIC_CONSTRUCT | TAX_ID_UNIDENTIFIED
    )
}

/// Returns `true` iff `tax_id` is a synthetic construct (`32630`), unidentified (`32644`),
/// `"other sequences"` root (`28384`), or any Euler-tour descendant of `28384` in `pvtax`.
#[inline]
#[must_use]
pub fn is_synthetic_or_vector_tax_id(pvtax: Option<&TaxPvtaxView>, tax_id: TaxId) -> bool {
    if is_scalar_synthetic_or_unidentified_tax_id(tax_id.get()) {
        return true;
    }
    let Some(tax) = pvtax else {
        return false;
    };
    if tax_id.get() >= SYNTHETIC_MNEMONIC_TAX_ID_BASE {
        return false;
    }
    let Some(other_root) = TaxId::new(TAX_ID_OTHER_SEQUENCES_ROOT) else {
        return false;
    };
    let Some(other_euler) = tax.euler_interval(other_root) else {
        return false;
    };
    tax.dfs_rank(tax_id)
        .is_some_and(|rank| other_euler.contains(rank))
}

/// Returns `true` iff `raw_tid` is a sub-order (`Family..=SpeciesSubgroup`) LCA node in `pvtax`.
#[inline]
#[must_use]
pub fn is_sub_order_lca_tax_id(pvtax: &TaxPvtaxView, raw_tid: TaxId) -> bool {
    if raw_tid.get() >= SYNTHETIC_MNEMONIC_TAX_ID_BASE {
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
                if node.parent_tax_id == Some(tid) {
                    return false;
                }
                cur = node.parent_tax_id;
            }
        }
    }
    false
}

/// Ephemeral per-call L1 cache hoisting `TaxId(28384)`'s Euler interval, non-Eukaryotic domain
/// Euler intervals, and discovered Eukaryotic `Phylum` Euler intervals across chains.
#[derive(Clone, Debug, Default)]
pub struct CladeProjectionCache {
    other_sequences_euler: Option<EulerInterval>,
    domain_eulers: Vec<(TaxId, Option<EulerInterval>)>,
    euk_phyla: Vec<(EulerInterval, TaxId)>,
}

impl CladeProjectionCache {
    /// Initializes a cache for `pvtax`, hoisting `TaxId(28384)`'s `EulerInterval` once in $O(1)$.
    #[must_use]
    pub fn new(pvtax: Option<&TaxPvtaxView>) -> Self {
        let other_sequences_euler = pvtax.and_then(|tax| {
            let root = TaxId::new(TAX_ID_OTHER_SEQUENCES_ROOT)?;
            tax.euler_interval(root)
        });
        Self {
            other_sequences_euler,
            domain_eulers: Vec::with_capacity(4),
            euk_phyla: Vec::with_capacity(16),
        }
    }

    /// Returns `true` iff `tax_id` is synthetic/unidentified or lies inside `TaxId(28384)`'s
    /// hoisted Euler-tour interval.
    #[inline]
    #[must_use]
    pub fn is_synthetic_or_vector(&self, pvtax: Option<&TaxPvtaxView>, tax_id: TaxId) -> bool {
        if is_scalar_synthetic_or_unidentified_tax_id(tax_id.get()) {
            return true;
        }
        let (Some(tax), Some(other_euler)) = (pvtax, self.other_sequences_euler) else {
            return false;
        };
        if tax_id.get() >= SYNTHETIC_MNEMONIC_TAX_ID_BASE {
            return false;
        }
        tax.dfs_rank(tax_id)
            .is_some_and(|rank| other_euler.contains(rank))
    }

    /// Admits a raw cluster member `TaxId` into a [`ChainTaxonCladeProfile`] using the canonical
    /// sub-order admission invariant shared by multimer pairing and backup ortholog selection:
    /// canonical `Species` (via `normalize_to_species`) plus `Family..=SpeciesSubgroup` LCAs,
    /// excluding synthetic/vector taxa and broad above-sub-order LCAs (`Metazoa`, `Eukaryota`,
    /// `Chordata`, `Bacteria`).
    #[inline]
    #[must_use]
    pub fn admit_sub_order_profile_taxon(
        &self,
        pvtax: &TaxPvtaxView,
        raw_tid: TaxId,
    ) -> Option<TaxId> {
        if raw_tid.get() >= SYNTHETIC_MNEMONIC_TAX_ID_BASE
            || self.is_synthetic_or_vector(Some(pvtax), raw_tid)
        {
            return None;
        }
        if let Some(sp_tid) = pvtax.normalize_to_species(raw_tid) {
            return (!self.is_synthetic_or_vector(Some(pvtax), sp_tid)).then_some(sp_tid);
        }
        is_sub_order_lca_tax_id(pvtax, raw_tid).then_some(raw_tid)
    }

    /// Projects `tax_id` onto its canonical [`MajorCladeAnchor`] (`Superkingdom`/`Domain` for
    /// non-Eukaryotes; `Phylum` with `Kingdom` -> `Superkingdom`/`Domain` fallback for Eukaryotes).
    #[must_use]
    pub fn resolve_major_clade(
        &mut self,
        pvtax: &TaxPvtaxView,
        tax_id: TaxId,
    ) -> Option<MajorCladeAnchor> {
        if tax_id.get() >= SYNTHETIC_MNEMONIC_TAX_ID_BASE {
            return None;
        }
        let dfs_rank = pvtax.dfs_rank(tax_id)?;
        let sk = pvtax.superkingdom_tax_id(tax_id);
        if let Some(sk_tid) = sk
            && sk_tid.get() != TAX_ID_EUKARYOTA
        {
            let euler = self.resolve_domain_euler(pvtax, sk_tid);
            return Some(MajorCladeAnchor {
                tax_id: sk_tid,
                euler,
            });
        }
        if sk.is_some_and(|s| s.get() == TAX_ID_EUKARYOTA) {
            for idx in 0..self.euk_phyla.len() {
                let (interval, phylum_tid) = self.euk_phyla[idx];
                if interval.contains(dfs_rank) {
                    if idx > 0 {
                        self.euk_phyla.swap(0, idx);
                    }
                    return Some(MajorCladeAnchor {
                        tax_id: phylum_tid,
                        euler: Some(interval),
                    });
                }
            }
        }
        self.walk_major_clade_ancestors(pvtax, tax_id, sk)
    }

    fn resolve_domain_euler(
        &mut self,
        pvtax: &TaxPvtaxView,
        sk_tid: TaxId,
    ) -> Option<EulerInterval> {
        for &(cached_tid, euler) in &self.domain_eulers {
            if cached_tid == sk_tid {
                return euler;
            }
        }
        let euler = pvtax.euler_interval(sk_tid);
        if self.domain_eulers.len() < MAX_CACHED_DOMAIN_EULERS {
            self.domain_eulers.push((sk_tid, euler));
        }
        euler
    }

    fn walk_major_clade_ancestors(
        &mut self,
        pvtax: &TaxPvtaxView,
        start_tid: TaxId,
        fallback_sk: Option<TaxId>,
    ) -> Option<MajorCladeAnchor> {
        let is_euk = fallback_sk.is_some_and(|s| s.get() == TAX_ID_EUKARYOTA);
        let mut fallback_kingdom: Option<MajorCladeAnchor> = None;
        let mut fallback_domain: Option<MajorCladeAnchor> = None;
        let mut cur = Some(start_tid);

        for _ in 0..MAX_TAX_ANCESTOR_HOPS {
            let Some(tid) = cur else {
                break;
            };
            let Some(node) = pvtax.resolve_tax_id(tid) else {
                break;
            };
            match node.rank {
                Some(TaxRankKind::Phylum) => {
                    if is_euk
                        && self.euk_phyla.len() < MAX_CACHED_EUK_PHYLA
                        && !self.euk_phyla.iter().any(|&(_, t)| t == node.tax_id)
                    {
                        self.euk_phyla.push((node.euler, node.tax_id));
                    }
                    return Some(MajorCladeAnchor {
                        tax_id: node.tax_id,
                        euler: Some(node.euler),
                    });
                }
                Some(TaxRankKind::Kingdom) if fallback_kingdom.is_none() => {
                    fallback_kingdom = Some(MajorCladeAnchor {
                        tax_id: node.tax_id,
                        euler: Some(node.euler),
                    });
                }
                Some(TaxRankKind::Superkingdom | TaxRankKind::Domain | TaxRankKind::Realm)
                    if fallback_domain.is_none() =>
                {
                    fallback_domain = Some(MajorCladeAnchor {
                        tax_id: node.tax_id,
                        euler: Some(node.euler),
                    });
                }
                _ => {}
            }
            if node.parent_tax_id == Some(tid) {
                break;
            }
            cur = node.parent_tax_id;
        }

        fallback_kingdom.or(fallback_domain).or_else(|| {
            let sk_tid = fallback_sk?;
            let euler = self.resolve_domain_euler(pvtax, sk_tid);
            Some(MajorCladeAnchor {
                tax_id: sk_tid,
                euler,
            })
        })
    }
}

/// Single major-clade entry inside [`ChainTaxonCladeProfile`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CladeCountEntry {
    pub anchor: MajorCladeAnchor,
    pub count: u32,
}

/// Empirical per-chain major-clade species distribution used for first-principles transgenic and
/// expression-vector outlier filtering (`RM-130` / `P1-9`).
#[derive(Clone, Debug, Default)]
pub struct ChainTaxonCladeProfile {
    available: bool,
    total_taxa: u32,
    dominant_clade: Option<MajorCladeAnchor>,
    dominant_clade_count: u32,
    clade_counts: Vec<CladeCountEntry>,
}

impl ChainTaxonCladeProfile {
    /// Returns a taxonomy-unavailable profile (scalar synthetic/unidentified guards remain active).
    #[inline]
    #[must_use]
    pub const fn unavailable() -> Self {
        Self {
            available: false,
            total_taxa: 0,
            dominant_clade: None,
            dominant_clade_count: 0,
            clade_counts: Vec::new(),
        }
    }

    /// Builds a [`ChainTaxonCladeProfile`] from a sorted, deduplicated slice of already-admitted
    /// sub-order taxa (`Species` + `Family..=SpeciesSubgroup` LCAs).
    #[must_use]
    pub fn from_admitted_sorted_taxa(
        pvtax: Option<&TaxPvtaxView>,
        sorted_unique_taxa: &[TaxId],
        cache: &mut CladeProjectionCache,
    ) -> Self {
        Self::from_species_and_lca_taxa(pvtax, sorted_unique_taxa, &[], cache)
    }

    /// Builds a [`ChainTaxonCladeProfile`] from a chain's sorted, deduplicated species `TaxId`s
    /// and sorted, deduplicated sub-order LCA `TaxId`s without intermediate heap merges.
    #[must_use]
    pub fn from_species_and_lca_taxa(
        pvtax: Option<&TaxPvtaxView>,
        species_taxa: &[TaxId],
        lca_taxa: &[TaxId],
        cache: &mut CladeProjectionCache,
    ) -> Self {
        let Some(tax) = pvtax else {
            return Self::unavailable();
        };
        if species_taxa.len().saturating_add(lca_taxa.len()) < MIN_CLADE_PROFILE_SPECIES as usize {
            return Self {
                available: true,
                total_taxa: 0,
                dominant_clade: None,
                dominant_clade_count: 0,
                clade_counts: Vec::new(),
            };
        }

        let mut clade_counts: Vec<CladeCountEntry> = Vec::with_capacity(8);
        let mut total_taxa = 0u32;

        for &tid in species_taxa {
            if cache.is_synthetic_or_vector(Some(tax), tid) {
                continue;
            }
            if let Some(anchor) = cache.resolve_major_clade(tax, tid) {
                increment_clade_count(&mut clade_counts, anchor);
                total_taxa = total_taxa.saturating_add(1);
            }
        }
        for &lca_tid in lca_taxa {
            if species_taxa.binary_search(&lca_tid).is_ok()
                || cache.is_synthetic_or_vector(Some(tax), lca_tid)
            {
                continue;
            }
            if let Some(anchor) = cache.resolve_major_clade(tax, lca_tid) {
                increment_clade_count(&mut clade_counts, anchor);
                total_taxa = total_taxa.saturating_add(1);
            }
        }

        clade_counts.sort_unstable_by_key(|e| e.anchor.tax_id);
        let mut dominant_clade: Option<MajorCladeAnchor> = None;
        let mut dominant_clade_count = 0u32;
        for entry in &clade_counts {
            let is_better = entry.count > dominant_clade_count
                || (entry.count == dominant_clade_count
                    && dominant_clade
                        .is_none_or(|dom| entry.anchor.tax_id.get() < dom.tax_id.get()));
            if is_better {
                dominant_clade = Some(entry.anchor);
                dominant_clade_count = entry.count;
            }
        }

        Self {
            available: true,
            total_taxa,
            dominant_clade,
            dominant_clade_count,
            clade_counts,
        }
    }

    /// Returns `true` iff this profile has companion `tax.pvtax` support, `N_c >= 10`, and a
    /// non-degenerate dominant clade (`n* > 2`).
    #[inline]
    #[must_use]
    pub const fn has_dominant_depth(&self) -> bool {
        self.available
            && self.total_taxa >= MIN_CLADE_PROFILE_SPECIES
            && self.dominant_clade_count > MAX_ISOLATED_OUTLIER_CLADE_SPECIES
            && self.dominant_clade.is_some()
    }

    /// Total distinct non-synthetic, clade-resolved sub-order taxa (`N_c`) in this profile.
    #[inline]
    #[must_use]
    pub const fn total_taxa(&self) -> u32 {
        self.total_taxa
    }

    /// Dominant major clade anchor (`k*`) on this chain, if present.
    #[inline]
    #[must_use]
    pub const fn dominant_clade(&self) -> Option<MajorCladeAnchor> {
        self.dominant_clade
    }

    /// Distinct taxon count (`n*`) of the dominant major clade on this chain.
    #[inline]
    #[must_use]
    pub const fn dominant_clade_count(&self) -> u32 {
        self.dominant_clade_count
    }

    /// Directional equal-or-descendant subtree mass `n_sub(k)`: sums counts of all
    /// observed clades equal to or strictly descended from `target` without crediting broader
    /// ancestral fallback clades (`Eukaryota`, `Metazoa`) to unrelated foreign phyla.
    #[inline]
    #[must_use]
    pub fn directional_subtree_count(&self, target: MajorCladeAnchor) -> u32 {
        let mut sum = 0u32;
        for entry in &self.clade_counts {
            if target.contains_or_equals(entry.anchor) {
                sum = sum.saturating_add(entry.count);
            }
        }
        sum
    }

    /// Classifies `tax_id` under Layer 1 (synthetic/vector exclusion + single-chain clade-mass
    /// purity) using a shared [`CladeProjectionCache`].
    #[must_use]
    pub fn classify_with_cache(
        &self,
        pvtax: Option<&TaxPvtaxView>,
        cache: &mut CladeProjectionCache,
        tax_id: TaxId,
    ) -> TaxonCladeSupport {
        if cache.is_synthetic_or_vector(pvtax, tax_id) {
            return TaxonCladeSupport::SyntheticOrVectorTaxon;
        }
        let Some(tax) = pvtax else {
            return TaxonCladeSupport::TaxonomyUnavailable;
        };
        if !self.available {
            return TaxonCladeSupport::TaxonomyUnavailable;
        }
        if !self.has_dominant_depth() {
            return TaxonCladeSupport::CongruentClade;
        }
        let Some(anchor) = cache.resolve_major_clade(tax, tax_id) else {
            return TaxonCladeSupport::CongruentClade;
        };
        self.classify_anchor_layer1(anchor)
    }

    /// Evaluates Layer 1 single-chain clade-mass purity for a pre-resolved [`MajorCladeAnchor`].
    #[inline]
    #[must_use]
    pub fn classify_anchor_layer1(&self, anchor: MajorCladeAnchor) -> TaxonCladeSupport {
        if !self.has_dominant_depth() {
            return TaxonCladeSupport::CongruentClade;
        }
        let Some(dom) = self.dominant_clade else {
            return TaxonCladeSupport::CongruentClade;
        };
        if anchor.is_congruent_with(dom) {
            return TaxonCladeSupport::CongruentClade;
        }
        let sub_count = self.directional_subtree_count(anchor);
        let n_u64 = u64::from(sub_count);
        let total_u64 = u64::from(self.total_taxa);
        let dom_u64 = u64::from(self.dominant_clade_count);

        let is_deep_tail = sub_count <= MAX_ISOLATED_OUTLIER_CLADE_SPECIES
            && n_u64.saturating_mul(OUTLIER_CLADE_FRACTION_INV) < total_u64;
        let is_mono_clade_singleton = sub_count <= 1
            && dom_u64.saturating_mul(MONO_CLADE_DOMINANCE_DEN)
                >= total_u64.saturating_mul(MONO_CLADE_DOMINANCE_NUM);

        if is_deep_tail || is_mono_clade_singleton {
            TaxonCladeSupport::IsolatedOutlierTaxon {
                dominant_clade_tax_id: dom.tax_id,
                outlier_clade_fraction: compute_clade_fraction_f32(sub_count, self.total_taxa),
            }
        } else {
            TaxonCladeSupport::CongruentClade
        }
    }

    /// Evaluates Layer 2 bounded cross-chain phylogenetic discordance for a pre-resolved
    /// [`MajorCladeAnchor`] on a chain that has at least one discordant partner chain.
    #[inline]
    #[must_use]
    pub fn classify_anchor_layer2(&self, anchor: MajorCladeAnchor) -> TaxonCladeSupport {
        if !self.has_dominant_depth() {
            return TaxonCladeSupport::CongruentClade;
        }
        let Some(dom) = self.dominant_clade else {
            return TaxonCladeSupport::CongruentClade;
        };
        if anchor.is_congruent_with(dom) {
            return TaxonCladeSupport::CongruentClade;
        }
        let sub_count = self.directional_subtree_count(anchor);
        if is_bounded_trace_clade(sub_count, self.total_taxa) {
            TaxonCladeSupport::IsolatedOutlierTaxon {
                dominant_clade_tax_id: dom.tax_id,
                outlier_clade_fraction: compute_clade_fraction_f32(sub_count, self.total_taxa),
            }
        } else {
            TaxonCladeSupport::CongruentClade
        }
    }
}

/// Precomputed $O(M^2)$ stack-allocated bitmask matrix of phylogenetically discordant chain pairs
/// (`MAX_PAIRING_CHAINS = 32`, `132 B` total).
#[derive(Copy, Clone, Debug, Default)]
pub struct CrossChainDiscordanceMatrix {
    partners_mask: [u32; MAX_PAIRING_CHAINS],
    any_discordant: bool,
}

impl CrossChainDiscordanceMatrix {
    /// Precomputes discordant partner masks across `profiles` once before species intersection.
    #[must_use]
    pub fn from_profiles(profiles: &[ChainTaxonCladeProfile]) -> Self {
        let mut partners_mask = [0u32; MAX_PAIRING_CHAINS];
        let mut any_discordant = false;
        let n = profiles.len().min(MAX_PAIRING_CHAINS);
        for a in 0..n {
            if !profiles[a].has_dominant_depth() {
                continue;
            }
            let Some(dom_a) = profiles[a].dominant_clade else {
                continue;
            };
            for (b, prof_b) in profiles.iter().enumerate().take(n) {
                if a == b || !prof_b.has_dominant_depth() {
                    continue;
                }
                let Some(dom_b) = prof_b.dominant_clade else {
                    continue;
                };
                if dom_a.is_congruent_with(dom_b) {
                    continue;
                }
                let b_support_for_dom_a = prof_b.directional_subtree_count(dom_a);
                if is_bounded_trace_clade(b_support_for_dom_a, prof_b.total_taxa) {
                    partners_mask[a] |= 1u32 << b;
                    any_discordant = true;
                }
            }
        }
        Self {
            partners_mask,
            any_discordant,
        }
    }

    /// Returns `true` iff any pair of chains exhibits phylogenetic discordance.
    #[inline]
    #[must_use]
    pub const fn any_discordant(&self) -> bool {
        self.any_discordant
    }

    /// Returns the bitmask of chains `b` phylogenetically discordant with chain `chain_idx`.
    #[inline]
    #[must_use]
    pub const fn partner_mask(&self, chain_idx: usize) -> u32 {
        if chain_idx < MAX_PAIRING_CHAINS {
            self.partners_mask[chain_idx]
        } else {
            0
        }
    }
}

#[inline]
fn is_bounded_trace_clade(sub_count: u32, total_taxa: u32) -> bool {
    sub_count <= MAX_DISCORDANT_OUTLIER_CLADE_SPECIES
        && u64::from(sub_count).saturating_mul(OUTLIER_CLADE_FRACTION_INV) < u64::from(total_taxa)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clade fraction is bounded in [0.0, 1.0]; f64 -> f32 preserves full single-precision mantissa"
)]
fn compute_clade_fraction_f32(sub_count: u32, total_taxa: u32) -> f32 {
    if total_taxa == 0 {
        0.0
    } else {
        (f64::from(sub_count) / f64::from(total_taxa)) as f32
    }
}

#[inline]
fn increment_clade_count(clade_counts: &mut Vec<CladeCountEntry>, anchor: MajorCladeAnchor) {
    for entry in clade_counts.iter_mut() {
        if entry.anchor.tax_id == anchor.tax_id {
            entry.count = entry.count.saturating_add(1);
            return;
        }
    }
    clade_counts.push(CladeCountEntry { anchor, count: 1 });
}
