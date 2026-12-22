//! $O(1)$ 6-Bucket Biological `tax.pvtax` Lineage Resolver (`INV-TOPO-V4-LUPI-TAX6-6`).
//!
//! Resolves any NCBI `TaxId` into one of six closed biological sorting/membrane buckets:
//! - `EukPlastid`: Eukaryotic plastid-bearing clades (`Viridiplantae 33090`, `Rhodophyta 2763`,
//!   `Glaucocystophyceae 38254`, `Stramenopiles 33634`, `Cryptophyceae 3027`, `Haptophyta 2830`,
//!   `Dinophyceae 2864`)
//! - `EukNonPlastid`: remaining `Eukaryota` (`2759`)
//! - `BacGramPos`: Terrabacteria monoderm phyla (`Bacillota/Firmicutes 1239`,
//!   `Actinomycetota 201174`, `Mycoplasmatota/Tenericutes 544448`)
//! - `BacGramNeg`: remaining `Bacteria` (`2`)
//! - `Arc`: `Archaea` (`2157`)
//! - `Unknown`: `0`, unmapped, or non-cellular (`Viruses` etc.)

use crate::types::{CoarseTaxonomy, LineageTax6};
use pvault_core::types::TaxId;
use pvault_storage::taxonomy::{DfsRank, EulerInterval, TaxPvtaxView};

/// Primary & secondary eukaryotic plastid-bearing NCBI clade IDs (`EukPlastid`).
pub const EUK_PLASTID_CLADE_IDS: [u32; 7] = [
    33_090, // Viridiplantae (includes Chlorophyta 3041, Streptophyta)
    2_763,  // Rhodophyta
    38_254, // Glaucocystophyceae
    33_634, // Stramenopiles
    3_027,  // Cryptophyceae
    2_830,  // Haptophyta
    2_864,  // Dinophyceae
];

/// Terrabacteria monoderm / Gram-positive NCBI phylum IDs (`BacGramPos`).
pub const BAC_GRAM_POS_CLADE_IDS: [u32; 3] = [
    1_239,   // Bacillota (Firmicutes)
    201_174, // Actinomycetota (Actinobacteria)
    544_448, // Mycoplasmatota (Tenericutes)
];

const MAX_PARENT_CLIMB_HOPS: usize = 64;

/// Cached $O(1)$ Euler-interval biological lineage resolver backed by [`TaxPvtaxView`].
#[derive(Copy, Clone, Debug, Default)]
pub struct LineageTax6Resolver {
    plastid_intervals: [Option<EulerInterval>; EUK_PLASTID_CLADE_IDS.len()],
    gram_pos_intervals: [Option<EulerInterval>; BAC_GRAM_POS_CLADE_IDS.len()],
}

impl LineageTax6Resolver {
    /// Pre-resolves the target clade [`EulerInterval`]s once from `tax_view`.
    #[must_use]
    pub fn from_tax_view(tax_view: &TaxPvtaxView) -> Self {
        let plastid_intervals = std::array::from_fn(|i| {
            TaxId::new(EUK_PLASTID_CLADE_IDS[i]).and_then(|tid| tax_view.euler_interval(tid))
        });
        let gram_pos_intervals = std::array::from_fn(|i| {
            TaxId::new(BAC_GRAM_POS_CLADE_IDS[i]).and_then(|tid| tax_view.euler_interval(tid))
        });
        Self {
            plastid_intervals,
            gram_pos_intervals,
        }
    }

    /// Resolves `raw_tax_id` in $O(1)$ time to its [`LineageTax6`] bucket using precomputed
    /// Euler-interval containment, with a bounded parent-climb fallback for minimal taxonomy fixtures.
    #[must_use]
    pub fn resolve(&self, tax_view: &TaxPvtaxView, raw_tax_id: u32) -> LineageTax6 {
        let Some(tid) = TaxId::new(raw_tax_id) else {
            return LineageTax6::Unknown;
        };
        let Some(node) = tax_view.resolve_tax_id(tid) else {
            return LineageTax6::Unknown;
        };
        let coarse = resolve_coarse_from_node(tax_view, node.tax_id, node.superkingdom_tax_id);
        let rank = node.euler.start;
        match coarse {
            CoarseTaxonomy::Euk => {
                if contains_rank(&self.plastid_intervals, rank)
                    || has_ancestor_in(tax_view, node.tax_id, &EUK_PLASTID_CLADE_IDS)
                {
                    LineageTax6::EukPlastid
                } else {
                    LineageTax6::EukNonPlastid
                }
            }
            CoarseTaxonomy::Bac => {
                if contains_rank(&self.gram_pos_intervals, rank)
                    || has_ancestor_in(tax_view, node.tax_id, &BAC_GRAM_POS_CLADE_IDS)
                {
                    LineageTax6::BacGramPos
                } else {
                    LineageTax6::BacGramNeg
                }
            }
            CoarseTaxonomy::Arc => LineageTax6::Arc,
            CoarseTaxonomy::Unknown => LineageTax6::Unknown,
        }
    }
}

#[inline]
fn contains_rank(intervals: &[Option<EulerInterval>], rank: DfsRank) -> bool {
    intervals
        .iter()
        .flatten()
        .any(|iv| iv.start.get() <= rank.get() && rank.get() <= iv.end.get())
}

fn resolve_coarse_from_node(
    tax_view: &TaxPvtaxView,
    start_tid: TaxId,
    superkingdom: Option<TaxId>,
) -> CoarseTaxonomy {
    let direct = CoarseTaxonomy::from_superkingdom_id(superkingdom.map(TaxId::get));
    if direct != CoarseTaxonomy::Unknown {
        return direct;
    }
    let mut cur = Some(start_tid);
    for _ in 0..MAX_PARENT_CLIMB_HOPS {
        let Some(tid) = cur else {
            break;
        };
        let c = CoarseTaxonomy::from_superkingdom_id(Some(tid.get()));
        if c != CoarseTaxonomy::Unknown {
            return c;
        }
        cur = tax_view.resolve_tax_id(tid).and_then(|n| n.parent_tax_id);
    }
    CoarseTaxonomy::Unknown
}

fn has_ancestor_in(tax_view: &TaxPvtaxView, start_tid: TaxId, targets: &[u32]) -> bool {
    let mut cur = Some(start_tid);
    for _ in 0..MAX_PARENT_CLIMB_HOPS {
        let Some(tid) = cur else {
            break;
        };
        if targets.contains(&tid.get()) {
            return true;
        }
        cur = tax_view.resolve_tax_id(tid).and_then(|n| n.parent_tax_id);
    }
    false
}
