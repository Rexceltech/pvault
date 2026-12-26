//! Direct Zero-`.a3m` Match-Column Pooled Epistasis & Ekeberg (2013) Sequence Reweighting
//! (`pvault_query::reader::epistasis_pool`).
//!
//! Strictly upholds `INV-AUDIT-NO-A3M-1` and `INV-COMPUTE-GATE-TWO-LANE`: decodes homologous
//! cluster member match columns directly via `decode_record_to_centroid_columns_with_lut_into`
//! and projects them onto the `L`-column anchor frame into a flat contiguous `Vec<u8>` matrix
//! (`N * L` bytes, `N <= 1,024`, `L <= 4,096`), with zero `.a3m` ASCII stringification, zero
//! lowercase insertion decoding, and zero per-member Gotoh realignment.

use crate::reader::VaultReader;
use crate::reader::conservation::{
    CladeConservationProfile, ColumnConservationStats, FoldabilityTier,
    compute_dirichlet_smoothed_entropy_bits_from_freqs, compute_ekeberg_weights_and_neff,
    dominant_canonical_residue_from_freqs, top_residues_from_weighted_freqs,
};
use crate::reader::epistasis::{
    ColumnEpistasisReport, ColumnInsertionCounts, HoistedClusterEpistasisTable,
    MAX_EPISTASIS_SAMPLED_ROWS, NON_GAP_BITMASK_SLOT, SampledRowBitmask,
    compute_epistasis_report_from_bitmasks, decode_record_cols_and_insertions,
};
use crate::reader::search::{
    HomologSearchParams, PoolingPass1PrefilterMode, PoolingPass1SearchSpec, TransitiveClusterHit,
    VaultSearchExt, run_pooling_pass1_search,
};
use crate::reader::structural_msa_aug::{
    STRUCTURAL_ORPHAN_MIN_HOMOLOG_ROWS, StructuralAugmentationOutcome, StructuralMsaAugInput,
    retrieve_structural_msa_homologs,
};
use pvault_codec::delta_codec::{CENTROID_GAP_BYTE, DeltaDecodeContext};
use pvault_core::blosum::blosum62_dirichlet_column_delta_e;
use pvault_core::search::{CompositionBiasMode, EValueThreshold, HomologSearchPassMode};
use pvault_core::types::{
    CentroidCol, CentroidCol0, ClusterId, ClusterMemberRole, Construct, ConstructPos0, DeltaOp,
    FrameProjection, Residue, SeqId, SequenceDelta, VaultEntityKind,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;

/// Shallow primary-cluster `Neff` gate below which multi-cluster match-column pooling activates.
/// Deep primary clusters (`primary_neff >= 100.0`) are never pooled.
pub const POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD: f32 = 100.0;

/// Maximum number of homologous clusters pooled into a single `FlatMsaMatrix` (`<= 512` clusters
/// across Pass-1 + conditional Pass-2 PSSM expansion).
pub const POOLED_EPISTASIS_MAX_CLUSTERS: usize = 512;

/// Default diverse members sampled per homologous cluster (expands adaptively up to `32` in
/// Pass-1 / `48` in extended pools when fewer clusters match).
pub const POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER: usize = 4;

/// Maximum adaptive per-cluster cap when fewer than `POOLED_EPISTASIS_MAX_CLUSTERS` match.
const POOLED_EPISTASIS_ADAPTIVE_CLUSTER_CEILING: usize = 32;

/// Expanded adaptive per-cluster cap used during shallow/medium extended-pool scaling (`<= 4,096` rows).
const POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING: usize = 48;

/// Pooled Pass-1 `Neff` threshold below which conditional Pass-2 `QueryPssmProfile` search activates
/// (`0 ms` Pass-2 overhead whenever Pass-1 already achieves `Neff >= 150.0`).
pub const POOLED_EPISTASIS_PSSM_SECOND_PASS_NEFF_FLOOR: f32 = 150.0;

/// Primary-vault pooled `Neff` floor below which conditional auxiliary `envdb` federation activates
/// (`0 ms` overhead whenever primary pooling already achieves `Neff >= 30.0`, `INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_ENVDB_FEDERATION_NEFF_FLOOR: f32 = 30.0;

/// Minimum centroid sequence identity (`%`) for a secondary cluster to join a pooled MSA
/// (Rost 1999 twilight-zone boundary; `15..25%` hits are strictly gated by
/// [`POOLED_EPISTASIS_TWILIGHT_MAX_EVALUE`] and [`POOLED_EPISTASIS_TWILIGHT_MIN_BITS_PER_COL`],
/// `INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_MIN_CENTROID_PCT_ID: u8 = 15;

/// Standard-zone centroid sequence identity floor (`25%`) separating standard `MMseqs2`
/// admission from strict twilight-zone (`15..25%`) Karlin–Altschul + Hopf density gating.
pub const POOLED_EPISTASIS_STANDARD_MIN_PCT_ID: u8 = 25;

/// Strict Karlin–Altschul E-value gate (`E <= 1e-5`) required for twilight-zone (`15..25%` ID)
/// pooled hits and broad-superfamily domain fallback hits (`INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_TWILIGHT_MAX_EVALUE: f64 = 1e-5;

/// Strict Hopf et al. (2017) bit-score-per-aligned-column floor (`0.35 bits/col`) required for
/// twilight-zone (`15..25%` ID) pooled hits and domain fallback hits (`INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_TWILIGHT_MIN_BITS_PER_COL: f64 = 0.35;

/// Minimum aligned sequence identity (`25%`) required before admitting a broad-superfamily
/// domain fallback cluster (e.g., `pfam_a_fallback`, eliminating anti-correlated sub-25%
/// superfamily outliers, `INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_DOMAIN_FALLBACK_MIN_PCT_ID: u8 = 25;

/// Minimum alignment coverage (`%`) required for pooled clusters (`cov_query` or `cov_target`
/// under canonical `MMseqs2` / `ColabFold` `cov_mode = 1`, Steinegger & Söding 2017 / Mirdita et al. 2022).
pub const POOLED_EPISTASIS_MIN_COVERAGE_PCT: u8 = 50;

/// Canonical `MMseqs2` default Karlin-Altschul E-value gate (`-e 1e-3`, Steinegger & Söding 2017)
/// required for secondary clusters admitted into a pooled `FullLengthProtein` MSA
/// (`INV-POOL-COMPBIAS-COVM1-1`).
pub const POOLED_EPISTASIS_TARGET_COV_MAX_EVALUE: f64 = 1e-3;

/// Single-sequence BLOSUM62 bit-score-per-aligned-column floor (`0.25 bits/col`) for
/// bidirectional (`cov_query >= 50% && cov_target >= 50%`, `MMseqs2 cov_mode = 0`) homologs,
/// preserving genuine 25–30% identity globular orthologs while rejecting composition-biased noise.
pub const POOLED_EPISTASIS_BIDIR_MIN_BITS_PER_COL: f64 = 0.25;

/// Stricter Hopf et al. (2017, *Nature Biotechnology* 35:128) `EVmutation` bit-score-per-aligned-column
/// homology density floor (`0.35 bits/col`) for asymmetric / one-sided (`cov_query >= 50%` XOR
/// `cov_target >= 50%`) hits, filtering out spurious repeat-sink and chimeric paralog alignments while
/// remaining strictly database-addition monotone.
pub const POOLED_EPISTASIS_ASYMMETRIC_MIN_BITS_PER_COL: f64 = 0.35;

/// Minimum reciprocal target coverage (`15%`) for query-covering (`cov_query >= 50%`) full-length
/// pooled hits when homology density is below [`POOLED_EPISTASIS_HIGH_CONF_BITS_PER_COL`],
/// rejecting ultra-long non-homologous repeat sinks while preserving genuine multi-domain fusions.
pub const POOLED_EPISTASIS_MIN_RECIPROCAL_TARGET_COV_PCT: u8 = 15;

/// Moderate-to-high confidence bit-score density (`0.50 bits/col`, Hopf 2017) permitting genuine
/// multi-domain fusion orthologs regardless of host protein length.
pub const POOLED_EPISTASIS_HIGH_CONF_BITS_PER_COL: f64 = 0.50;

/// Minimum aligned columns required for a `DomainSlice` cluster hit to contribute to a pooled MSA.
pub const POOLED_EPISTASIS_MIN_DOMAIN_ALIGNED_COLS: usize = 30;

/// Maximum excised-domain query length (`128 aa`) eligible for conditional multi-domain host
/// containment retrieval (`centroid_len` up to [`POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN`],
/// `INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`). Full-length queries `> 128 aa` incur `0 ns` extra search.
pub const POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN: usize = 128;

/// Upper centroid length ceiling (`4,096 aa`) used during conditional excised-domain containment
/// retrieval into `FullLengthProtein` vaults (`StripedProfileI32`-accelerated while excluding
/// `10,000..45,000 aa` random $k$-mer sponges, `INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
pub const POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN: u16 = 4_096;

/// Minimum query coverage (`75%`) required for an excised domain embedded inside a longer
/// multi-domain host (`cov_target < 15%`) to be admitted under
/// `HitAdmissionRegime::ExcisedDomainContained` (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
pub const POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT: u8 = 75;

/// Minimum single-sequence homology density (`0.45 bits/col`) required for `StandardZone`
/// (`>= 25%` ID) `ExcisedDomainContained` multi-domain host hits (`cov_target < 15%`), filtering
/// out low-complexity zinc-finger/HTH paralogs while admitting true excised-domain orthologs
/// (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
pub const POOLED_EPISTASIS_CONTAINED_MIN_BITS_PER_COL: f64 = 0.45;

/// Maximum row count (`1,024`) below which a shallow (`Neff < 30.0`) `FullAdaptive` pool with a
/// large (`>= 500`-member) close (`>= 50%` ID) bidirectional mega-cluster triggers shallow-clade
/// intra-cluster MSA top-up, rescuing clonal/low-diversity families (such as rapidly evolving
/// single-clade viral or recently diverged paralog mega-clusters) while leaving diverse
/// multi-cluster families and small low-member clusters untouched.
const POOLED_EPISTASIS_SPARSE_CLADE_ROW_FLOOR: usize = 1_024;

/// Elevated per-cluster ceiling (`512`) applied strictly to close (`>= 50%` ID) bidirectional
/// ortholog mega-clusters during shallow-clade top-up (`n_rows < 512 && neff < 30.0`); distant
/// paralogs and asymmetric/contained hits remain strictly capped at `<= 32` / `<= 48`.
const POOLED_EPISTASIS_SPARSE_CLADE_ORTHOLOG_CAP: usize = 512;

/// Minimum aligned/query identity (`50%`) required for a bidirectional cluster to qualify for
/// shallow-clade intra-cluster ortholog top-up.
const POOLED_EPISTASIS_CLOSE_ORTHOLOG_MIN_PCT_ID: u8 = 50;

/// Minimum member count (`500`) for a close (`>= 50%` ID) bidirectional mega-cluster to trigger
/// shallow-clade top-up (`n_rows < 512 && neff < 15.0`). Small clusters (`<= 200` members, e.g.
/// heavily sequenced single-target crystallographic clusters) retain the `<= 48`-row 90%-stratum
/// outlier filter intact.
const POOLED_EPISTASIS_SPARSE_CLADE_MIN_CLUSTER_MEMBERS: usize = 500;

/// Shallow-family `Neff` ceiling (`15.0`, matching the canonical `pfam_a` excised-domain
/// fallback floor) below which Pass-1b widens `centroid_len` up to
/// [`POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN`] (`4,096 aa`) for short excised domains
/// (`<= 128 aa`), preventing distant multi-domain host paralogs from diluting short families
/// that already achieve `Neff >= 15.0` within standard `2 * L` bounds
/// (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
pub const POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR: f32 = 15.0;

/// Inclusive centroid length bounds (`[min_len..=max_len]`) for excised-domain multi-domain host
/// containment searches (`Copy`, 4 B).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostLenBounds {
    pub min_len: u16,
    pub max_len: u16,
}

/// Returns [`HostLenBounds`] (`default_min..=POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN`)
/// for short/excised queries (`1..=POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN`), or `None` for longer queries.
#[inline]
#[must_use]
pub const fn excised_domain_host_bounds(query_len: usize) -> Option<HostLenBounds> {
    if query_len == 0 || query_len > POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN {
        return None;
    }
    let (default_min, _) = pvault_core::search::homolog_centroid_len_bounds(query_len);
    Some(HostLenBounds {
        min_len: default_min,
        max_len: POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN,
    })
}

/// Flat 1D matrix byte budget (`8 MiB`) enabling `2,048`-row Pass-1 pooling up to `L = 4,096`.
pub const POOLED_EPISTASIS_MATRIX_BUDGET_BYTES: usize = 8 * 1024 * 1024;

/// Pass-1 pooling row ceiling (`2,048` rows) feeding linear column conservation and GEMME before
/// exact intrinsic stratification to [`MAX_EPISTASIS_SAMPLED_ROWS`] (`1,024`) for `SampledRowBitmask`,
/// Potts, and `PVEP` v5 (`INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_PASS1_MAX_ROWS: usize = 2_048;

/// Extended internal flat 1D matrix byte budget (`16 MiB`) enabling `4,096`-row shallow/medium
/// accumulation up to `L = 4,096` before exact `<= 1,024`-row bitmask stratification
/// (`INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Extended internal shallow/medium pooling row ceiling (`4,096` rows) feeding column conservation
/// and GEMME before exact intrinsic stratification to [`MAX_EPISTASIS_SAMPLED_ROWS`] (`1,024`)
/// for `SampledRowBitmask`, Potts, and `PVEP` v5 (`INV-MSA-POOL-QUALITY-1`).
pub const POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS: usize = 4_096;

/// Maximum anchor sequence length eligible for direct multi-cluster match-column pooling
/// (matching `MAX_COLABFOLD_QUERY_RESIDUES = 4,096`).
pub const POOLED_EPISTASIS_MAX_QUERY_LEN: usize = 4_096;

/// Canonical gap sentinel stored inside `FlatMsaMatrix` (`0..20` = canonical `Residue`, `20` = gap),
/// canonically owned by `pvault-core::epistasis`.
pub use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;

/// Secondary globular-domain shallow `Neff` escalation floor (`15.0`) for
/// [`EpistasisPoolPass2Policy::AdaptiveShallow15`].
pub const POOLED_EPISTASIS_SHALLOW_SECONDARY_NEFF_FLOOR: f32 = 15.0;

/// Primary-chain default shallow `Neff` escalation floor (`20.0`) for
/// [`EpistasisPoolPass2Policy::AdaptiveShallow20`].
pub const POOLED_EPISTASIS_SHALLOW_PRIMARY_NEFF_FLOOR: f32 = 20.0;

/// Closed 1-byte policy governing conditional Pass-2 `QueryPssmProfile`, sparse-clade top-up,
/// `env_vaults` federation, and `RM-161` 3Di augmentation inside
/// [`stage_pooled_sequence_msa_with_env_vaults`] (`INV-POOL-PASS2-POLICY-1`).
///
/// Ordered strictly under the total lattice:
/// `Pass1Only (0) < AdaptiveShallow15 (1) < AdaptiveShallow20 (2) < FullAdaptive (3)`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EpistasisPoolPass2Policy {
    /// Pass-1-only multi-cluster pooling (`SinglePassFast`, `Pass1OnlyMmseqsPssm3MerAdaptive`,
    /// up to `512` clusters / `2,048` rows) with `0` Pass-2 PSSM profile searches or `RM-161` 3Di
    /// augmentation. Used for short/IDR/SP secondary domain-cover fragments.
    Pass1Only = 0,
    /// Option C secondary globular tier: fast Pass-1 (`Pass1OnlyMmseqsPssm3MerAdaptive`); skips
    /// Pass-2 PSSM, sparse-clade top-up, `env_vaults` federation, and `RM-161` 3Di whenever
    /// `pass1_neff >= 15.0`, escalating all four stages when `pass1_neff < 15.0` or non-finite.
    AdaptiveShallow15 = 1,
    /// Option C primary default tier: fast Pass-1 (`Pass1OnlyMmseqsPssm3MerAdaptive`); skips
    /// Pass-2 PSSM, sparse-clade top-up, `env_vaults` federation, and `RM-161` 3Di whenever
    /// `pass1_neff >= 20.0`, escalating all four stages when `pass1_neff < 20.0` or non-finite.
    AdaptiveShallow20 = 2,
    /// Full adaptive Pass-2 `QueryPssmProfile` expansion whenever Pass-1 pooled
    /// `Neff < POOLED_EPISTASIS_PSSM_SECOND_PASS_NEFF_FLOOR` (`150.0`). Default for standalone
    /// pooling callers, `include_epistasis`, `cluster_selector`, and batch/DMS requests.
    #[default]
    FullAdaptive = 3,
}

const _: () = assert!(core::mem::size_of::<EpistasisPoolPass2Policy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EpistasisPoolPass2Policy>>() == 1);

impl EpistasisPoolPass2Policy {
    /// Returns the lattice supremum under
    /// `Pass1Only < AdaptiveShallow15 < AdaptiveShallow20 < FullAdaptive`.
    #[inline]
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }

    /// Returns `true` iff a table built under `self` satisfies a request for `required`
    /// under `Pass1Only < AdaptiveShallow15 < AdaptiveShallow20 < FullAdaptive`.
    #[inline]
    #[must_use]
    pub const fn satisfies(self, required: Self) -> bool {
        (self as u8) >= (required as u8)
    }

    /// Returns the Pass-1 `Neff` escalation floor for Pass-2 PSSM expansion, or `None` for
    /// [`Self::Pass1Only`].
    #[inline]
    #[must_use]
    pub const fn pass2_neff_floor(self) -> Option<f32> {
        match self {
            Self::Pass1Only => None,
            Self::AdaptiveShallow15 => Some(POOLED_EPISTASIS_SHALLOW_SECONDARY_NEFF_FLOOR),
            Self::AdaptiveShallow20 => Some(POOLED_EPISTASIS_SHALLOW_PRIMARY_NEFF_FLOOR),
            Self::FullAdaptive => Some(POOLED_EPISTASIS_PSSM_SECOND_PASS_NEFF_FLOOR),
        }
    }

    /// Returns `true` iff this policy uses the fast `Pass1OnlyMmseqsPssm3MerAdaptive` Pass-1
    /// prefilter (every policy except [`Self::FullAdaptive`]).
    #[inline]
    #[must_use]
    pub const fn uses_fast_pass1_prefilter(self) -> bool {
        !matches!(self, Self::FullAdaptive)
    }
}

/// Closed 1-byte escalation state recorded on [`StagedSequencePool`] after Pass-1 evaluation,
/// gating sparse-clade top-up, `env_vaults` federation, and `RM-161` 3Di augmentation cleanly
/// across the `[floor, 30.0)` `Neff` band (`INV-POOL-PASS2-POLICY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PoolEscalationState {
    /// Policy was [`EpistasisPoolPass2Policy::Pass1Only`].
    SkippedByPolicy = 0,
    /// Pass-1 achieved finite `Neff >= policy.pass2_neff_floor()`; adaptive shallow escalation
    /// stages (Pass-2, sparse-clade top-up, `env_vaults`, `RM-161` 3Di) are skipped.
    SatisfiedAtPass1 = 1,
    /// Pass-1 `Neff` fell below the policy floor (or was non-finite); downstream escalation stages
    /// were authorized.
    Escalated = 2,
}

const _: () = assert!(core::mem::size_of::<PoolEscalationState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PoolEscalationState>>() == 1);

/// Closed 1-byte policy controlling conditional excised-domain multi-domain host containment
/// (`<= 4,096 aa`) when a short query (`<= 128 aa`) remains shallow (`Neff < 15.0`) after
/// native `2 * L` Pass-1 + Pass-2 search (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ExcisedHostSearchPolicy {
    /// Expand into multi-domain hosts (`<= 4,096 aa`) when post-Pass-2 `Neff < 15.0`.
    #[default]
    ExpandIfShallow = 0,
    /// Stay strictly within native `2 * L` centroid length bounds (used when a curated
    /// full-domain `pfam_a` family already covers the excised domain, avoiding inter-domain
    /// linker artifacts from full-length multi-domain hosts).
    NativeLengthBoundsOnly = 1,
}

const _: () = assert!(core::mem::size_of::<ExcisedHostSearchPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExcisedHostSearchPolicy>>() == 1);

/// $O(1)$ zero-copy content-addressed vault identity fingerprint (`INV-LANE7-STAGE1-REUSE-1`),
/// binding `PinnedIndexView::header().dataset_uuid` (`INV-P2-ENVELOPE`) alongside vault shape to
/// prevent cross-vault `ClusterId` namespace aliasing even across equal-shape distinct vaults.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct VaultIdentityFingerprint {
    pub dataset_uuid: [u8; 16],
    pub num_clusters: usize,
    pub num_seqs: u64,
    pub centroid_arena_len: usize,
}

impl VaultIdentityFingerprint {
    /// Extracts the $O(1)$ vault identity fingerprint directly from `reader`'s `mmap` index view.
    #[inline]
    #[must_use]
    pub fn from_reader<S: VaultStorage>(reader: &VaultReader<S>) -> Self {
        let view = reader.index_view();
        let header = view.header();
        Self {
            dataset_uuid: header.dataset_uuid,
            num_clusters: view.num_clusters(),
            num_seqs: header.num_seqs,
            centroid_arena_len: view.centroid_arena().len(),
        }
    }
}

/// Request-scoped provenance-certified primary-vault Stage-1 search hits eligible for zero-copy
/// DP reuse inside Pass-1 multi-cluster pooling (`INV-LANE7-STAGE1-REUSE-1`, 0 B persistent RAM).
#[derive(Copy, Clone, Debug)]
pub struct PrecomputedPrimarySearchHits<'a> {
    /// Identity fingerprint of the vault that produced `hits`.
    pub vault_fingerprint: VaultIdentityFingerprint,
    /// Exact residue slice in whose 0-based coordinate frame `hits` were aligned (zero offset).
    pub query_residues: &'a [Residue],
    /// Hits guaranteed to originate strictly from full-query primary Pass-1 BLOSUM62
    /// `LocalSlidingWindow20` local SW (`local_offset_0based == 0`, zero tandem-repeat flank hits,
    /// zero Pass-2/3 PSSM or A2 orphan hits, zero semi-global explicit-cluster fallbacks).
    pub hits: &'a [TransitiveClusterHit],
    /// Exact sequence filter mask governing the Stage-1 search (`None` = unfiltered).
    pub filtered_seqs: Option<&'a RoaringBitmap>,
}

/// Parameters controlling direct zero-`.a3m` multi-cluster match-column pooling.
#[derive(Clone, Debug)]
pub struct PooledEpistasisParams<'a> {
    pub primary_cluster_id: Option<ClusterId>,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    /// Optional primary-cluster member `SeqId` pinned deterministically across member selection,
    /// multi-vault compaction, and `1,024`-row stratification when passing `filtered_seqs`
    /// (`INV-W3B-MSA-PINNED-SEQID-5`).
    pub pinned_seq_id: Option<SeqId>,
    pub max_clusters: usize,
    pub max_seqs_per_cluster: usize,
    pub min_centroid_pct_id: u8,
    pub max_active_cols: usize,
    pub top_k: usize,
    /// APC MI initialization policy (defaults to [`pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep`]
    /// for standalone callers; `VaultService` explicitly opts into `DeferUntilGatingResolved`).
    pub apc_init: pvault_core::epistasis::ApcMiInitMode,
    /// Domain-scoped Potts column selection policy (`FullOccupancyFiltered` by default).
    pub potts_column_scope: pvault_core::epistasis::PottsColumnScope,
    /// Potts direct-coupling solve policy (`ContactMfDcaOnly` by default; `pvault-audit`,
    /// `dms_scoring`, and fitness-only callers pass `Skip` under `INV-PLMDCA-LAZY-GATE-1`).
    pub potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    /// GEMME construction policy (`FromFlatMsaAlignedDomain` by default; `pvault-audit` passes
    /// `Skip` strictly when GEMME-mutated table fields are provably unread downstream under
    /// `INV-GEMME-LAZY-GATE-1`).
    pub gemme_policy: GemmeBuildPolicy,
    /// Conditional Pass-2 `QueryPssmProfile` search expansion policy (`FullAdaptive` by default;
    /// `pvault-audit` uses `Pass1Only` on default pre-flight audits and non-globular/short
    /// secondary domain-cover fragments under `INV-POOL-PASS2-POLICY-1`).
    pub pass2_policy: EpistasisPoolPass2Policy,
    /// Conditional excised-domain multi-domain host containment policy (`ExpandIfShallow` by default).
    pub excised_host_policy: ExcisedHostSearchPolicy,
    /// Optional request-scoped provenance-certified primary-vault Stage-1 hits eligible for
    /// exact-frame DP reuse (`INV-LANE7-STAGE1-REUSE-1`). Always `None` on auxiliary `env_vaults`.
    pub precomputed_primary_hits: Option<PrecomputedPrimarySearchHits<'a>>,
}

impl Default for PooledEpistasisParams<'_> {
    fn default() -> Self {
        Self {
            primary_cluster_id: None,
            filtered_seqs: None,
            pinned_seq_id: None,
            max_clusters: POOLED_EPISTASIS_MAX_CLUSTERS,
            max_seqs_per_cluster: POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
            min_centroid_pct_id: POOLED_EPISTASIS_MIN_CENTROID_PCT_ID,
            max_active_cols: 32,
            top_k: 16,
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
            potts_column_scope: pvault_core::epistasis::PottsColumnScope::FullOccupancyFiltered,
            potts_policy: pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly,
            gemme_policy: GemmeBuildPolicy::FromFlatMsaAlignedDomain,
            pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
            excised_host_policy: ExcisedHostSearchPolicy::ExpandIfShallow,
            precomputed_primary_hits: None,
        }
    }
}

impl PooledEpistasisParams<'_> {
    #[inline]
    fn pinned_primary_member(&self) -> Option<(ClusterId, SeqId)> {
        Some((self.primary_cluster_id?, self.pinned_seq_id?))
    }
}

/// Output of direct zero-`.a3m` multi-cluster match-column pooling.
#[derive(Clone, Debug)]
pub struct PooledEpistasisResult {
    pub clade_profile: CladeConservationProfile,
    pub hoisted: HoistedClusterEpistasisTable,
    pub pooled_cluster_count: usize,
    pub pooled_raw_seqs: usize,
    /// Outcome of optional `RM-161` `State3Di` structural-homolog shallow-MSA augmentation.
    pub structural_aug: StructuralAugmentationOutcome,
    /// Optional anchor-aligned $C_\alpha$ coordinates resolved during `RM-161` lazy `.p3d`
    /// lookup (reused by `VaultService` to avoid duplicate `.p3d` reads on shallow families).
    pub resolved_3d_ca_coords: Option<Vec<Option<[f32; 3]>>>,
}

/// Computes exact symmetric non-gap Jaccard Ekeberg (2013) sequence weights (`w_s = 1 / m_s`,
/// `id(s, t) = matches(s, t) / union_non_gap(s, t) >= 0.80`, returning `0.0` for all-gap rows)
/// over a flat row-major `n_rows × l_cols` canonical AA matrix (`0..20` = AA, `>= 20` = gap).
///
/// Delegates to the unified unique-row-coalesced upper-triangle SIMD kernel
/// [`crate::reader::conservation::compute_ekeberg_weights_and_neff`] (`INV-EKEBERG-UNIFIED-2`).
#[cfg(test)]
#[must_use]
pub(crate) fn compute_ekeberg_sequence_weights(
    flat_msa: &[u8],
    n_rows: usize,
    l_cols: usize,
) -> Vec<f32> {
    compute_ekeberg_weights_and_neff(flat_msa, n_rows, l_cols).weights
}

/// Aligned 0-based `(anchor_col, centroid_col)` column pair (`Copy`, 4 B).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct AlignedColPair {
    anchor_col: u16,
    centroid_col: u16,
}

/// Extracts aligned [`AlignedColPair`]s directly from a
/// `query_to_centroid` [`SequenceDelta`] without invoking Gotoh alignment.
fn aligned_pairs_from_query_delta(
    delta: &SequenceDelta,
    anchor_len: usize,
    centroid_len: usize,
) -> Vec<AlignedColPair> {
    let mut pairs = Vec::with_capacity(anchor_len.min(centroid_len));
    let mut q_pos = usize::from(delta.start_pos);
    let mut c_pos = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                for _ in 0..n {
                    if q_pos < anchor_len
                        && c_pos < centroid_len
                        && let (Ok(anchor_col), Ok(centroid_col)) =
                            (u16::try_from(q_pos), u16::try_from(c_pos))
                    {
                        pairs.push(AlignedColPair {
                            anchor_col,
                            centroid_col,
                        });
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if q_pos < anchor_len
                        && c_pos < centroid_len
                        && let (Ok(anchor_col), Ok(centroid_col)) =
                            (u16::try_from(q_pos), u16::try_from(c_pos))
                    {
                        pairs.push(AlignedColPair {
                            anchor_col,
                            centroid_col,
                        });
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
            DeltaOp::Insert { residues } => {
                c_pos += residues.len();
            }
        }
    }
    pairs
}

fn aligned_pairs_from_frame_projection(
    anchor_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<AlignedColPair> {
    let proj = FrameProjection::<Construct, CentroidCol>::build(anchor_residues, centroid_residues);
    let mut pairs = Vec::with_capacity(proj.aligned_pair_count());
    for q_idx in 0..anchor_residues.len() {
        if let Some(q0) = ConstructPos0::try_from_usize(q_idx)
            && let Some(c0) = proj.project_0based(q0)
            && let Ok(anchor_col) = u16::try_from(q_idx)
        {
            pairs.push(AlignedColPair {
                anchor_col,
                centroid_col: c0.get(),
            });
        }
    }
    pairs
}

/// Closed 1-byte identity band separating standard `MMseqs2` homology (`>= 25%` ID)
/// from Rost (1999) twilight-zone homology (`15..25%` ID, `INV-MSA-POOL-QUALITY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HitIdentityBand {
    StandardZone = 1,
    TwilightZone = 2,
}

const _: () = assert!(core::mem::size_of::<Option<HitIdentityBand>>() == 1);

impl HitIdentityBand {
    #[inline]
    const fn classify(hit: &TransitiveClusterHit, min_pct_id: u8) -> Option<Self> {
        let best_id = if hit.pct_id_to_query >= hit.pct_id_aligned {
            hit.pct_id_to_query
        } else {
            hit.pct_id_aligned
        };
        if best_id < min_pct_id {
            None
        } else if best_id >= POOLED_EPISTASIS_STANDARD_MIN_PCT_ID {
            Some(Self::StandardZone)
        } else {
            Some(Self::TwilightZone)
        }
    }
}

/// Canonical `MMseqs2` / `ColabFold` coverage policy for multi-cluster epistasis pooling
/// (`INV-POOL-COMPBIAS-COVM1-1`, Steinegger & Söding 2017; Mirdita et al. 2022).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PoolingCoveragePolicy {
    /// Domain-slice vault (`pfam_a`): target coverage `>= 50%` over at least `min(30, anchor_len)` columns.
    DomainSliceTarget,
    /// Full-length protein vault (`sprot`, `uniref30`, `envdb`): query coverage `>= 50%` (`cov_mode = 2`)
    /// OR target coverage `>= 50%` (`cov_mode = 1`) at canonical `MMseqs2` Karlin-Altschul `e_value <= 1e-3`
    /// (or `e_value <= 1e-5` and `bits/col >= 0.35` in the `15..25%` Rost twilight zone).
    FullLengthOrTargetDomain,
}

/// Per-hit paralog-safe homology density & reciprocal-coverage filter (`MMseqs2` Karlin-Altschul
/// `E <= 1e-3` standard / `E <= 1e-5` twilight, Hopf et al. 2017 `EVmutation` `bits/col` density,
/// database-addition monotone).
#[derive(Copy, Clone, Debug)]
struct PoolingParalogFilter {
    max_e_value: f64,
    twilight_max_e_value: f64,
    bidir_min_bits_per_col: f64,
    asymmetric_min_bits_per_col: f64,
    twilight_min_bits_per_col: f64,
    min_reciprocal_target_cov_pct: u8,
    high_conf_bits_per_col: f64,
}

impl Default for PoolingParalogFilter {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Closed 1-byte niche admission regime for `FullLengthProtein` pooled MSA hits
/// (`INV-POOL-COMPBIAS-COVM1-1`, `INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HitAdmissionRegime {
    StandardBidirectional = 1,
    StandardAsymmetricTarget = 2,
    ReciprocalQueryCover = 3,
    ExcisedDomainContained = 4,
}

const _: () = assert!(core::mem::size_of::<Option<HitAdmissionRegime>>() == 1);

impl PoolingParalogFilter {
    const DEFAULT: Self = Self {
        max_e_value: POOLED_EPISTASIS_TARGET_COV_MAX_EVALUE,
        twilight_max_e_value: POOLED_EPISTASIS_TWILIGHT_MAX_EVALUE,
        bidir_min_bits_per_col: POOLED_EPISTASIS_BIDIR_MIN_BITS_PER_COL,
        asymmetric_min_bits_per_col: POOLED_EPISTASIS_ASYMMETRIC_MIN_BITS_PER_COL,
        twilight_min_bits_per_col: POOLED_EPISTASIS_TWILIGHT_MIN_BITS_PER_COL,
        min_reciprocal_target_cov_pct: POOLED_EPISTASIS_MIN_RECIPROCAL_TARGET_COV_PCT,
        high_conf_bits_per_col: POOLED_EPISTASIS_HIGH_CONF_BITS_PER_COL,
    };

    #[inline]
    fn validated_bits_per_col(hit: &TransitiveClusterHit, max_e_value: f64) -> Option<f64> {
        if !hit.e_value.is_finite()
            || !hit.bit_score.is_finite()
            || hit.bit_score <= 0.0
            || hit.aln_len == 0
            || hit.e_value > max_e_value
        {
            return None;
        }
        let bits_per_col = f64::from(hit.bit_score) / f64::from(hit.aln_len);
        bits_per_col.is_finite().then_some(bits_per_col)
    }

    #[inline]
    fn classify_full_length_hit(
        self,
        hit: &TransitiveClusterHit,
        anchor_len: usize,
        band: HitIdentityBand,
    ) -> Option<HitAdmissionRegime> {
        let max_e = match band {
            HitIdentityBand::StandardZone => self.max_e_value,
            HitIdentityBand::TwilightZone => self.twilight_max_e_value,
        };
        let bits_per_col = Self::validated_bits_per_col(hit, max_e)?;
        let cov_q_ok = hit.cov_query >= POOLED_EPISTASIS_MIN_COVERAGE_PCT;
        let cov_t_ok = hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT;
        let min_contained_cols = POOLED_EPISTASIS_MIN_DOMAIN_ALIGNED_COLS.min(anchor_len);
        let is_excised_contained = anchor_len <= POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN
            && hit.cov_query >= POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT
            && (hit.aln_len as usize) >= min_contained_cols
            && bits_per_col >= POOLED_EPISTASIS_CONTAINED_MIN_BITS_PER_COL;

        if band == HitIdentityBand::TwilightZone {
            if bits_per_col < self.twilight_min_bits_per_col {
                return None;
            }
            if cov_q_ok && cov_t_ok {
                return Some(HitAdmissionRegime::StandardBidirectional);
            }
            if cov_t_ok {
                return Some(HitAdmissionRegime::StandardAsymmetricTarget);
            }
            if cov_q_ok
                && (hit.cov_target >= self.min_reciprocal_target_cov_pct
                    || bits_per_col >= self.high_conf_bits_per_col)
            {
                return Some(HitAdmissionRegime::ReciprocalQueryCover);
            }
            return None;
        }

        if cov_q_ok && cov_t_ok {
            return (bits_per_col >= self.bidir_min_bits_per_col)
                .then_some(HitAdmissionRegime::StandardBidirectional);
        }
        if bits_per_col < self.asymmetric_min_bits_per_col {
            return None;
        }
        if cov_t_ok {
            return Some(HitAdmissionRegime::StandardAsymmetricTarget);
        }
        if cov_q_ok
            && (hit.cov_target >= self.min_reciprocal_target_cov_pct
                || bits_per_col >= self.high_conf_bits_per_col)
        {
            return Some(HitAdmissionRegime::ReciprocalQueryCover);
        }
        is_excised_contained.then_some(HitAdmissionRegime::ExcisedDomainContained)
    }

    #[inline]
    fn admits_full_length_hit(
        self,
        hit: &TransitiveClusterHit,
        anchor_len: usize,
        band: HitIdentityBand,
    ) -> bool {
        self.classify_full_length_hit(hit, anchor_len, band)
            .is_some()
    }

    #[inline]
    fn admits_domain_slice_twilight_hit(self, hit: &TransitiveClusterHit) -> bool {
        Self::validated_bits_per_col(hit, self.twilight_max_e_value)
            .is_some_and(|bits_per_col| bits_per_col >= self.twilight_min_bits_per_col)
    }
}

/// Canonical engine-level admission guard for broad-superfamily domain fallback clusters
/// (e.g., `pfam_a_fallback`, `INV-MSA-POOL-QUALITY-1`).
///
/// Requires `pct_id_aligned >= 25%` (Rost 1999 twilight-zone floor), Karlin–Altschul
/// `e_value <= 1e-5`, Hopf et al. (2017) homology density `bits/col >= 0.35`, and
/// `>= 50%` query or target coverage. Fails closed on non-finite or zero-length inputs.
#[must_use]
pub fn admits_domain_fallback_hit(hit: &TransitiveClusterHit) -> bool {
    if hit.pct_id_aligned < POOLED_EPISTASIS_DOMAIN_FALLBACK_MIN_PCT_ID {
        return false;
    }
    let Some(bits_per_col) =
        PoolingParalogFilter::validated_bits_per_col(hit, POOLED_EPISTASIS_TWILIGHT_MAX_EVALUE)
    else {
        return false;
    };
    bits_per_col >= POOLED_EPISTASIS_TWILIGHT_MIN_BITS_PER_COL
        && (hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT
            || hit.cov_query >= POOLED_EPISTASIS_MIN_COVERAGE_PCT)
}

/// Strictly monotonic affine phylogenetic proximity multiplier in `[0.15, 1.00]`
/// for broad-superfamily domain fallback weighting (`INV-MSA-POOL-QUALITY-1`).
#[inline]
#[must_use]
pub fn subfamily_proximity_weight(identity_frac: f32) -> f32 {
    if !identity_frac.is_finite() {
        return 0.15;
    }
    0.15 + 0.85 * identity_frac.clamp(0.0, 1.0)
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Shared aligned column counts <= 4096 fit exactly in f32 mantissa"
)]
fn non_gap_identity_to_ref(row: &[u8], reference: &[u8]) -> f32 {
    let mut matches = 0u32;
    let mut shared = 0u32;
    for (&a, &b) in row.iter().zip(reference.iter()) {
        if a < FLAT_MSA_GAP_BYTE && b < FLAT_MSA_GAP_BYTE {
            shared += 1;
            matches += u32::from(a == b);
        }
    }
    if shared == 0 {
        0.0
    } else {
        (matches as f32) / (shared as f32)
    }
}

/// Closed coverage-symmetry tier for a pooled homologous cluster (`MMseqs2 cov_mode = 0` vs `1`,
/// `INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ClusterOrthologTier {
    /// Primary cluster or `StandardZone` (`>= 25%` ID) bidirectional full-length ortholog
    /// (`cov_query >= 50% && cov_target >= 50%`).
    BidirectionalOrtholog,
    /// Asymmetric / partial-domain hit (including `ExcisedDomainContained` multi-domain hosts) or
    /// twilight-zone (`15..25%` ID) hit. Strictly bounded by per-cluster cap (`<= 32` Pass-1 /
    /// `<= 48` Extended) in water-filling.
    AsymmetricDomainHit,
}

impl ClusterOrthologTier {
    #[inline]
    const fn from_hit(hit: &TransitiveClusterHit, _anchor_len: usize) -> Self {
        let best_id = if hit.pct_id_to_query >= hit.pct_id_aligned {
            hit.pct_id_to_query
        } else {
            hit.pct_id_aligned
        };
        if best_id < POOLED_EPISTASIS_STANDARD_MIN_PCT_ID {
            return Self::AsymmetricDomainHit;
        }
        let is_bidir = hit.cov_query >= POOLED_EPISTASIS_MIN_COVERAGE_PCT
            && hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT;
        if is_bidir {
            Self::BidirectionalOrtholog
        } else {
            Self::AsymmetricDomainHit
        }
    }

    #[inline]
    const fn waterfill_weight(self) -> usize {
        match self {
            Self::BidirectionalOrtholog => 2,
            Self::AsymmetricDomainHit => 1,
        }
    }
}

/// Closed policy governing per-cluster member quota allocation within the row cap.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ClusterQuotaPolicy {
    /// Rank-priority breadth-first water-filling across remaining clusters (`2x` weight &
    /// `min_per_cluster` floor for bidirectional full-length orthologs vs `1x` for asymmetric or
    /// twilight hits; `max_per_cluster` = `32` Pass-1 / `48` Extended; `ortholog_max` elevated to
    /// `512` strictly during shallow sparse-clade top-up when `n_rows < 512 && neff < 30.0`).
    AdaptiveBreadthFirst {
        min_per_cluster: usize,
        max_per_cluster: usize,
        ortholog_max: usize,
    },
    /// Explicit caller-specified per-cluster cap.
    FixedPerCluster(usize),
}

impl ClusterQuotaPolicy {
    #[inline]
    fn from_params(max_seqs_per_cluster: usize) -> Self {
        if max_seqs_per_cluster == POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER {
            Self::AdaptiveBreadthFirst {
                min_per_cluster: POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
                max_per_cluster: POOLED_EPISTASIS_ADAPTIVE_CLUSTER_CEILING,
                ortholog_max: POOLED_EPISTASIS_ADAPTIVE_CLUSTER_CEILING,
            }
        } else {
            Self::FixedPerCluster(max_seqs_per_cluster.max(1))
        }
    }

    #[inline]
    fn extended_from_params(max_seqs_per_cluster: usize) -> Self {
        if max_seqs_per_cluster == POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER {
            Self::AdaptiveBreadthFirst {
                min_per_cluster: POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
                max_per_cluster: POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING,
                ortholog_max: POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING,
            }
        } else {
            Self::FixedPerCluster(max_seqs_per_cluster.max(1))
        }
    }

    #[inline]
    fn sparse_clade_topup_from_params(max_seqs_per_cluster: usize) -> Self {
        if max_seqs_per_cluster == POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER {
            Self::AdaptiveBreadthFirst {
                min_per_cluster: POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
                max_per_cluster: POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING,
                ortholog_max: POOLED_EPISTASIS_SPARSE_CLADE_ORTHOLOG_CAP,
            }
        } else {
            Self::FixedPerCluster(max_seqs_per_cluster.max(1))
        }
    }

    #[inline]
    fn quota_for_cluster(
        self,
        remaining_budget: usize,
        remaining_weighted_plans: usize,
        tier: ClusterOrthologTier,
        is_close_ortholog: bool,
    ) -> usize {
        if remaining_budget == 0 || remaining_weighted_plans == 0 {
            return 0;
        }
        match self {
            Self::AdaptiveBreadthFirst {
                min_per_cluster,
                max_per_cluster,
                ortholog_max,
            } => {
                let w = tier.waterfill_weight();
                let min_q = match tier {
                    ClusterOrthologTier::BidirectionalOrtholog => min_per_cluster,
                    ClusterOrthologTier::AsymmetricDomainHit => (min_per_cluster / 2).max(2),
                };
                let upper =
                    if tier == ClusterOrthologTier::BidirectionalOrtholog && is_close_ortholog {
                        ortholog_max
                    } else {
                        max_per_cluster
                    };
                remaining_budget
                    .saturating_mul(w)
                    .div_ceil(remaining_weighted_plans)
                    .clamp(min_q, upper)
                    .min(remaining_budget)
            }
            Self::FixedPerCluster(cap) => cap.min(remaining_budget),
        }
    }
}

/// Computes capacity-aware, rank-priority per-cluster quotas: preserves exact rank-order
/// breadth-first floors (`min_q = 4/2`, `max = 32/48`) on normal multi-cluster pools, and
/// redistributes unused budget up to `ortholog_max` (`512`) strictly for close (`>= 50%` ID)
/// `BidirectionalOrtholog` clusters during shallow sparse-clade top-up while keeping
/// `AsymmetricDomainHit` and distant paralogs strictly capped at `<= 32` / `<= 48`
/// (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
fn compute_waterfill_cluster_quotas(
    tiers: &[ClusterOrthologTier],
    is_close_ortholog: &[bool],
    effective_member_counts: &[usize],
    budget: usize,
    policy: ClusterQuotaPolicy,
) -> Vec<usize> {
    let k = tiers
        .len()
        .min(effective_member_counts.len())
        .min(is_close_ortholog.len());
    let mut quotas = vec![0usize; k];
    if k == 0 || budget == 0 {
        return quotas;
    }
    let mut rem_budget = budget;
    let mut rem_weight: usize = (0..k).map(|i| tiers[i].waterfill_weight()).sum();
    for i in 0..k {
        if rem_budget == 0 || rem_weight == 0 {
            break;
        }
        let q_policy =
            policy.quota_for_cluster(rem_budget, rem_weight, tiers[i], is_close_ortholog[i]);
        let q = q_policy.min(effective_member_counts[i]).min(rem_budget);
        quotas[i] = q;
        rem_budget = rem_budget.saturating_sub(q);
        rem_weight = rem_weight.saturating_sub(tiers[i].waterfill_weight());
    }
    if let ClusterQuotaPolicy::AdaptiveBreadthFirst {
        max_per_cluster,
        ortholog_max,
        ..
    } = policy
        && ortholog_max > max_per_cluster
        && rem_budget > 0
    {
        for i in 0..k {
            if rem_budget == 0 {
                break;
            }
            if tiers[i] == ClusterOrthologTier::BidirectionalOrtholog && is_close_ortholog[i] {
                let cap = effective_member_counts[i].min(ortholog_max);
                let add = cap.saturating_sub(quotas[i]).min(rem_budget);
                quotas[i] += add;
                rem_budget -= add;
            }
        }
    }
    quotas
}

/// Closed outcome ADT of conditional excised-domain containment expansion into multi-domain hosts
/// (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
enum ExcisedDomainSearchOutcome {
    NotApplicable,
    SufficientAfterStandardPass1 { pass1_neff: f32 },
    ExpandedMultiDomainHosts { added_clusters: usize },
}

/// Closed outcome ADT of conditional Pass-1 / Pass-2 `QueryPssmProfile` pooling orchestration.
#[derive(Copy, Clone, Debug, PartialEq)]
enum PoolingPassOutcome {
    SkippedByPolicy {
        pass1_neff: f32,
    },
    SufficientAfterPass1 {
        pass1_neff: f32,
    },
    ExpandedWithPssmPass2 {
        pass1_neff: f32,
        pass2_neff: f32,
        added_clusters: usize,
    },
}

impl PoolingCoveragePolicy {
    #[inline]
    const fn for_entity_kind(entity_kind: VaultEntityKind) -> Self {
        match entity_kind {
            VaultEntityKind::DomainSlice => Self::DomainSliceTarget,
            VaultEntityKind::FullLengthProtein => Self::FullLengthOrTargetDomain,
        }
    }

    #[inline]
    fn admits_hit(
        self,
        hit: &TransitiveClusterHit,
        anchor_len: usize,
        min_pct_id: u8,
        paralog_filter: PoolingParalogFilter,
    ) -> bool {
        let Some(band) = HitIdentityBand::classify(hit, min_pct_id) else {
            return false;
        };
        match self {
            Self::DomainSliceTarget => {
                let min_cols = POOLED_EPISTASIS_MIN_DOMAIN_ALIGNED_COLS.min(anchor_len);
                let aligned_q_cols = usize::from(
                    hit.query_span
                        .end_1based()
                        .saturating_sub(hit.query_span.start_1based())
                        .saturating_add(1),
                );
                let base_ok = hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT
                    && aligned_q_cols >= min_cols;
                base_ok
                    && (band == HitIdentityBand::StandardZone
                        || paralog_filter.admits_domain_slice_twilight_hit(hit))
            }
            Self::FullLengthOrTargetDomain => {
                paralog_filter.admits_full_length_hit(hit, anchor_len, band)
            }
        }
    }
}

fn hit_passes_pooling_coverage_with_filter(
    hit: &TransitiveClusterHit,
    entity_kind: VaultEntityKind,
    anchor_len: usize,
    min_pct_id: u8,
    paralog_filter: PoolingParalogFilter,
) -> bool {
    PoolingCoveragePolicy::for_entity_kind(entity_kind).admits_hit(
        hit,
        anchor_len,
        min_pct_id,
        paralog_filter,
    )
}

#[cfg(test)]
fn hit_passes_pooling_coverage(
    hit: &TransitiveClusterHit,
    entity_kind: VaultEntityKind,
    anchor_len: usize,
) -> bool {
    hit_passes_pooling_coverage_with_filter(
        hit,
        entity_kind,
        anchor_len,
        POOLED_EPISTASIS_MIN_CENTROID_PCT_ID,
        PoolingParalogFilter::DEFAULT,
    )
}

/// Deterministically selects up to `cap` maximally `%id`-spread members from a cluster:
/// always includes the cluster centroid (`meta.first_seq_id`) first when eligible, then sorts
/// a bounded `<= 512` candidate pool by `(pct_id_to_centroid ASC, seq_id ASC)` via $O(1)$
/// `mmap` `seq_dir` lookups and picks across evenly spaced divergence strata.
pub(crate) fn select_diverse_cluster_member_ids(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
    meta: &pvault_core::types::RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    cap: usize,
) -> Vec<u32> {
    select_diverse_cluster_member_ids_with_pin(view, cluster_id, meta, filtered_seqs, None, cap)
}

fn select_diverse_cluster_member_ids_with_pin(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
    meta: &pvault_core::types::RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    pinned_seq_id: Option<SeqId>,
    cap: usize,
) -> Vec<u32> {
    if cap == 0 {
        return Vec::new();
    }
    let seq_range = meta.seq_id_range();
    let eligible_pin =
        super::epistasis::eligible_pinned_seq_id(&seq_range, filtered_seqs, pinned_seq_id);
    let pool_cap = cap.max(512);
    let mut candidates: Vec<u32> = if let Some(bm) = filtered_seqs {
        let all: Vec<u32> = bm.range(seq_range).collect();
        if all.len() <= pool_cap {
            all
        } else {
            (0..pool_cap)
                .map(|s| all[(s * all.len()) / pool_cap])
                .collect()
        }
    } else {
        let count = seq_range.len();
        if count <= pool_cap {
            seq_range.collect()
        } else {
            (0..pool_cap)
                .map(|s| {
                    let off = u32::try_from((s * count) / pool_cap).unwrap_or(0);
                    seq_range.start + off
                })
                .collect()
        }
    };
    if let Some(pin_raw) = eligible_pin
        && !candidates.contains(&pin_raw)
    {
        if candidates.len() >= cap && candidates.len() >= 2 {
            candidates.pop();
        }
        candidates.push(pin_raw);
    }
    if candidates.len() <= cap {
        return candidates;
    }

    let seq_dir = view.seq_dir();
    let mut selected = Vec::with_capacity(cap);
    let mut non_centroids: Vec<(u8, u32)> = Vec::with_capacity(candidates.len());
    let mut pinned_deferred: Option<u32> = None;
    for raw_id in candidates {
        if raw_id == meta.first_seq_id {
            selected.push(raw_id);
        } else if eligible_pin == Some(raw_id) {
            pinned_deferred = Some(raw_id);
        } else {
            let pct = SeqId::new(raw_id)
                .and_then(|sid| seq_dir.member_delta_attrs(sid, cluster_id, meta.first_seq_id))
                .map_or(100, |(_, pct_id, _)| pct_id);
            non_centroids.push((pct, raw_id));
        }
    }
    if let Some(pin_raw) = pinned_deferred
        && selected.len() < cap
    {
        selected.push(pin_raw);
    }
    let rem = cap.saturating_sub(selected.len());
    if rem == 0 || non_centroids.is_empty() {
        selected.truncate(cap);
        return selected;
    }
    non_centroids.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let m = non_centroids.len();
    if m <= rem {
        selected.extend(non_centroids.into_iter().map(|(_, id)| id));
        return selected;
    }
    // Descending `%id` stratification across `[0 ..= 90% of (m - 1)]`: always retains the closest
    // non-centroid homolog (`idx = 0`, preserving Band-1 >=90% parent anchoring) while spanning
    // diverse evolutionary strata and excluding the single most divergent misaligned tail outlier.
    if rem == 1 {
        selected.push(non_centroids[0].1);
        return selected;
    }
    let span = (((m - 1) * 9) / 10).max(rem - 1).min(m - 1);
    for s in 0..rem {
        let idx = (s * span) / (rem - 1);
        selected.push(non_centroids[idx].1);
    }
    selected
}

struct PooledClusterPlan {
    cluster_id: ClusterId,
    aligned_pairs: Vec<AlignedColPair>,
    ortholog_tier: ClusterOrthologTier,
    is_close_ortholog: bool,
    member_count: u32,
}

#[derive(Copy, Clone, Debug)]
struct HitAdmissionScope {
    entity_kind: VaultEntityKind,
    anchor_len: usize,
    min_pct_id: u8,
    max_clusters: usize,
    paralog_filter: PoolingParalogFilter,
}

fn append_hits_to_plans(
    hits: &[TransitiveClusterHit],
    scope: HitAdmissionScope,
    seen_cids: &mut Vec<u32>,
    plans: &mut Vec<PooledClusterPlan>,
    admitted_hits: &mut Vec<TransitiveClusterHit>,
) -> usize {
    let mut added = 0usize;
    for hit in hits {
        if plans.len() >= scope.max_clusters {
            break;
        }
        if seen_cids.contains(&hit.cluster_id.get()) {
            continue;
        }
        if !hit_passes_pooling_coverage_with_filter(
            hit,
            scope.entity_kind,
            scope.anchor_len,
            scope.min_pct_id,
            scope.paralog_filter,
        ) {
            continue;
        }
        let pairs = aligned_pairs_from_query_delta(
            &hit.query_to_centroid,
            scope.anchor_len,
            usize::from(hit.centroid_len),
        );
        if pairs.is_empty() {
            continue;
        }
        seen_cids.push(hit.cluster_id.get());
        let best_id = hit.pct_id_to_query.max(hit.pct_id_aligned);
        plans.push(PooledClusterPlan {
            cluster_id: hit.cluster_id,
            aligned_pairs: pairs,
            ortholog_tier: ClusterOrthologTier::from_hit(hit, scope.anchor_len),
            is_close_ortholog: best_id >= POOLED_EPISTASIS_CLOSE_ORTHOLOG_MIN_PCT_ID,
            member_count: hit.member_count.max(1),
        });
        admitted_hits.push(hit.clone());
        added += 1;
    }
    added
}

#[inline]
const fn explicit_centroid_len_policy(
    bounds: Option<HostLenBounds>,
) -> crate::reader::CentroidLengthPolicy {
    match bounds {
        Some(HostLenBounds { min_len, max_len }) => {
            crate::reader::CentroidLengthPolicy::ExplicitBounds { min_len, max_len }
        }
        None => crate::reader::CentroidLengthPolicy::StrictNativeBounds,
    }
}

#[inline]
fn filter_masks_match(a: Option<&RoaringBitmap>, b: Option<&RoaringBitmap>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(lhs), Some(rhs)) => core::ptr::eq(lhs, rhs) || lhs == rhs,
        (Some(_), None) | (None, Some(_)) => false,
    }
}

fn eligible_precomputed_primary_hits<'a, S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &'a PooledEpistasisParams<'a>,
    explicit_bounds: Option<HostLenBounds>,
) -> Option<&'a [TransitiveClusterHit]> {
    if explicit_bounds.is_some() {
        return None;
    }
    let seed = params.precomputed_primary_hits?;
    if seed.hits.is_empty()
        || seed.vault_fingerprint != VaultIdentityFingerprint::from_reader(reader)
        || seed.query_residues != anchor_residues
        || !filter_masks_match(seed.filtered_seqs, params.filtered_seqs)
    {
        return None;
    }
    Some(seed.hits)
}

fn collect_pass1_pooled_plans<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    explicit_bounds: Option<HostLenBounds>,
) -> (Vec<PooledClusterPlan>, Vec<u32>, Vec<TransitiveClusterHit>) {
    let entity_kind = reader.entity_kind();
    let max_clusters = params.max_clusters.max(1);
    let mut primary_plan: Option<(PooledClusterPlan, bool)> = None;

    if let Some(primary_cid) = params.primary_cluster_id
        && let Ok(profile) = reader.unpack_centroid_profile(primary_cid)
    {
        let exact_centroid = anchor_residues == profile.residues.as_slice();
        let pairs = aligned_pairs_from_frame_projection(anchor_residues, &profile.residues);
        if !pairs.is_empty() {
            let meta_opt = reader.index_view().cluster_meta(primary_cid);
            let member_count = meta_opt.map_or(1, |m| m.member_count.max(1));
            let primary_admitted = exact_centroid
                && meta_opt.is_some_and(|m| {
                    params
                        .filtered_seqs
                        .is_none_or(|bm| bm.range_cardinality(m.seq_id_range()) > 0)
                });
            primary_plan = Some((
                PooledClusterPlan {
                    cluster_id: primary_cid,
                    aligned_pairs: pairs,
                    ortholog_tier: ClusterOrthologTier::BidirectionalOrtholog,
                    is_close_ortholog: true,
                    member_count,
                },
                primary_admitted,
            ));
        }
    }

    let prefilter_mode = if params.pass2_policy.uses_fast_pass1_prefilter() {
        PoolingPass1PrefilterMode::Pass1OnlyMmseqsPssm3MerAdaptive
    } else {
        PoolingPass1PrefilterMode::ExactQueryKmerFull
    };
    let max_e_value = if params.pass2_policy.uses_fast_pass1_prefilter()
        && entity_kind == VaultEntityKind::FullLengthProtein
    {
        EValueThreshold::new(POOLED_EPISTASIS_TARGET_COV_MAX_EVALUE)
    } else {
        EValueThreshold::new(1e-2)
    };
    let search_params = HomologSearchParams {
        min_pct_id: params.min_centroid_pct_id,
        min_cov: 0,
        max_e_value,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        candidate_seqs: params.filtered_seqs,
        centroid_len_policy: explicit_centroid_len_policy(explicit_bounds),
        ..HomologSearchParams::default()
    };
    let exact_primary_anchor_cid = primary_plan
        .as_ref()
        .and_then(|(plan, admitted)| admitted.then_some(plan.cluster_id));
    let precomputed_hits =
        eligible_precomputed_primary_hits(reader, anchor_residues, params, explicit_bounds);
    let hits = run_pooling_pass1_search(
        reader,
        anchor_residues,
        &PoolingPass1SearchSpec {
            search_params: &search_params,
            prefilter_mode,
            exact_primary_anchor_cid,
            precomputed_hits,
        },
    );

    let mut plans = Vec::with_capacity(max_clusters.min(hits.len().saturating_add(1)));
    let mut seen_cids: Vec<u32> = Vec::with_capacity(max_clusters);
    let mut admitted_hits: Vec<TransitiveClusterHit> = Vec::with_capacity(hits.len().min(64));

    if let Some((plan, _)) = primary_plan {
        seen_cids.push(plan.cluster_id.get());
        plans.push(plan);
    }

    let scope = HitAdmissionScope {
        entity_kind,
        anchor_len: anchor_residues.len(),
        min_pct_id: params.min_centroid_pct_id,
        max_clusters,
        paralog_filter: PoolingParalogFilter::DEFAULT,
    };
    let _ = append_hits_to_plans(&hits, scope, &mut seen_cids, &mut plans, &mut admitted_hits);
    (plans, seen_cids, admitted_hits)
}

#[cfg(test)]
fn collect_pooled_cluster_plans<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> Vec<PooledClusterPlan> {
    collect_pass1_pooled_plans(reader, anchor_residues, params, None).0
}

fn expand_plans_with_pssm_pass2<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    pass1_hits: &[TransitiveClusterHit],
    explicit_bounds: Option<HostLenBounds>,
    seen_cids: &mut Vec<u32>,
    plans: &mut Vec<PooledClusterPlan>,
) -> usize {
    let max_clusters = params.max_clusters.max(1);
    if plans.len() >= max_clusters {
        return 0;
    }
    let seeds = reader.extract_seed_centroids(anchor_residues, pass1_hits, 64);
    let pass_mode = if pass1_hits.len() < 256 {
        HomologSearchPassMode::TwoPassAdaptive
    } else {
        HomologSearchPassMode::TwoPassForced
    };
    let pass2_params = HomologSearchParams {
        min_pct_id: params.min_centroid_pct_id,
        min_cov: 0,
        max_e_value: EValueThreshold::new(1e-3),
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode,
        candidate_seqs: params.filtered_seqs,
        external_seed_centroids: &seeds,
        centroid_len_policy: explicit_centroid_len_policy(explicit_bounds),
        ..HomologSearchParams::default()
    };
    let pass2_hits = reader.search_homologous_clusters_with_params(anchor_residues, &pass2_params);
    let mut extra_hits = Vec::new();
    let scope = HitAdmissionScope {
        entity_kind: reader.entity_kind(),
        anchor_len: anchor_residues.len(),
        min_pct_id: params.min_centroid_pct_id,
        max_clusters,
        paralog_filter: PoolingParalogFilter::DEFAULT,
    };
    append_hits_to_plans(&pass2_hits, scope, seen_cids, plans, &mut extra_hits)
}

#[inline]
fn extended_pool_max_rows(l_cols: usize) -> usize {
    (POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES / l_cols.max(1))
        .clamp(128, POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS)
}

#[inline]
fn csr_ins_slice<'a>(
    offsets: &[u32],
    events: &'a [(u16, u32)],
    row_idx: usize,
) -> &'a [(u16, u32)] {
    let start = offsets.get(row_idx).copied().unwrap_or(0) as usize;
    let end = offsets.get(row_idx + 1).copied().unwrap_or(0) as usize;
    if start <= end && end <= events.len() {
        &events[start..end]
    } else {
        &[]
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Quantized p-distance in [0, 1_000_000] fits strictly in u32"
)]
fn quantized_p_dist_to_ref(row: &[u8], reference: &[u8]) -> u32 {
    let mut mismatches = 0u64;
    let mut shared = 0u64;
    for (&a, &b) in row.iter().zip(reference.iter()) {
        if a < FLAT_MSA_GAP_BYTE && b < FLAT_MSA_GAP_BYTE {
            shared += 1;
            mismatches += u64::from(a != b);
        }
    }
    (mismatches * 1_000_000)
        .checked_div(shared)
        .map_or(1_000_000, |v| v as u32)
}

#[inline]
fn fnv1a_64_row_and_ins(row: &[u8], ins: &[(u16, u32)]) -> u64 {
    let mut hash = pvault_core::hash::Fnv1a64::new();
    hash.update_bytes(row);
    hash.update_byte(0xff);
    for &(col, len) in ins {
        hash.update_u16_le(col);
        hash.update_u32_le(len);
    }
    hash.finish()
}

struct StratifyRowsInput<'a> {
    flat_msa: &'a [u8],
    l_cols: usize,
    n_rows: usize,
    row_ins_offsets: &'a [u32],
    row_ins_events: &'a [(u16, u32)],
    reference_row: &'a [u8],
    has_pinned_row0: bool,
    /// Optional non-centroid row index (`r < n_rows`, distinct from row `0` when `has_pinned_row0`)
    /// preserved across compaction and `1,024`-row stratification (`INV-W3B-MSA-PINNED-SEQID-5`).
    pinned_extra_row: Option<usize>,
    target_rows: usize,
}

/// Strictly intrinsic, insertion-aware, permutation-invariant `n_rows -> target_rows` stratification.
///
/// Sorts non-pinned candidate rows exclusively by intrinsic content
/// `(quantized_p_dist_to_ref_u32, fnv1a_hash_u64, row_bytes_slice, row_ins_slice)` (zero dependence
/// on input row index) and selects evenly strided representatives via `(s * m) / target_cands`,
/// preserving row `0` (when `has_pinned_row0`) and `pinned_extra_row` within `<= target_rows`.
fn select_stratified_row_indices(input: &StratifyRowsInput<'_>) -> Vec<usize> {
    if input.target_rows == 0 || input.n_rows == 0 {
        return Vec::new();
    }
    if input.n_rows <= input.target_rows {
        return (0..input.n_rows).collect();
    }
    let start_cand = usize::from(input.has_pinned_row0);
    let extra_pin = input
        .pinned_extra_row
        .filter(|&r| r >= start_cand && r < input.n_rows && input.target_rows > start_cand);
    let pinned_total = start_cand + usize::from(extra_pin.is_some());
    let target_cands = input.target_rows.saturating_sub(pinned_total);
    let mut cands: Vec<(u32, u64, usize)> =
        Vec::with_capacity(input.n_rows.saturating_sub(pinned_total));
    for r in start_cand..input.n_rows {
        if extra_pin == Some(r) {
            continue;
        }
        let row_bytes = &input.flat_msa[r * input.l_cols..(r + 1) * input.l_cols];
        let row_ins = csr_ins_slice(input.row_ins_offsets, input.row_ins_events, r);
        let dist_q = quantized_p_dist_to_ref(row_bytes, input.reference_row);
        let hash = fnv1a_64_row_and_ins(row_bytes, row_ins);
        cands.push((dist_q, hash, r));
    }
    cands.sort_unstable_by(|&(da, ha, ra), &(db, hb, rb)| {
        da.cmp(&db)
            .then_with(|| ha.cmp(&hb))
            .then_with(|| {
                let bytes_a = &input.flat_msa[ra * input.l_cols..(ra + 1) * input.l_cols];
                let bytes_b = &input.flat_msa[rb * input.l_cols..(rb + 1) * input.l_cols];
                bytes_a.cmp(bytes_b)
            })
            .then_with(|| {
                let ins_a = csr_ins_slice(input.row_ins_offsets, input.row_ins_events, ra);
                let ins_b = csr_ins_slice(input.row_ins_offsets, input.row_ins_events, rb);
                ins_a.cmp(ins_b)
            })
    });
    let mut selected = Vec::with_capacity(input.target_rows);
    if input.has_pinned_row0 {
        selected.push(0);
    }
    if let Some(pin_r) = extra_pin {
        selected.push(pin_r);
    }
    let m = cands.len();
    if target_cands > 0 && m > 0 {
        if m <= target_cands {
            selected.extend(cands.into_iter().map(|(_, _, r)| r));
        } else {
            for s in 0..target_cands {
                let idx = (s * m) / target_cands;
                selected.push(cands[idx].2);
            }
        }
    }
    selected
}

struct FlatMsaBuilder {
    l_cols: usize,
    quota_policy: ClusterQuotaPolicy,
    max_total_rows: usize,
    entity_kind: VaultEntityKind,
    flat_msa: Vec<u8>,
    /// Unconditional flat 1D CSR per-row insertion offsets (`len() == n_rows + 1`, `INV-S3A-3`).
    row_ins_offsets: Vec<u32>,
    /// Flat 1D CSR per-row insertion events `(col_u16, total_len)` sorted ascending by `col_u16`.
    row_ins_events: Vec<(u16, u32)>,
    n_rows: usize,
    pinned_primary_member: Option<(ClusterId, SeqId)>,
    pinned_parent_row: Option<usize>,
}

impl FlatMsaBuilder {
    fn new(l_cols: usize, quota_policy: ClusterQuotaPolicy, entity_kind: VaultEntityKind) -> Self {
        let max_total_rows = (POOLED_EPISTASIS_MATRIX_BUDGET_BYTES / l_cols.max(1))
            .clamp(128, POOLED_EPISTASIS_PASS1_MAX_ROWS);
        Self::new_with_row_cap(l_cols, max_total_rows, quota_policy, entity_kind)
    }

    fn new_extended(
        l_cols: usize,
        quota_policy: ClusterQuotaPolicy,
        entity_kind: VaultEntityKind,
    ) -> Self {
        Self::new_with_row_cap(
            l_cols,
            extended_pool_max_rows(l_cols),
            quota_policy,
            entity_kind,
        )
    }

    fn new_with_row_cap(
        l_cols: usize,
        max_total_rows: usize,
        quota_policy: ClusterQuotaPolicy,
        entity_kind: VaultEntityKind,
    ) -> Self {
        let mut row_ins_offsets = Vec::with_capacity(max_total_rows.min(256) + 1);
        row_ins_offsets.push(0);
        Self {
            l_cols,
            quota_policy,
            max_total_rows,
            entity_kind,
            flat_msa: Vec::with_capacity(max_total_rows.min(256) * l_cols),
            row_ins_offsets,
            row_ins_events: Vec::new(),
            n_rows: 0,
            pinned_primary_member: None,
            pinned_parent_row: None,
        }
    }

    #[inline]
    fn with_pinned_primary_member(mut self, pin: Option<(ClusterId, SeqId)>) -> Self {
        self.pinned_primary_member = pin;
        self
    }

    #[inline]
    fn min_row_non_gap_for_plan(&self, aligned_cols: usize) -> usize {
        match self.entity_kind {
            VaultEntityKind::DomainSlice => 15.min(self.l_cols),
            VaultEntityKind::FullLengthProtein => {
                (self.l_cols / 4).min(aligned_cols.div_ceil(2)).max(1)
            }
        }
    }

    fn push_row_with_insertions(&mut self, row: &[u8], sorted_ins: &[(u16, u32)]) {
        self.flat_msa.extend_from_slice(row);
        self.row_ins_events.extend_from_slice(sorted_ins);
        let end_off = u32::try_from(self.row_ins_events.len()).unwrap_or(u32::MAX);
        self.row_ins_offsets.push(end_off);
        self.n_rows += 1;
    }

    fn push_anchor_row(&mut self, anchor_residues: &[Residue]) {
        let mut non_gap = 0usize;
        let start_len = self.flat_msa.len();
        for &res in anchor_residues {
            let b = res.as_u8();
            if b < FLAT_MSA_GAP_BYTE {
                self.flat_msa.push(b);
                non_gap += 1;
            } else {
                self.flat_msa.push(FLAT_MSA_GAP_BYTE);
            }
        }
        if non_gap > 0 {
            let end_off = u32::try_from(self.row_ins_events.len()).unwrap_or(u32::MAX);
            self.row_ins_offsets.push(end_off);
            self.n_rows += 1;
        } else {
            self.flat_msa.truncate(start_len);
        }
    }

    fn reduce_col_ins_counts(&self, selected_rows: Option<&[usize]>) -> Vec<ColumnInsertionCounts> {
        let mut col_ins = vec![ColumnInsertionCounts::default(); self.l_cols];
        let mut accumulate_row = |r: usize| {
            for &(col_u16, total_len) in
                csr_ins_slice(&self.row_ins_offsets, &self.row_ins_events, r)
            {
                if let Some(slot) = col_ins.get_mut(usize::from(col_u16)) {
                    slot.record_event(total_len);
                }
            }
        };
        if let Some(rows) = selected_rows {
            for &r in rows {
                accumulate_row(r);
            }
        } else {
            for r in 0..self.n_rows {
                accumulate_row(r);
            }
        }
        col_ins
    }

    fn compact_to_target_rows(
        &mut self,
        reference_row: &[u8],
        has_pinned_row0: bool,
        target_rows: usize,
    ) {
        if self.n_rows <= target_rows {
            return;
        }
        let selected = select_stratified_row_indices(&StratifyRowsInput {
            flat_msa: &self.flat_msa,
            l_cols: self.l_cols,
            n_rows: self.n_rows,
            row_ins_offsets: &self.row_ins_offsets,
            row_ins_events: &self.row_ins_events,
            reference_row,
            has_pinned_row0,
            pinned_extra_row: self.pinned_parent_row,
            target_rows,
        });
        let old_pin = self.pinned_parent_row;
        let mut new_pin = None;
        let mut new_flat = Vec::with_capacity(selected.len() * self.l_cols);
        let mut new_offsets = Vec::with_capacity(selected.len() + 1);
        new_offsets.push(0u32);
        let mut new_events = Vec::with_capacity(self.row_ins_events.len());
        for (new_idx, r) in selected.into_iter().enumerate() {
            if old_pin == Some(r) {
                new_pin = Some(new_idx);
            }
            new_flat.extend_from_slice(&self.flat_msa[r * self.l_cols..(r + 1) * self.l_cols]);
            new_events.extend_from_slice(csr_ins_slice(
                &self.row_ins_offsets,
                &self.row_ins_events,
                r,
            ));
            new_offsets.push(u32::try_from(new_events.len()).unwrap_or(u32::MAX));
        }
        self.n_rows = new_offsets.len().saturating_sub(1);
        self.flat_msa = new_flat;
        self.row_ins_offsets = new_offsets;
        self.row_ins_events = new_events;
        self.pinned_parent_row = new_pin;
    }

    fn append_from_staged(&mut self, staged: &Self) {
        for r in 0..staged.n_rows {
            if self.n_rows >= self.max_total_rows {
                break;
            }
            let row = &staged.flat_msa[r * staged.l_cols..(r + 1) * staged.l_cols];
            let ins = csr_ins_slice(&staged.row_ins_offsets, &staged.row_ins_events, r);
            self.push_row_with_insertions(row, ins);
        }
    }
}

/// Collects and canonically sorts per-row projected internal insertions (`(col_u16, total_len)`
/// ascending by `col_u16`, deduplicated per row so `ins_open_rows <= sampled_rows`, `INV-S3A-3`).
fn collect_projected_row_insertions(
    plan: &PooledClusterPlan,
    c_to_q: &[u16],
    member_col_bytes: &[u8],
    committed_ins: &[(usize, u32)],
    last_mapped_q: usize,
    row_ins_scratch: &mut Vec<(u16, u32)>,
) {
    row_ins_scratch.clear();
    let add_event = |scratch: &mut Vec<(u16, u32)>, q_col: usize, len: u32| {
        if len == 0 || q_col >= last_mapped_q {
            return;
        }
        let Ok(q_u16) = u16::try_from(q_col) else {
            return;
        };
        if let Some(existing) = scratch.iter_mut().find(|e| e.0 == q_u16) {
            existing.1 = existing.1.saturating_add(len);
        } else {
            scratch.push((q_u16, len));
        }
    };

    // 1. Member-relative insertions inside the centroid frame projected onto anchor columns.
    for &(left_c_col, ins_len) in committed_ins {
        if let Some(&q_u16) = c_to_q.get(left_c_col)
            && q_u16 != u16::MAX
        {
            add_event(row_ins_scratch, usize::from(q_u16), ins_len);
        }
    }

    // 2. Centroid-relative internal insertions between consecutive aligned anchor columns.
    for pair_win in plan.aligned_pairs.windows(2) {
        let q0 = usize::from(pair_win[0].anchor_col);
        let c0 = usize::from(pair_win[0].centroid_col);
        let c1 = usize::from(pair_win[1].centroid_col);
        if c1 > c0 + 1 && q0 < last_mapped_q {
            let mut extra = 0u32;
            for &b in member_col_bytes.iter().take(c1).skip(c0 + 1) {
                extra += u32::from(b < FLAT_MSA_GAP_BYTE);
            }
            add_event(row_ins_scratch, q0, extra);
        }
    }

    row_ins_scratch.sort_unstable_by_key(|&(col, _)| col);
}

/// Reusable scratch buffers for single-cluster member decode & insertion projection.
struct PoolMemberScratch {
    col_bytes_buf: Vec<u8>,
    pending_ins: Vec<(usize, u32)>,
    committed_ins: Vec<(usize, u32)>,
    row_ins: Vec<(u16, u32)>,
    scratch_row: Vec<u8>,
}

impl PoolMemberScratch {
    fn new(c_len: usize, l_cols: usize) -> Self {
        Self {
            col_bytes_buf: vec![CENTROID_GAP_BYTE; c_len],
            pending_ins: Vec::new(),
            committed_ins: Vec::new(),
            row_ins: Vec::new(),
            scratch_row: vec![FLAT_MSA_GAP_BYTE; l_cols],
        }
    }
}

/// Immutable per-cluster decode environment for [`FlatMsaBuilder::append_member_row`].
struct PoolClusterDecodeCtx<'a> {
    plan: &'a PooledClusterPlan,
    profile: &'a crate::reader::CentroidProfile,
    centroid_bytes: &'a [u8],
    c_to_q: &'a [u16],
    block_bytes: &'a [u8],
    tables: &'a pvault_codec::tables::FrozenStaticCdfTables,
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
}

impl FlatMsaBuilder {
    fn append_member_row(
        &mut self,
        ctx: &PoolClusterDecodeCtx<'_>,
        entry: pvault_core::types::RawSeqEntry,
        role: ClusterMemberRole,
        scratch: &mut PoolMemberScratch,
    ) -> bool {
        scratch.scratch_row.fill(FLAT_MSA_GAP_BYTE);
        scratch.committed_ins.clear();
        scratch.row_ins.clear();
        let mut non_gap_mapped = 0usize;
        let mut last_mapped_q = 0usize;

        let member_slice: &[u8] = match role {
            ClusterMemberRole::Centroid => {
                for &pair in &ctx.plan.aligned_pairs {
                    if let Some(&res) = ctx.profile.residues.get(usize::from(pair.centroid_col)) {
                        let b = res.as_u8();
                        if b < FLAT_MSA_GAP_BYTE {
                            let qi = usize::from(pair.anchor_col);
                            scratch.scratch_row[qi] = b;
                            non_gap_mapped += 1;
                            last_mapped_q = last_mapped_q.max(qi);
                        }
                    }
                }
                ctx.centroid_bytes
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let Some(rec) = role.slice_from_block(ctx.block_bytes) else {
                    return false;
                };
                let dctx = DeltaDecodeContext {
                    tables: ctx.tables,
                    luts: ctx.luts,
                    centroid: &ctx.profile.residues,
                    col_entropy_bins: &ctx.profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if decode_record_cols_and_insertions(
                    &dctx,
                    rec,
                    &mut scratch.col_bytes_buf,
                    &mut scratch.pending_ins,
                    &mut scratch.committed_ins,
                )
                .is_err()
                {
                    return false;
                }
                for &pair in &ctx.plan.aligned_pairs {
                    if let Some(&b) = scratch.col_bytes_buf.get(usize::from(pair.centroid_col))
                        && b < FLAT_MSA_GAP_BYTE
                    {
                        let qi = usize::from(pair.anchor_col);
                        scratch.scratch_row[qi] = b;
                        non_gap_mapped += 1;
                        last_mapped_q = last_mapped_q.max(qi);
                    }
                }
                &scratch.col_bytes_buf
            }
        };

        let min_row_non_gap = self.min_row_non_gap_for_plan(ctx.plan.aligned_pairs.len());
        if non_gap_mapped < min_row_non_gap {
            return false;
        }
        if non_gap_mapped >= 2 {
            collect_projected_row_insertions(
                ctx.plan,
                ctx.c_to_q,
                member_slice,
                &scratch.committed_ins,
                last_mapped_q,
                &mut scratch.row_ins,
            );
        }
        self.push_row_with_insertions(&scratch.scratch_row, &scratch.row_ins);
        true
    }

    fn append_cluster_rows_with_sampled<S: VaultStorage>(
        &mut self,
        reader: &VaultReader<S>,
        plan: &PooledClusterPlan,
        sampled_ids: &[u32],
    ) -> usize {
        if sampled_ids.is_empty() || self.n_rows >= self.max_total_rows {
            return 0;
        }
        let view = reader.index_view();
        let Some(meta) = view.cluster_meta(plan.cluster_id) else {
            return 0;
        };
        let Ok(profile) = reader.unpack_centroid_profile(plan.cluster_id) else {
            return 0;
        };
        let c_len = profile.residues.len();
        if c_len == 0 {
            return 0;
        }
        let cluster_pin = self
            .pinned_primary_member
            .and_then(|(cid, sid)| (cid == plan.cluster_id).then_some(sid));
        let block_bytes = if meta.member_count > 1 {
            let Some(extent) = meta.delta_extent() else {
                return 0;
            };
            let Ok(bytes) = reader.storage().fetch_extent(extent) else {
                return 0;
            };
            bytes
        } else {
            bytes::Bytes::new()
        };

        let mut c_to_q = vec![u16::MAX; c_len];
        for &pair in &plan.aligned_pairs {
            if let Some(slot) = c_to_q.get_mut(usize::from(pair.centroid_col)) {
                *slot = pair.anchor_col;
            }
        }
        let ctx = PoolClusterDecodeCtx {
            plan,
            profile: &profile,
            centroid_bytes: pvault_core::simd::residue_slice_as_u8(&profile.residues),
            c_to_q: &c_to_q,
            block_bytes: &block_bytes,
            tables: &view.header().global_rans_cdfs,
            luts: reader.decode_luts(),
        };
        let mut scratch = PoolMemberScratch::new(c_len, self.l_cols);
        let mut added = 0usize;
        for &raw_id in sampled_ids {
            if self.n_rows >= self.max_total_rows {
                break;
            }
            if let Some(seq_id) = SeqId::new(raw_id)
                && let Some((entry, role)) =
                    view.resolve_cluster_member(plan.cluster_id, &meta, seq_id)
            {
                let row_idx = self.n_rows;
                if self.append_member_row(&ctx, entry, role, &mut scratch) {
                    if cluster_pin == Some(seq_id) && row_idx > 0 {
                        self.pinned_parent_row = Some(row_idx);
                    }
                    added += 1;
                }
            }
        }
        added
    }
}

/// Flat 1D CSR pre-sampling plan for pooled epistasis clusters (`INV-EXACT-MEMBER-PREFETCH-5`),
/// computing exact sampled member IDs once and prefetching their `.pvpack` extents in one batch.
struct PooledSampledCsr {
    plan_offsets: Vec<u32>,
    sampled_ids: Vec<u32>,
}

impl PooledSampledCsr {
    fn build_and_prefetch<S: VaultStorage>(
        reader: &VaultReader<S>,
        plans: &[PooledClusterPlan],
        quotas: &[usize],
        filtered_seqs: Option<&RoaringBitmap>,
        pinned_primary_member: Option<(ClusterId, SeqId)>,
    ) -> Self {
        let view = reader.index_view();
        let mut plan_offsets = Vec::with_capacity(plans.len() + 1);
        plan_offsets.push(0);
        let total_hint: usize = quotas.iter().copied().sum();
        let mut sampled_ids = Vec::with_capacity(total_hint);
        let mut prefetch_sids = Vec::with_capacity(total_hint);

        for (plan, &quota) in plans.iter().zip(quotas.iter()) {
            if quota > 0
                && let Some(meta) = view.cluster_meta(plan.cluster_id)
            {
                let cluster_pin = pinned_primary_member
                    .and_then(|(cid, sid)| (cid == plan.cluster_id).then_some(sid));
                let ids = select_diverse_cluster_member_ids_with_pin(
                    &view,
                    plan.cluster_id,
                    &meta,
                    filtered_seqs,
                    cluster_pin,
                    quota,
                );
                if meta.member_count > 1 {
                    for &raw_id in &ids {
                        if raw_id != meta.first_seq_id
                            && let Some(sid) = SeqId::new(raw_id)
                        {
                            prefetch_sids.push(sid);
                        }
                    }
                }
                sampled_ids.extend_from_slice(&ids);
            }
            plan_offsets.push(u32::try_from(sampled_ids.len()).unwrap_or(u32::MAX));
        }
        reader.prefetch_member_deltas(&prefetch_sids);
        Self {
            plan_offsets,
            sampled_ids,
        }
    }

    #[inline]
    fn slice_for_plan(&self, plan_idx: usize) -> &[u32] {
        let start = self.plan_offsets[plan_idx] as usize;
        let end = self.plan_offsets[plan_idx + 1] as usize;
        &self.sampled_ids[start..end]
    }
}

struct ColumnSummarizeCtx<'a> {
    flat_msa: &'a [u8],
    l_cols: usize,
    ekeberg_weights: &'a [f32],
    col_weights: &'a [f32],
    total_neff_ekeberg: f32,
}

fn summarize_pooled_column(
    col_idx: usize,
    anchor_aa: Residue,
    ctx: &ColumnSummarizeCtx<'_>,
) -> ColumnConservationStats {
    let max_entropy_bits = 20.0f32.log2();
    let mut weighted_aa = [0.0f32; 20];
    let mut m_eff_i_ekeberg = 0.0f32;
    let mut m_eff_i_weighted = 0.0f32;
    let mut non_gap_count = 0u32;

    for (r, (&w_ek, &w_col)) in ctx
        .ekeberg_weights
        .iter()
        .zip(ctx.col_weights.iter())
        .enumerate()
    {
        let b = ctx.flat_msa[r * ctx.l_cols + col_idx];
        if b < FLAT_MSA_GAP_BYTE {
            let aa_idx = usize::from(b);
            weighted_aa[aa_idx] += w_col;
            m_eff_i_ekeberg += w_ek;
            m_eff_i_weighted += w_col;
            non_gap_count += 1;
        }
    }

    let mut aa_frequencies = [0.0f32; 20];
    let mut entropy = if m_eff_i_weighted > 0.0 {
        0.0f32
    } else {
        max_entropy_bits
    };
    if m_eff_i_weighted > 0.0 {
        let inv_m = 1.0 / m_eff_i_weighted;
        for aa in 0..20 {
            if weighted_aa[aa] > 0.0 {
                let p = weighted_aa[aa] * inv_m;
                aa_frequencies[aa] = p;
                entropy -= p * p.log2();
            }
        }
        entropy = entropy.clamp(0.0, max_entropy_bits);
    }

    let col_dms = blosum62_dirichlet_column_delta_e(&aa_frequencies, m_eff_i_weighted, anchor_aa);
    let occupancy = if ctx.total_neff_ekeberg > 0.0 {
        (m_eff_i_ekeberg / ctx.total_neff_ekeberg).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let info_content_bits = if m_eff_i_weighted > 0.0 {
        (occupancy * (max_entropy_bits - entropy).max(0.0)).max(0.0)
    } else {
        0.0
    };

    let ranked = top_residues_from_weighted_freqs(&aa_frequencies, non_gap_count, anchor_aa);

    let smoothed_entropy_bits =
        compute_dirichlet_smoothed_entropy_bits_from_freqs(&aa_frequencies, m_eff_i_weighted);
    let dominant_residue =
        dominant_canonical_residue_from_freqs(&aa_frequencies).unwrap_or(ranked[0].residue);
    let col_pos = CentroidCol0::try_from_usize(col_idx).unwrap_or(CentroidCol0::ZERO);
    ColumnConservationStats {
        col_idx: col_pos,
        dominant_residue,
        non_gap_count,
        neff_col: m_eff_i_weighted,
        occupancy,
        shannon_entropy_bits: entropy,
        smoothed_entropy_bits,
        info_content_bits,
        top_residues: ranked,
        aa_frequencies,
        dms_delta_e: col_dms,
    }
}

fn populate_bitmasks_from_flat_msa(
    flat_msa: &[u8],
    n_rows: usize,
    l_cols: usize,
) -> Vec<[SampledRowBitmask; 21]> {
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; l_cols];
    for r in 0..n_rows {
        let word = r >> 6;
        let bit_mask = 1u64 << (r & 63);
        let row = &flat_msa[r * l_cols..(r + 1) * l_cols];
        for (col_idx, &b) in row.iter().enumerate() {
            if b < FLAT_MSA_GAP_BYTE {
                let masks = &mut col_residue_masks[col_idx];
                masks[usize::from(b)].0[word] |= bit_mask;
                masks[NON_GAP_BITMASK_SLOT].0[word] |= bit_mask;
            }
        }
    }
    col_residue_masks
}

/// Closed 1-byte policy governing how GEMME ($T_{\text{JET}}$ + `PE_Ind`/`PE_Epi`) is computed
/// inside [`finalize_pooled_profile_and_table`] and single-cluster
/// [`crate::reader::VaultEpistasisExt::build_hoisted_epistasis_table_with_policies`]
/// (`INV-GEMME-STREAMING-20K-11`, `INV-GEMME-LAZY-GATE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GemmeBuildPolicy {
    /// Compute canonical GEMME directly over the finalized flat MSA using `AlignedDomainColumns`.
    #[default]
    FromFlatMsaAlignedDomain = 1,
    /// Compute canonical GEMME directly over the finalized flat MSA using `FullQuery`.
    FromFlatMsaFullQuery = 2,
    /// Defer GEMME attachment to caller (e.g. Mode A `20,000`-row streaming via `GemmeStreamingStats`).
    DeferredToCaller = 3,
    /// Provably skip GEMME construction when GEMME-mutated table fields (`fitness_model`,
    /// `dms_delta_e`, `dms_delta_e_epistatic`, `col_t_jet`) are unread downstream
    /// (`INV-GEMME-LAZY-GATE-1`).
    Skip = 4,
}

const _: () = assert!(core::mem::size_of::<GemmeBuildPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GemmeBuildPolicy>>() == 1);

impl GemmeBuildPolicy {
    /// Returns `true` iff this policy computes and attaches GEMME inside the table builder.
    #[inline]
    #[must_use]
    pub const fn computes_in_builder(self) -> bool {
        matches!(
            self,
            Self::FromFlatMsaAlignedDomain | Self::FromFlatMsaFullQuery
        )
    }

    /// Returns the [`pvault_core::epistasis::GemmeDistanceScope`] when [`Self::computes_in_builder`]
    /// holds, or `None` for [`Self::DeferredToCaller`] / [`Self::Skip`].
    #[inline]
    #[must_use]
    pub const fn distance_scope(self) -> Option<pvault_core::epistasis::GemmeDistanceScope> {
        match self {
            Self::FromFlatMsaAlignedDomain => {
                Some(pvault_core::epistasis::GemmeDistanceScope::AlignedDomainColumns)
            }
            Self::FromFlatMsaFullQuery => {
                Some(pvault_core::epistasis::GemmeDistanceScope::FullQuery)
            }
            Self::DeferredToCaller | Self::Skip => None,
        }
    }

    /// Returns `true` iff a table built under `self` satisfies a downstream request for `required`
    /// (`Skip` is satisfied by any built table; all other policies require exact match).
    #[inline]
    #[must_use]
    pub const fn satisfies(self, required: Self) -> bool {
        matches!(required, Self::Skip) || (self as u8) == (required as u8)
    }

    /// Returns the lattice join over audit GEMME policies treating [`Self::Skip`] as bottom.
    #[inline]
    #[must_use]
    pub const fn join_audit_policy(self, other: Self) -> Self {
        match (self, other) {
            (Self::Skip, x) | (x, Self::Skip) => x,
            (Self::FromFlatMsaAlignedDomain, _) | (_, Self::FromFlatMsaAlignedDomain) => {
                Self::FromFlatMsaAlignedDomain
            }
            (Self::FromFlatMsaFullQuery, _) | (_, Self::FromFlatMsaFullQuery) => {
                Self::FromFlatMsaFullQuery
            }
            (Self::DeferredToCaller, Self::DeferredToCaller) => Self::DeferredToCaller,
        }
    }
}

#[derive(Copy, Clone)]
struct PooledFinalizeSpec<'a> {
    cluster_id: ClusterId,
    anchor_residues: &'a [Residue],
    builder: &'a FlatMsaBuilder,
    ekeberg_weights: &'a [f32],
    /// Exact `sum(w_ek)` used strictly as the matched occupancy denominator (`m_eff_i_ekeberg / ekeberg_neff`).
    ekeberg_neff: f32,
    /// Reported effective sequence depth (`sum(w_col)` when structural downweighting is active,
    /// equal to `ekeberg_neff` on unweighted sequence pools; `INV-3DI-STRUCTURAL-MSA-AUG-1`).
    reported_effective_neff: f32,
    col_weights: &'a [f32],
    stratify_ref: &'a [u8],
    has_pinned_row0: bool,
    total_cluster_seqs: u32,
    max_active_cols: usize,
    top_k: usize,
    apc_init: pvault_core::epistasis::ApcMiInitMode,
    potts_column_scope: pvault_core::epistasis::PottsColumnScope,
    potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    gemme_policy: GemmeBuildPolicy,
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Pooled MSA row count <= 4224, sampled_rows <= 1024, and column length <= 4096 fit cleanly in f32/u16/u32"
)]
fn finalize_pooled_profile_and_table(
    spec: PooledFinalizeSpec<'_>,
) -> (CladeConservationProfile, HoistedClusterEpistasisTable) {
    let l_cols = spec.anchor_residues.len();
    let n_rows = spec.builder.n_rows;
    let active_ekeberg = &spec.ekeberg_weights[..n_rows];
    let active_col_weights = &spec.col_weights[..n_rows];
    let total_neff_ekeberg: f32 = spec.ekeberg_neff;
    let reported_neff: f32 = spec.reported_effective_neff.max(1.0);
    let col_ctx = ColumnSummarizeCtx {
        flat_msa: &spec.builder.flat_msa,
        l_cols,
        ekeberg_weights: active_ekeberg,
        col_weights: active_col_weights,
        total_neff_ekeberg,
    };

    let mut columns = Vec::with_capacity(l_cols);
    let mut dms_delta_e = Vec::with_capacity(l_cols);
    let mut ultraconserved_flags = Vec::with_capacity(l_cols);
    let mut dominant_residues = Vec::with_capacity(l_cols);

    for (col_idx, &anchor_aa) in spec.anchor_residues.iter().enumerate() {
        let col_stat = summarize_pooled_column(col_idx, anchor_aa, &col_ctx);
        ultraconserved_flags.push(col_stat.is_ultraconserved());
        dominant_residues.push(col_stat.dominant_residue);
        dms_delta_e.push(col_stat.dms_delta_e);
        columns.push(col_stat);
    }

    let (packed_slab_opt, col_ins_counts, sampled_rows) = if n_rows > MAX_EPISTASIS_SAMPLED_ROWS {
        let selected_rows = select_stratified_row_indices(&StratifyRowsInput {
            flat_msa: &spec.builder.flat_msa,
            l_cols,
            n_rows,
            row_ins_offsets: &spec.builder.row_ins_offsets,
            row_ins_events: &spec.builder.row_ins_events,
            reference_row: spec.stratify_ref,
            has_pinned_row0: spec.has_pinned_row0,
            pinned_extra_row: spec.builder.pinned_parent_row,
            target_rows: MAX_EPISTASIS_SAMPLED_ROWS,
        });
        let mut packed = Vec::with_capacity(selected_rows.len() * l_cols);
        for &r in &selected_rows {
            packed.extend_from_slice(&spec.builder.flat_msa[r * l_cols..(r + 1) * l_cols]);
        }
        let ins = spec.builder.reduce_col_ins_counts(Some(&selected_rows));
        let n_sel = selected_rows.len();
        (Some(packed), ins, n_sel)
    } else {
        (None, spec.builder.reduce_col_ins_counts(None), n_rows)
    };
    let bitmask_slab: &[u8] = packed_slab_opt.as_deref().unwrap_or(&spec.builder.flat_msa);
    let col_residue_masks = populate_bitmasks_from_flat_msa(bitmask_slab, sampled_rows, l_cols);

    let neff_per_sqrt_len = reported_neff / (l_cols.max(1) as f32).sqrt();
    let clade_profile = CladeConservationProfile {
        cluster_id: spec.cluster_id,
        matched_seq_count: n_rows as u32,
        total_cluster_seqs: spec.total_cluster_seqs,
        neff: reported_neff,
        neff_per_sqrt_len,
        foldability_tier: FoldabilityTier::from_neff(reported_neff),
        centroid_residues: spec.anchor_residues.to_vec(),
        columns,
    };

    let epistasis_report: ColumnEpistasisReport = compute_epistasis_report_from_bitmasks(
        spec.cluster_id,
        &clade_profile,
        &col_residue_masks,
        sampled_rows,
        spec.max_active_cols,
        spec.top_k,
    );
    let hoisted = HoistedClusterEpistasisTable::from_input(
        pvault_core::epistasis::HoistedEpistasisBuildInput {
            centroid_residues: spec.anchor_residues.to_vec(),
            sampled_rows: sampled_rows as u16,
            effective_neff: reported_neff,
            col_residue_masks,
            dms_delta_e,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report,
            apc_init: spec.apc_init,
        },
    )
    .with_column_insertion_counts(col_ins_counts);
    let hoisted =
        apply_pooled_gemme_policy(hoisted, &spec.builder.flat_msa, n_rows, spec.gemme_policy);
    let hoisted = apply_pooled_potts_policy(
        hoisted,
        bitmask_slab,
        sampled_rows,
        reported_neff,
        spec.top_k,
        spec.potts_column_scope,
        spec.potts_policy,
    );

    (clade_profile, hoisted)
}

/// Applies `gemme_policy` to a finalized pooled `HoistedClusterEpistasisTable`.
fn apply_pooled_gemme_policy(
    hoisted: HoistedClusterEpistasisTable,
    flat_msa: &[u8],
    n_rows: usize,
    gemme_policy: GemmeBuildPolicy,
) -> HoistedClusterEpistasisTable {
    match gemme_policy {
        GemmeBuildPolicy::FromFlatMsaAlignedDomain => hoisted.with_gemme_from_flat_msa_with_scope(
            flat_msa,
            n_rows,
            pvault_core::epistasis::GemmeDistanceScope::AlignedDomainColumns,
        ),
        GemmeBuildPolicy::FromFlatMsaFullQuery => hoisted.with_gemme_from_flat_msa_with_scope(
            flat_msa,
            n_rows,
            pvault_core::epistasis::GemmeDistanceScope::FullQuery,
        ),
        GemmeBuildPolicy::DeferredToCaller | GemmeBuildPolicy::Skip => hoisted,
    }
}

/// Applies `potts_policy` to a finalized pooled `HoistedClusterEpistasisTable` without altering
/// GEMME or clade conservation (`INV-PLMDCA-LAZY-GATE-1`).
fn apply_pooled_potts_policy(
    hoisted: HoistedClusterEpistasisTable,
    bitmask_slab: &[u8],
    sampled_rows: usize,
    total_neff_ekeberg: f32,
    top_k: usize,
    column_scope: pvault_core::epistasis::PottsColumnScope,
    potts_policy: pvault_core::epistasis::PottsSolvePolicy,
) -> HoistedClusterEpistasisTable {
    if total_neff_ekeberg < pvault_core::epistasis::MIN_EPISTASIS_PAIRWISE_NEFF {
        return hoisted;
    }
    match potts_policy {
        pvault_core::epistasis::PottsSolvePolicy::Skip => hoisted,
        pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly => hoisted
            .with_potts_from_flat_msa(
                bitmask_slab,
                sampled_rows,
                top_k,
                pvault_core::epistasis::PottsSolverConfig {
                    column_scope,
                    ..pvault_core::epistasis::PottsSolverConfig::default()
                },
            ),
    }
}

fn resolve_plan_effective_member_counts<S: VaultStorage>(
    reader: &VaultReader<S>,
    plans: &[PooledClusterPlan],
    filtered_seqs: Option<&RoaringBitmap>,
) -> Vec<usize> {
    let view = reader.index_view();
    plans
        .iter()
        .map(|p| {
            if let Some(bm) = filtered_seqs {
                view.cluster_meta(p.cluster_id).map_or(0, |meta| {
                    usize::try_from(bm.range_cardinality(meta.seq_id_range())).unwrap_or(usize::MAX)
                })
            } else {
                p.member_count as usize
            }
        })
        .collect()
}

fn materialize_pooled_msa_with_builder<S: VaultStorage>(
    mut builder: FlatMsaBuilder,
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    plans: &[PooledClusterPlan],
    filtered_seqs: Option<&RoaringBitmap>,
) -> (FlatMsaBuilder, usize) {
    builder.push_anchor_row(anchor_residues);
    let tiers: Vec<ClusterOrthologTier> = plans.iter().map(|p| p.ortholog_tier).collect();
    let close_flags: Vec<bool> = plans.iter().map(|p| p.is_close_ortholog).collect();
    let eff_counts = resolve_plan_effective_member_counts(reader, plans, filtered_seqs);
    let budget = builder.max_total_rows.saturating_sub(builder.n_rows);
    let quotas = compute_waterfill_cluster_quotas(
        &tiers,
        &close_flags,
        &eff_counts,
        budget,
        builder.quota_policy,
    );
    // Water-fill guarantees sum(quotas) <= budget, so every cluster's runtime quota equals its
    // pre-sampled quota unconditionally (`INV-EXACT-MEMBER-PREFETCH-5`).
    let sampled_csr = PooledSampledCsr::build_and_prefetch(
        reader,
        plans,
        &quotas,
        filtered_seqs,
        builder.pinned_primary_member,
    );
    let mut pooled_cluster_count = 0usize;
    for (plan_idx, plan) in plans.iter().enumerate() {
        if builder.n_rows >= builder.max_total_rows {
            break;
        }
        if builder.append_cluster_rows_with_sampled(
            reader,
            plan,
            sampled_csr.slice_for_plan(plan_idx),
        ) > 0
        {
            pooled_cluster_count += 1;
        }
    }
    (builder, pooled_cluster_count)
}

fn materialize_pooled_msa<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    plans: &[PooledClusterPlan],
    quota_policy: ClusterQuotaPolicy,
    params: &PooledEpistasisParams<'_>,
) -> (FlatMsaBuilder, usize) {
    let builder = FlatMsaBuilder::new(anchor_residues.len(), quota_policy, reader.entity_kind())
        .with_pinned_primary_member(params.pinned_primary_member());
    materialize_pooled_msa_with_builder(
        builder,
        reader,
        anchor_residues,
        plans,
        params.filtered_seqs,
    )
}

fn materialize_pooled_msa_extended<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    plans: &[PooledClusterPlan],
    quota_policy: ClusterQuotaPolicy,
    params: &PooledEpistasisParams<'_>,
) -> (FlatMsaBuilder, usize) {
    let builder =
        FlatMsaBuilder::new_extended(anchor_residues.len(), quota_policy, reader.entity_kind())
            .with_pinned_primary_member(params.pinned_primary_member());
    materialize_pooled_msa_with_builder(
        builder,
        reader,
        anchor_residues,
        plans,
        params.filtered_seqs,
    )
}

/// Collects plans from a single auxiliary environmental vault with an independent `ClusterId`
/// namespace and `env_reader.entity_kind()`.
fn collect_env_vault_plans<S: VaultStorage>(
    env_reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    excised_bounds: Option<HostLenBounds>,
) -> Vec<PooledClusterPlan> {
    let env_params = PooledEpistasisParams {
        primary_cluster_id: None,
        filtered_seqs: None,
        pinned_seq_id: None,
        max_clusters: params.max_clusters,
        max_seqs_per_cluster: params.max_seqs_per_cluster,
        min_centroid_pct_id: params.min_centroid_pct_id,
        max_active_cols: params.max_active_cols,
        top_k: params.top_k,
        apc_init: params.apc_init,
        potts_column_scope: params.potts_column_scope,
        potts_policy: params.potts_policy,
        gemme_policy: params.gemme_policy,
        pass2_policy: params.pass2_policy,
        excised_host_policy: params.excised_host_policy,
        precomputed_primary_hits: None,
    };
    let effective_bounds = match env_reader.entity_kind() {
        VaultEntityKind::FullLengthProtein => excised_bounds,
        VaultEntityKind::DomainSlice => None,
    };
    let (plans, _, _) =
        collect_pass1_pooled_plans(env_reader, anchor_residues, &env_params, effective_bounds);
    plans
}

fn append_env_plans_into_builder<S: VaultStorage>(
    target: &mut FlatMsaBuilder,
    env_reader: &VaultReader<S>,
    env_plans: &[PooledClusterPlan],
    first_env_cid: &mut Option<ClusterId>,
) -> (usize, usize) {
    target.entity_kind = env_reader.entity_kind();
    // `env_reader` has an independent `(ClusterId, SeqId)` namespace from the primary vault:
    // clear `pinned_primary_member` so matching numeric IDs in an auxiliary env vault can never
    // overwrite `target.pinned_parent_row` (`INV-W3B-MSA-PINNED-SEQID-5`).
    target.pinned_primary_member = None;
    let tiers: Vec<ClusterOrthologTier> = env_plans.iter().map(|p| p.ortholog_tier).collect();
    let close_flags: Vec<bool> = env_plans.iter().map(|p| p.is_close_ortholog).collect();
    let eff_counts = resolve_plan_effective_member_counts(env_reader, env_plans, None);
    let budget = target.max_total_rows.saturating_sub(target.n_rows);
    let quotas = compute_waterfill_cluster_quotas(
        &tiers,
        &close_flags,
        &eff_counts,
        budget,
        target.quota_policy,
    );
    let sampled_csr =
        PooledSampledCsr::build_and_prefetch(env_reader, env_plans, &quotas, None, None);
    let mut added_clusters = 0usize;
    let mut added_rows = 0usize;
    for (plan_idx, plan) in env_plans.iter().enumerate() {
        if target.n_rows >= target.max_total_rows {
            break;
        }
        let n_added = target.append_cluster_rows_with_sampled(
            env_reader,
            plan,
            sampled_csr.slice_for_plan(plan_idx),
        );
        if n_added > 0 {
            added_clusters += 1;
            added_rows += n_added;
            if first_env_cid.is_none() {
                *first_env_cid = Some(plan.cluster_id);
            }
        }
    }
    (added_clusters, added_rows)
}

/// Conditionally federates auxiliary `env_vaults` strictly when primary pooled `Neff < 30.0`
/// and `filtered_seqs.is_none()`, preserving database-addition monotonicity and cross-vault
/// isolation (`INV-MSA-POOL-QUALITY-1`).
fn federate_env_vaults_non_destructively<S: VaultStorage>(
    primary_reader: &VaultReader<S>,
    env_vaults: &[&VaultReader<S>],
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    excised_bounds: Option<HostLenBounds>,
    builder: &mut FlatMsaBuilder,
    pooled_cluster_count: &mut usize,
) -> (usize, Option<ClusterId>) {
    let l_cols = anchor_residues.len();
    let ext_max = extended_pool_max_rows(l_cols);
    let ext_quota = ClusterQuotaPolicy::extended_from_params(params.max_seqs_per_cluster);
    let mut seen_ptrs: Vec<*const VaultReader<S>> = Vec::with_capacity(env_vaults.len() + 1);
    seen_ptrs.push(core::ptr::from_ref(primary_reader));
    let mut first_env_cid: Option<ClusterId> = None;

    if builder.n_rows > MAX_EPISTASIS_SAMPLED_ROWS {
        let scratch_cap = ext_max.saturating_sub(MAX_EPISTASIS_SAMPLED_ROWS);
        if scratch_cap == 0 {
            return (0, None);
        }
        let mut staged = FlatMsaBuilder::new_with_row_cap(
            l_cols,
            scratch_cap,
            ext_quota,
            VaultEntityKind::FullLengthProtein,
        );
        let mut staged_clusters = 0usize;
        for &env_reader in env_vaults {
            if seen_ptrs.iter().any(|&p| core::ptr::eq(p, env_reader)) {
                continue;
            }
            seen_ptrs.push(core::ptr::from_ref(env_reader));
            let env_plans =
                collect_env_vault_plans(env_reader, anchor_residues, params, excised_bounds);
            if env_plans.is_empty() {
                continue;
            }
            let (c_add, _) = append_env_plans_into_builder(
                &mut staged,
                env_reader,
                &env_plans,
                &mut first_env_cid,
            );
            staged_clusters += c_add;
            if staged.n_rows >= staged.max_total_rows {
                break;
            }
        }
        if staged.n_rows == 0 {
            return (0, None);
        }
        if builder.n_rows.saturating_add(staged.n_rows) > ext_max {
            let keep_primary = ext_max
                .saturating_sub(staged.n_rows)
                .max(MAX_EPISTASIS_SAMPLED_ROWS);
            let anchor_bytes = pvault_core::simd::residue_slice_as_u8(anchor_residues);
            builder.compact_to_target_rows(anchor_bytes, true, keep_primary);
        }
        builder.max_total_rows = ext_max;
        let added_rows = staged.n_rows;
        builder.append_from_staged(&staged);
        *pooled_cluster_count += staged_clusters;
        return (added_rows, first_env_cid);
    }

    let mut total_added_rows = 0usize;
    for &env_reader in env_vaults {
        if seen_ptrs.iter().any(|&p| core::ptr::eq(p, env_reader)) {
            continue;
        }
        seen_ptrs.push(core::ptr::from_ref(env_reader));
        let env_plans =
            collect_env_vault_plans(env_reader, anchor_residues, params, excised_bounds);
        if env_plans.is_empty() {
            continue;
        }
        builder.max_total_rows = ext_max;
        builder.quota_policy = ext_quota;
        if builder.n_rows == 0 {
            builder.push_anchor_row(anchor_residues);
        }
        let (c_add, r_add) =
            append_env_plans_into_builder(builder, env_reader, &env_plans, &mut first_env_cid);
        *pooled_cluster_count += c_add;
        total_added_rows += r_add;
        if builder.n_rows >= builder.max_total_rows {
            break;
        }
    }
    (total_added_rows, first_env_cid)
}

/// Builds a direct zero-`.a3m` multi-cluster match-column pooled [`CladeConservationProfile`]
/// and [`HoistedClusterEpistasisTable`] anchored on `anchor_residues` (`INV-AUDIT-NO-A3M-1`).
///
/// Delegates to [`build_pooled_epistasis_table_with_env_vaults`] with `&[]` auxiliary vaults.
pub fn build_pooled_epistasis_table<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> anyhow::Result<Option<PooledEpistasisResult>> {
    build_pooled_epistasis_table_with_env_vaults(reader, &[], anchor_residues, params)
}

struct SequencePoolState {
    seen_cids: Vec<u32>,
    plans: Vec<PooledClusterPlan>,
    pass1_hits: Vec<TransitiveClusterHit>,
    builder: FlatMsaBuilder,
    pooled_cluster_count: usize,
    ekeberg: crate::reader::conservation::EkebergWeightingResult,
}

impl SequencePoolState {
    fn recompute_ekeberg(&mut self, l_cols: usize) {
        self.ekeberg = if self.builder.n_rows > 0 && self.pooled_cluster_count > 0 {
            compute_ekeberg_weights_and_neff(&self.builder.flat_msa, self.builder.n_rows, l_cols)
        } else {
            crate::reader::conservation::EkebergWeightingResult {
                weights: Vec::new(),
                neff: 0.0,
            }
        };
    }
}

#[inline]
const fn allows_downstream_escalation(
    policy: EpistasisPoolPass2Policy,
    state: PoolEscalationState,
) -> bool {
    match policy {
        EpistasisPoolPass2Policy::FullAdaptive => true,
        EpistasisPoolPass2Policy::Pass1Only => false,
        EpistasisPoolPass2Policy::AdaptiveShallow15
        | EpistasisPoolPass2Policy::AdaptiveShallow20 => {
            matches!(state, PoolEscalationState::Escalated)
        }
    }
}

fn maybe_expand_excised_domain_hosts<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    escalation: PoolEscalationState,
    state: &mut SequencePoolState,
) -> (ExcisedDomainSearchOutcome, Option<HostLenBounds>) {
    if !allows_downstream_escalation(params.pass2_policy, escalation)
        || params.excised_host_policy == ExcisedHostSearchPolicy::NativeLengthBoundsOnly
        || reader.entity_kind() != VaultEntityKind::FullLengthProtein
    {
        return (ExcisedDomainSearchOutcome::NotApplicable, None);
    }
    let Some(host_bounds) = excised_domain_host_bounds(anchor_residues.len()) else {
        return (ExcisedDomainSearchOutcome::NotApplicable, None);
    };
    let pass1_neff = state.ekeberg.neff;
    if !pass1_neff.is_finite() || pass1_neff >= POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR {
        return (
            ExcisedDomainSearchOutcome::SufficientAfterStandardPass1 { pass1_neff },
            None,
        );
    }

    let max_clusters = params.max_clusters.max(1);
    let search_params = HomologSearchParams {
        min_pct_id: params.min_centroid_pct_id,
        min_cov: 0,
        max_e_value: EValueThreshold::new(1e-2),
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        candidate_seqs: params.filtered_seqs,
        centroid_len_policy: explicit_centroid_len_policy(Some(host_bounds)),
        ..HomologSearchParams::default()
    };
    let host_hits = reader.search_homologous_clusters_with_params(anchor_residues, &search_params);
    let scope = HitAdmissionScope {
        entity_kind: reader.entity_kind(),
        anchor_len: anchor_residues.len(),
        min_pct_id: params.min_centroid_pct_id,
        max_clusters,
        paralog_filter: PoolingParalogFilter::DEFAULT,
    };
    let added_clusters = append_hits_to_plans(
        &host_hits,
        scope,
        &mut state.seen_cids,
        &mut state.plans,
        &mut state.pass1_hits,
    );
    if added_clusters > 0 {
        let quota_policy = ClusterQuotaPolicy::from_params(params.max_seqs_per_cluster);
        let (b_exp, c_exp) =
            materialize_pooled_msa(reader, anchor_residues, &state.plans, quota_policy, params);
        state.builder = b_exp;
        state.pooled_cluster_count = c_exp;
        state.recompute_ekeberg(anchor_residues.len());
    }
    (
        ExcisedDomainSearchOutcome::ExpandedMultiDomainHosts { added_clusters },
        Some(host_bounds),
    )
}

fn maybe_expand_with_pssm_pass2<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    explicit_bounds: Option<HostLenBounds>,
    state: &mut SequencePoolState,
) -> PoolingPassOutcome {
    let pass1_neff = state.ekeberg.neff;
    // Checked strictly before `pass1_neff >= floor` so `Pass1Only` fails closed even on NaN `Neff`.
    let Some(neff_floor) = params.pass2_policy.pass2_neff_floor() else {
        return PoolingPassOutcome::SkippedByPolicy { pass1_neff };
    };
    if pass1_neff.is_finite() && pass1_neff >= neff_floor {
        return PoolingPassOutcome::SufficientAfterPass1 { pass1_neff };
    }
    let added_clusters = expand_plans_with_pssm_pass2(
        reader,
        anchor_residues,
        params,
        &state.pass1_hits,
        explicit_bounds,
        &mut state.seen_cids,
        &mut state.plans,
    );
    if added_clusters == 0
        && (state.builder.n_rows < state.builder.max_total_rows || state.plans.is_empty())
    {
        return PoolingPassOutcome::SufficientAfterPass1 { pass1_neff };
    }
    let ext_quota = ClusterQuotaPolicy::extended_from_params(params.max_seqs_per_cluster);
    let (b2, c2) =
        materialize_pooled_msa_extended(reader, anchor_residues, &state.plans, ext_quota, params);
    state.builder = b2;
    state.pooled_cluster_count = c2;
    state.recompute_ekeberg(anchor_residues.len());
    let pass2_neff = state.ekeberg.neff;
    PoolingPassOutcome::ExpandedWithPssmPass2 {
        pass1_neff,
        pass2_neff,
        added_clusters,
    }
}

fn maybe_topup_sparse_clade_orthologs<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    escalation: PoolEscalationState,
    state: &mut SequencePoolState,
) {
    if !allows_downstream_escalation(params.pass2_policy, escalation)
        || state.builder.n_rows >= POOLED_EPISTASIS_SPARSE_CLADE_ROW_FLOOR
        || state.ekeberg.neff >= POOLED_EPISTASIS_ENVDB_FEDERATION_NEFF_FLOOR
        || !state.plans.iter().any(|p| {
            p.ortholog_tier == ClusterOrthologTier::BidirectionalOrtholog
                && p.is_close_ortholog
                && (p.member_count as usize) >= POOLED_EPISTASIS_SPARSE_CLADE_MIN_CLUSTER_MEMBERS
        })
    {
        return;
    }
    let topup_quota =
        ClusterQuotaPolicy::sparse_clade_topup_from_params(params.max_seqs_per_cluster);
    let (b_top, c_top) =
        materialize_pooled_msa_extended(reader, anchor_residues, &state.plans, topup_quota, params);
    if b_top.n_rows > state.builder.n_rows {
        state.builder = b_top;
        state.pooled_cluster_count = c_top;
        state.recompute_ekeberg(anchor_residues.len());
    }
}

fn init_pass1_sequence_pool_state<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> SequencePoolState {
    let l_cols = anchor_residues.len();
    let (plans, seen_cids, pass1_hits) =
        collect_pass1_pooled_plans(reader, anchor_residues, params, None);
    let quota_policy = ClusterQuotaPolicy::from_params(params.max_seqs_per_cluster);
    let (builder, pooled_cluster_count) = if plans.is_empty() {
        (
            FlatMsaBuilder::new(l_cols, quota_policy, reader.entity_kind()),
            0usize,
        )
    } else {
        materialize_pooled_msa(reader, anchor_residues, &plans, quota_policy, params)
    };
    let mut state = SequencePoolState {
        seen_cids,
        plans,
        pass1_hits,
        builder,
        pooled_cluster_count,
        ekeberg: crate::reader::conservation::EkebergWeightingResult {
            weights: Vec::new(),
            neff: 0.0,
        },
    };
    state.recompute_ekeberg(l_cols);
    state
}

struct StructuralFusionApplied {
    ekeberg: crate::reader::conservation::EkebergWeightingResult,
    col_weights: Vec<f32>,
    reported_effective_neff: f32,
    outcome: StructuralAugmentationOutcome,
    resolved_3d_ca_coords: Option<Vec<Option<[f32; 3]>>>,
    added_structural_rows: usize,
}

/// Shared non-destructive `FlatMsaBuilder` structural-homolog fusion step invoked identically by
/// Mode B (`StagedSequencePool::finalize_with_optional_3di`) and Mode A (`build_external_flat_msa_inner`)
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
fn apply_structural_msa_augmentation_to_builder<S: VaultStorage>(
    anchor_residues: &[Residue],
    builder: &mut FlatMsaBuilder,
    mut ekeberg: crate::reader::conservation::EkebergWeightingResult,
    is_tenant_filtered: bool,
    struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
) -> StructuralFusionApplied {
    let Some(aug_input) = struct_aug else {
        let reported_effective_neff = ekeberg.neff;
        let col_weights = ekeberg.weights.clone();
        return StructuralFusionApplied {
            ekeberg,
            col_weights,
            reported_effective_neff,
            outcome: StructuralAugmentationOutcome::NotRequested,
            resolved_3d_ca_coords: None,
            added_structural_rows: 0,
        };
    };

    let l_cols = anchor_residues.len();
    let seq_row_count = builder.n_rows;
    let pre_neff = ekeberg.neff;
    let retrieval = retrieve_structural_msa_homologs(
        anchor_residues,
        &builder.flat_msa,
        seq_row_count,
        pre_neff,
        is_tenant_filtered,
        aug_input,
    );
    let min_rows_needed = if seq_row_count == 0 {
        STRUCTURAL_ORPHAN_MIN_HOMOLOG_ROWS
    } else {
        1
    };
    if retrieval.rows.n_rows < min_rows_needed {
        let outcome = if retrieval.rows.n_rows > 0 {
            StructuralAugmentationOutcome::NoFoldPureHomologsFound
        } else {
            retrieval.outcome
        };
        let col_weights = ekeberg.weights.clone();
        return StructuralFusionApplied {
            ekeberg,
            col_weights,
            reported_effective_neff: pre_neff,
            outcome,
            resolved_3d_ca_coords: retrieval.resolved_3d_ca_coords,
            added_structural_rows: 0,
        };
    }

    // Non-destructive headroom cap: `<= extended_pool_max_rows(l_cols) + max_augmented_rows`
    // (`<= 4,224` rows, worst-case `<= 8.25 MiB` at `l_cols <= 2,048`) with zero sequence eviction.
    let headroom_cap =
        extended_pool_max_rows(l_cols).saturating_add(aug_input.config.max_augmented_rows);
    if builder.max_total_rows < headroom_cap {
        builder.max_total_rows = headroom_cap;
    }
    if builder.n_rows == 0 {
        builder.push_anchor_row(anchor_residues);
    }
    let pinned_seq_rows = builder.n_rows;
    let mut added_rows = 0usize;
    let mut added_mults = Vec::with_capacity(retrieval.rows.n_rows);
    for r in 0..retrieval.rows.n_rows {
        if builder.n_rows >= builder.max_total_rows {
            break;
        }
        let row = &retrieval.rows.flat_aa[r * l_cols..(r + 1) * l_cols];
        builder.push_row_with_insertions(row, &[]);
        added_mults.push(retrieval.rows.weight_multipliers[r]);
        added_rows += 1;
    }

    ekeberg = compute_ekeberg_weights_and_neff(&builder.flat_msa, builder.n_rows, l_cols);
    let mut col_weights = Vec::with_capacity(builder.n_rows);
    for (r, &w_ek) in ekeberg.weights.iter().enumerate() {
        let mult = if r < pinned_seq_rows {
            1.0
        } else {
            added_mults
                .get(r - pinned_seq_rows)
                .copied()
                .unwrap_or(0.20)
        };
        col_weights.push(w_ek * mult);
    }
    let reported_effective_neff: f32 = col_weights.iter().copied().sum();
    let mean_tm_score = match retrieval.outcome {
        StructuralAugmentationOutcome::Augmented { mean_tm_score, .. } => mean_tm_score,
        _ => 0.50,
    };
    StructuralFusionApplied {
        ekeberg,
        col_weights,
        reported_effective_neff,
        outcome: StructuralAugmentationOutcome::Augmented {
            pre_neff,
            post_neff: reported_effective_neff,
            added_rows,
            mean_tm_score,
        },
        resolved_3d_ca_coords: retrieval.resolved_3d_ca_coords,
        added_structural_rows: added_rows,
    }
}

/// Zero-copy read-only borrowed view over a [`StagedSequencePool`]'s contiguous flat match-column
/// MSA (`n_rows × seq_len`, anchor pinned at row `0` whenever `n_rows > 0`) and CSR per-row
/// insertion events (`INV-V12-RUST-MODEB-POOLER-1`).
#[derive(Copy, Clone, Debug)]
pub struct StagedSequenceMsaView<'a> {
    pub flat_msa: &'a [u8],
    pub n_rows: usize,
    pub seq_len: usize,
    pub row_ins_offsets: &'a [u32],
    pub row_ins_events: &'a [(u16, u32)],
}

/// Staged sequence-only pooled MSA prior to optional `pfam_a` comparison and conditional
/// `State3Di` structural-homolog augmentation (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
pub struct StagedSequencePool<'a> {
    anchor_residues: &'a [Residue],
    params: &'a PooledEpistasisParams<'a>,
    report_cid: Option<ClusterId>,
    builder: FlatMsaBuilder,
    pooled_cluster_count: usize,
    ekeberg: crate::reader::conservation::EkebergWeightingResult,
    pass1_neff: f32,
    escalation_state: PoolEscalationState,
}

impl StagedSequencePool<'_> {
    /// Returns a zero-copy read-only view over the staged flat match-column MSA (anchor pinned at
    /// row `0` whenever `n_rows > 0`) and its CSR per-row insertion arrays.
    #[inline]
    #[must_use]
    pub fn msa_view(&self) -> StagedSequenceMsaView<'_> {
        StagedSequenceMsaView {
            flat_msa: &self.builder.flat_msa,
            n_rows: self.builder.n_rows,
            seq_len: self.builder.l_cols,
            row_ins_offsets: &self.builder.row_ins_offsets,
            row_ins_events: &self.builder.row_ins_events,
        }
    }

    /// Returns the sequence-only Ekeberg `Neff` before any `pfam_a` fallback or `State3Di` step.
    #[inline]
    #[must_use]
    pub const fn seq_neff(&self) -> f32 {
        self.ekeberg.neff
    }

    /// Returns the Pass-1 Ekeberg `Neff` evaluated before any Pass-2 or federation escalation.
    #[inline]
    #[must_use]
    pub const fn pass1_neff(&self) -> f32 {
        self.pass1_neff
    }

    /// Returns the Pass-1 escalation verdict governing downstream `< 30.0` stages.
    #[inline]
    #[must_use]
    pub const fn escalation_state(&self) -> PoolEscalationState {
        self.escalation_state
    }

    /// Returns `true` iff `RM-161` `State3Di` structural-homolog augmentation is authorized for
    /// this pool (`FullAdaptive` always; `AdaptiveShallow*` strictly when Pass-1 fell below the
    /// policy floor and escalated; `Pass1Only` never).
    #[inline]
    #[must_use]
    pub const fn allows_3di_augmentation(&self) -> bool {
        allows_downstream_escalation(self.params.pass2_policy, self.escalation_state)
    }

    /// Returns the number of sequence clusters pooled before finalization.
    #[inline]
    #[must_use]
    pub const fn pooled_cluster_count(&self) -> usize {
        self.pooled_cluster_count
    }

    /// Finalizes the staged sequence pool into a [`PooledEpistasisResult`], conditionally applying
    /// `RM-161` `State3Di` structural-homolog augmentation strictly when `self.seq_neff() < 30.0`
    /// and `struct_aug` is `Some`. Supports zero-sequence orphan admission when `>= 2` non-self,
    /// fold-pure structural homologs are found (`ClusterId(0)` fallback).
    pub fn finalize_with_optional_3di<S: VaultStorage>(
        self,
        struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
    ) -> anyhow::Result<Option<PooledEpistasisResult>> {
        Ok(self.finalize_inner(None, struct_aug))
    }

    /// Finalizes the staged sequence pool **only** when the pooled (+ optional `RM-161` 3Di) MSA
    /// strictly improves effective depth over `primary_neff` with
    /// `(pooled_cluster_count > 1 || added_structural_rows > 0)` and finite
    /// `reported_effective_neff.max(1.0) > primary_neff` (`INV-LANE7-POOL-REDUNDANCY-ELIM-2`).
    ///
    /// Returns `None` before invoking `finalize_pooled_profile_and_table` (skipping column
    /// summarization, bitmask packing, damped MI epistasis, GEMME, and Potts) whenever the pool
    /// does not strictly improve over `primary_neff` or either depth is non-finite.
    #[must_use]
    pub fn finalize_if_improves_over<S: VaultStorage>(
        self,
        primary_neff: f32,
        struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
    ) -> Option<PooledEpistasisResult> {
        self.finalize_inner(Some(primary_neff), struct_aug)
    }

    fn finalize_inner<S: VaultStorage>(
        mut self,
        min_neff_exclusive: Option<f32>,
        struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
    ) -> Option<PooledEpistasisResult> {
        let is_tenant_filtered = self.params.filtered_seqs.is_some();
        let fused = apply_structural_msa_augmentation_to_builder(
            self.anchor_residues,
            &mut self.builder,
            self.ekeberg,
            is_tenant_filtered,
            struct_aug,
        );
        let has_struct_rescue = fused.added_structural_rows >= STRUCTURAL_ORPHAN_MIN_HOMOLOG_ROWS;
        let report_cid = self
            .report_cid
            .or_else(|| has_struct_rescue.then(|| ClusterId::new(0)).flatten());
        let report_cid = report_cid?;
        if self.builder.n_rows == 0
            || (self.pooled_cluster_count == 0 && fused.added_structural_rows == 0)
        {
            return None;
        }
        if let Some(primary_neff) = min_neff_exclusive {
            let improves = fused.reported_effective_neff.is_finite()
                && primary_neff.is_finite()
                && (self.pooled_cluster_count > 1 || fused.added_structural_rows > 0)
                && fused.reported_effective_neff.max(1.0) > primary_neff;
            if !improves {
                return None;
            }
        }

        let n_rows = self.builder.n_rows;
        let anchor_bytes = pvault_core::simd::residue_slice_as_u8(self.anchor_residues);
        let total_seqs_u32 = u32::try_from(n_rows).unwrap_or(u32::MAX);
        let (clade_profile, hoisted) = finalize_pooled_profile_and_table(PooledFinalizeSpec {
            cluster_id: report_cid,
            anchor_residues: self.anchor_residues,
            builder: &self.builder,
            ekeberg_weights: &fused.ekeberg.weights,
            ekeberg_neff: fused.ekeberg.neff,
            reported_effective_neff: fused.reported_effective_neff,
            col_weights: &fused.col_weights,
            stratify_ref: anchor_bytes,
            has_pinned_row0: true,
            total_cluster_seqs: total_seqs_u32,
            max_active_cols: self.params.max_active_cols,
            top_k: self.params.top_k,
            apc_init: self.params.apc_init,
            potts_column_scope: self.params.potts_column_scope,
            potts_policy: self.params.potts_policy,
            gemme_policy: self.params.gemme_policy,
        });

        Some(PooledEpistasisResult {
            clade_profile,
            hoisted,
            pooled_cluster_count: self.pooled_cluster_count,
            pooled_raw_seqs: n_rows,
            structural_aug: fused.outcome,
            resolved_3d_ca_coords: fused.resolved_3d_ca_coords,
        })
    }
}

/// Runs the full sequence-only multi-cluster pooling pipeline (Pass-1, Pass-2 PSSM, conditional
/// excised-domain host containment, conditional sparse-clade top-up, and conditional `env_vaults`
/// federation) and returns a [`StagedSequencePool`] ready for optional `pfam_a` comparison and
/// `RM-161` `State3Di` finalization (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
pub fn stage_pooled_sequence_msa_with_env_vaults<'a, S: VaultStorage>(
    reader: &VaultReader<S>,
    env_vaults: &[&VaultReader<S>],
    anchor_residues: &'a [Residue],
    params: &'a PooledEpistasisParams<'a>,
) -> Option<StagedSequencePool<'a>> {
    let l_cols = anchor_residues.len();
    if l_cols == 0 || l_cols > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return None;
    }

    let mut state = init_pass1_sequence_pool_state(reader, anchor_residues, params);
    let pass1_neff = state.ekeberg.neff;
    let escalation_state = match params.pass2_policy.pass2_neff_floor() {
        None => PoolEscalationState::SkippedByPolicy,
        Some(floor) if pass1_neff.is_finite() && pass1_neff >= floor => {
            PoolEscalationState::SatisfiedAtPass1
        }
        Some(_) => PoolEscalationState::Escalated,
    };
    let _pass_outcome =
        maybe_expand_with_pssm_pass2(reader, anchor_residues, params, None, &mut state);

    let (excised_outcome, excised_bounds) = maybe_expand_excised_domain_hosts(
        reader,
        anchor_residues,
        params,
        escalation_state,
        &mut state,
    );
    if matches!(
        excised_outcome,
        ExcisedDomainSearchOutcome::ExpandedMultiDomainHosts { added_clusters } if added_clusters > 0
    ) {
        let _excised_pass2 = maybe_expand_with_pssm_pass2(
            reader,
            anchor_residues,
            params,
            excised_bounds,
            &mut state,
        );
    }

    maybe_topup_sparse_clade_orthologs(
        reader,
        anchor_residues,
        params,
        escalation_state,
        &mut state,
    );

    let allow_env_federation = allows_downstream_escalation(params.pass2_policy, escalation_state);
    let primary_pooled_neff = state.ekeberg.neff;
    let mut first_env_cid: Option<ClusterId> = None;
    if allow_env_federation
        && primary_pooled_neff < POOLED_EPISTASIS_ENVDB_FEDERATION_NEFF_FLOOR
        && !env_vaults.is_empty()
        && params.filtered_seqs.is_none()
    {
        let (env_added_rows, env_cid) = federate_env_vaults_non_destructively(
            reader,
            env_vaults,
            anchor_residues,
            params,
            excised_bounds,
            &mut state.builder,
            &mut state.pooled_cluster_count,
        );
        first_env_cid = env_cid;
        if env_added_rows > 0 && state.builder.n_rows > 0 {
            state.recompute_ekeberg(l_cols);
        }
    }

    let report_cid = params
        .primary_cluster_id
        .or_else(|| state.plans.first().map(|p| p.cluster_id))
        .or(first_env_cid);

    Some(StagedSequencePool {
        anchor_residues,
        params,
        report_cid,
        builder: state.builder,
        pooled_cluster_count: state.pooled_cluster_count,
        ekeberg: state.ekeberg,
        pass1_neff,
        escalation_state,
    })
}

/// Builds a direct zero-`.a3m` multi-cluster match-column pooled [`CladeConservationProfile`]
/// and [`HoistedClusterEpistasisTable`] with conditional excised-domain multi-domain host
/// containment (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`), shallow-MSA depth scaling (`<= 4,096`
/// internal rows), conditional auxiliary `env_vaults` federation (`INV-MSA-POOL-QUALITY-1`),
/// and optional `RM-161` `State3Di` structural-homolog shallow-MSA augmentation
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
pub fn build_pooled_epistasis_table_with_env_and_3di<S: VaultStorage, P: VaultStorage>(
    reader: &VaultReader<S>,
    env_vaults: &[&VaultReader<S>],
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    struct_aug: Option<&StructuralMsaAugInput<'_, P>>,
) -> anyhow::Result<Option<PooledEpistasisResult>> {
    let Some(staged) =
        stage_pooled_sequence_msa_with_env_vaults(reader, env_vaults, anchor_residues, params)
    else {
        return Ok(None);
    };
    staged.finalize_with_optional_3di(struct_aug)
}

/// Builds a direct zero-`.a3m` multi-cluster match-column pooled [`CladeConservationProfile`]
/// and [`HoistedClusterEpistasisTable`] with conditional excised-domain multi-domain host
/// containment (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`), shallow-MSA depth scaling (`<= 4,096`
/// internal rows), and conditional auxiliary `env_vaults` federation strictly when primary pooled
/// `Neff < 30.0` and `filtered_seqs.is_none()` (`INV-MSA-POOL-QUALITY-1`).
pub fn build_pooled_epistasis_table_with_env_vaults<S: VaultStorage>(
    reader: &VaultReader<S>,
    env_vaults: &[&VaultReader<S>],
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> anyhow::Result<Option<PooledEpistasisResult>> {
    build_pooled_epistasis_table_with_env_and_3di::<S, S>(
        reader,
        env_vaults,
        anchor_residues,
        params,
        None,
    )
}

/// Owned external pre-aligned flat `N × L` canonical AA matrix (`0..20` = AA, `20` = gap) and
/// CSR per-row insertion events feeding [`build_epistasis_table_from_external_flat_msa`].
#[derive(Clone, Debug)]
pub struct ExternalFlatMsaMatrix {
    /// Anchor wild-type residues defining the `L` match columns (`1..=POOLED_EPISTASIS_MAX_QUERY_LEN`).
    pub anchor_residues: Vec<Residue>,
    /// Row-major `n_rows × anchor_residues.len()` matrix (`row 0` is the pinned anchor sequence).
    pub flat_msa: Vec<u8>,
    /// Number of aligned rows (`flat_msa.len() == n_rows * anchor_residues.len()`).
    pub n_rows: usize,
    /// Flat 1D CSR per-row insertion offsets (`len() == n_rows + 1`).
    pub row_ins_offsets: Vec<u32>,
    /// Flat 1D CSR per-row insertion events `(col_u16, total_len)` sorted ascending by `col_u16`.
    pub row_ins_events: Vec<(u16, u32)>,
}

/// Builds a [`CladeConservationProfile`] and [`HoistedClusterEpistasisTable`] directly from an
/// external pre-aligned [`ExternalFlatMsaMatrix`] (e.g., a standalone `.a2m`/`.a3m` MSA), running
/// the exact same extended-pool row compaction, Ekeberg (2013) sequence weighting, `<= 1,024`-row
/// identity-stratified `SampledRowBitmask` construction, GEMME, and Potts pipeline as vault pooling.
#[cfg(test)]
#[must_use]
pub(crate) fn build_epistasis_table_from_external_flat_msa(
    msa: ExternalFlatMsaMatrix,
    params: &PooledEpistasisParams<'_>,
) -> Option<PooledEpistasisResult> {
    build_epistasis_table_from_external_flat_msa_with_scope(
        msa,
        params,
        pvault_core::epistasis::GemmeDistanceScope::AlignedDomainColumns,
    )
}

/// Builds a [`PooledEpistasisResult`] from an external pre-aligned [`ExternalFlatMsaMatrix`]
/// using an explicit [`pvault_core::epistasis::GemmeDistanceScope`].
#[must_use]
pub fn build_epistasis_table_from_external_flat_msa_with_scope(
    msa: ExternalFlatMsaMatrix,
    params: &PooledEpistasisParams<'_>,
    distance_scope: pvault_core::epistasis::GemmeDistanceScope,
) -> Option<PooledEpistasisResult> {
    let gemme_policy = match distance_scope {
        pvault_core::epistasis::GemmeDistanceScope::AlignedDomainColumns => {
            GemmeBuildPolicy::FromFlatMsaAlignedDomain
        }
        pvault_core::epistasis::GemmeDistanceScope::FullQuery => {
            GemmeBuildPolicy::FromFlatMsaFullQuery
        }
    };
    build_external_flat_msa_inner::<_, pvault_storage::backend::LocalMmapStorage>(
        msa,
        params,
        gemme_policy,
        None::<(
            pvault_core::epistasis::GemmeDistanceScope,
            fn(&mut pvault_core::epistasis::GemmeStreamingStats),
        )>,
        None,
    )
}

/// Builds a [`PooledEpistasisResult`] from an external pre-aligned [`ExternalFlatMsaMatrix`]
/// using an explicit [`pvault_core::epistasis::GemmeDistanceScope`] and optional `RM-161`
/// `State3Di` structural-homolog shallow-MSA augmentation (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
#[cfg(test)]
#[must_use]
pub(crate) fn build_epistasis_table_from_external_flat_msa_with_3di<S: VaultStorage>(
    msa: ExternalFlatMsaMatrix,
    params: &PooledEpistasisParams<'_>,
    distance_scope: pvault_core::epistasis::GemmeDistanceScope,
    struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
) -> Option<PooledEpistasisResult> {
    let gemme_policy = match distance_scope {
        pvault_core::epistasis::GemmeDistanceScope::AlignedDomainColumns => {
            GemmeBuildPolicy::FromFlatMsaAlignedDomain
        }
        pvault_core::epistasis::GemmeDistanceScope::FullQuery => {
            GemmeBuildPolicy::FromFlatMsaFullQuery
        }
    };
    build_external_flat_msa_inner(
        msa,
        params,
        gemme_policy,
        None::<(
            pvault_core::epistasis::GemmeDistanceScope,
            fn(&mut pvault_core::epistasis::GemmeStreamingStats),
        )>,
        struct_aug,
    )
}

/// Builds a [`PooledEpistasisResult`] from an external pre-aligned [`ExternalFlatMsaMatrix`]
/// where `T_JET` is built from `msa` (`<= 4,096` rows) and `PE_Ind`/`PE_Epi` are streamed via
/// `stream_rows` into a bounded [`pvault_core::epistasis::GemmeStreamingStats`] accumulator
/// (`INV-GEMME-STREAMING-20K-11`, zero extra `flat_msa` clone).
#[must_use]
pub fn build_epistasis_table_from_external_flat_msa_with_gemme_stream<F>(
    msa: ExternalFlatMsaMatrix,
    params: &PooledEpistasisParams<'_>,
    distance_scope: pvault_core::epistasis::GemmeDistanceScope,
    stream_rows: F,
) -> Option<PooledEpistasisResult>
where
    F: FnOnce(&mut pvault_core::epistasis::GemmeStreamingStats),
{
    build_external_flat_msa_inner::<F, pvault_storage::backend::LocalMmapStorage>(
        msa,
        params,
        GemmeBuildPolicy::DeferredToCaller,
        Some((distance_scope, stream_rows)),
        None,
    )
}

/// Builds a streaming-GEMME [`PooledEpistasisResult`] from an external [`ExternalFlatMsaMatrix`]
/// with optional `RM-161` `State3Di` structural-homolog shallow-MSA augmentation, streaming any
/// appended structural rows into `GemmeStreamingStats` alongside `stream_rows` for exact parity
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`, `INV-GEMME-STREAMING-20K-11`).
#[cfg(test)]
#[must_use]
pub(crate) fn build_epistasis_table_from_external_flat_msa_with_gemme_stream_and_3di<
    F,
    S: VaultStorage,
>(
    msa: ExternalFlatMsaMatrix,
    params: &PooledEpistasisParams<'_>,
    distance_scope: pvault_core::epistasis::GemmeDistanceScope,
    stream_rows: F,
    struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
) -> Option<PooledEpistasisResult>
where
    F: FnOnce(&mut pvault_core::epistasis::GemmeStreamingStats),
{
    build_external_flat_msa_inner(
        msa,
        params,
        GemmeBuildPolicy::DeferredToCaller,
        Some((distance_scope, stream_rows)),
        struct_aug,
    )
}

fn build_external_flat_msa_inner<F, S: VaultStorage>(
    msa: ExternalFlatMsaMatrix,
    params: &PooledEpistasisParams<'_>,
    gemme_policy: GemmeBuildPolicy,
    stream_spec: Option<(pvault_core::epistasis::GemmeDistanceScope, F)>,
    struct_aug: Option<&StructuralMsaAugInput<'_, S>>,
) -> Option<PooledEpistasisResult>
where
    F: FnOnce(&mut pvault_core::epistasis::GemmeStreamingStats),
{
    let l_cols = msa.anchor_residues.len();
    if l_cols == 0
        || l_cols > POOLED_EPISTASIS_MAX_QUERY_LEN
        || msa.n_rows == 0
        || msa.flat_msa.len() != msa.n_rows.saturating_mul(l_cols)
        || msa.row_ins_offsets.len() != msa.n_rows.saturating_add(1)
    {
        return None;
    }
    let ext_max = extended_pool_max_rows(l_cols);
    let mut builder = FlatMsaBuilder {
        l_cols,
        quota_policy: ClusterQuotaPolicy::extended_from_params(params.max_seqs_per_cluster),
        max_total_rows: ext_max,
        entity_kind: VaultEntityKind::FullLengthProtein,
        flat_msa: msa.flat_msa,
        row_ins_offsets: msa.row_ins_offsets,
        row_ins_events: msa.row_ins_events,
        n_rows: msa.n_rows,
        pinned_primary_member: None,
        pinned_parent_row: None,
    };
    let anchor_bytes = pvault_core::simd::residue_slice_as_u8(&msa.anchor_residues);
    if builder.n_rows > ext_max {
        builder.compact_to_target_rows(anchor_bytes, true, ext_max);
    }
    let seq_row_count = builder.n_rows;
    let ekeberg = compute_ekeberg_weights_and_neff(&builder.flat_msa, seq_row_count, l_cols);
    let fused = apply_structural_msa_augmentation_to_builder(
        &msa.anchor_residues,
        &mut builder,
        ekeberg,
        params.filtered_seqs.is_some(),
        struct_aug,
    );
    let report_cid = params.primary_cluster_id.or_else(|| ClusterId::new(0))?;
    let n_rows = builder.n_rows;
    let total_seqs_u32 = u32::try_from(n_rows).unwrap_or(u32::MAX);
    let (clade_profile, mut hoisted) = finalize_pooled_profile_and_table(PooledFinalizeSpec {
        cluster_id: report_cid,
        anchor_residues: &msa.anchor_residues,
        builder: &builder,
        ekeberg_weights: &fused.ekeberg.weights,
        ekeberg_neff: fused.ekeberg.neff,
        reported_effective_neff: fused.reported_effective_neff,
        col_weights: &fused.col_weights,
        stratify_ref: anchor_bytes,
        has_pinned_row0: true,
        total_cluster_seqs: total_seqs_u32,
        max_active_cols: params.max_active_cols,
        top_k: params.top_k,
        apc_init: params.apc_init,
        potts_column_scope: params.potts_column_scope,
        potts_policy: params.potts_policy,
        gemme_policy,
    });
    if let Some((scope, stream_fn)) = stream_spec
        && let Some(mut stats) = pvault_core::epistasis::prepare_gemme_streaming_stats(
            &msa.anchor_residues,
            &builder.flat_msa,
            n_rows,
            clade_profile.neff,
            scope,
            pvault_core::epistasis::GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
        )
    {
        stream_fn(&mut stats);
        // Mode A streaming GEMME parity: stream any RM-161 structural rows appended beyond
        // `seq_row_count` into `GemmeStreamingStats` so T_JET, PE_Ind, and PE_Epi match.
        for r in seq_row_count..n_rows {
            stats.push_row(&builder.flat_msa[r * l_cols..(r + 1) * l_cols]);
        }
        if let Some(gemme) = stats.finish() {
            hoisted = hoisted.with_gemme_result(gemme);
        }
    }
    Some(PooledEpistasisResult {
        clade_profile,
        hoisted,
        pooled_cluster_count: 1,
        pooled_raw_seqs: n_rows,
        structural_aug: fused.outcome,
        resolved_3d_ca_coords: fused.resolved_3d_ca_coords,
    })
}

fn select_fallback_cluster_member_ids(
    meta: &pvault_core::types::RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    max_rows: usize,
) -> (Vec<u32>, bool) {
    if max_rows == 0 {
        return (Vec::new(), false);
    }
    let seq_range = meta.seq_id_range();
    let centroid_admitted = filtered_seqs.is_none_or(|bm| bm.contains(meta.first_seq_id));
    let mut selected = Vec::with_capacity(max_rows.min(seq_range.len()));
    if centroid_admitted {
        selected.push(meta.first_seq_id);
    }
    let rem_cap = max_rows.saturating_sub(selected.len());
    if rem_cap == 0 {
        return (selected, centroid_admitted);
    }
    if let Some(bm) = filtered_seqs {
        let non_centroids: Vec<u32> = bm
            .range(seq_range)
            .filter(|&id| id != meta.first_seq_id)
            .collect();
        if non_centroids.len() <= rem_cap {
            selected.extend(non_centroids);
        } else {
            for s in 0..rem_cap {
                let idx = (s * non_centroids.len()) / rem_cap;
                selected.push(non_centroids[idx]);
            }
        }
    } else {
        let non_cent_start = meta.first_seq_id.saturating_add(1);
        let non_cent_count = seq_range.end.saturating_sub(non_cent_start) as usize;
        if non_cent_count <= rem_cap {
            selected.extend(non_cent_start..seq_range.end);
        } else {
            for s in 0..rem_cap {
                let off = u32::try_from((s * non_cent_count) / rem_cap).unwrap_or(0);
                selected.push(non_cent_start.saturating_add(off));
            }
        }
    }
    (selected, centroid_admitted)
}

fn canonicalize_centroid_row_insertions(
    committed_ins: &[(usize, u32)],
    last_non_gap_col: usize,
    out: &mut Vec<(u16, u32)>,
) {
    out.clear();
    for &(col_idx, ins_len) in committed_ins {
        if ins_len == 0 || col_idx >= last_non_gap_col {
            continue;
        }
        let Ok(col_u16) = u16::try_from(col_idx) else {
            continue;
        };
        if let Some(existing) = out.iter_mut().find(|e| e.0 == col_u16) {
            existing.1 = existing.1.saturating_add(ins_len);
        } else {
            out.push((col_u16, ins_len));
        }
    }
    out.sort_unstable_by_key(|&(col, _)| col);
}

struct FallbackDecodeCtx<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    cluster_id: ClusterId,
    meta: &'a pvault_core::types::RawClusterMeta,
    profile: &'a crate::reader::CentroidProfile,
    block_bytes: &'a [u8],
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
    centroid_admitted: bool,
}

fn decode_fallback_cluster_rows(
    ctx: &FallbackDecodeCtx<'_>,
    sampled_ids: &[u32],
    builder: &mut FlatMsaBuilder,
) -> bool {
    let c_len = ctx.profile.residues.len();
    let tables = &ctx.view.header().global_rans_cdfs;
    let mut scratch = PoolMemberScratch::new(c_len, c_len);
    let mut has_pinned_row0 = false;

    for &raw_id in sampled_ids {
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = ctx
            .view
            .resolve_cluster_member(ctx.cluster_id, ctx.meta, seq_id)
        else {
            continue;
        };
        scratch.scratch_row.fill(FLAT_MSA_GAP_BYTE);
        scratch.committed_ins.clear();
        scratch.row_ins.clear();
        let mut non_gap = 0usize;
        let mut last_non_gap = 0usize;
        match role {
            ClusterMemberRole::Centroid => {
                for (i, &res) in ctx.profile.residues.iter().enumerate() {
                    let b = res.as_u8();
                    if b < FLAT_MSA_GAP_BYTE {
                        scratch.scratch_row[i] = b;
                        non_gap += 1;
                    }
                }
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let Some(rec) = role.slice_from_block(ctx.block_bytes) else {
                    continue;
                };
                let dctx = DeltaDecodeContext {
                    tables,
                    luts: ctx.luts,
                    centroid: &ctx.profile.residues,
                    col_entropy_bins: &ctx.profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if decode_record_cols_and_insertions(
                    &dctx,
                    rec,
                    &mut scratch.col_bytes_buf,
                    &mut scratch.pending_ins,
                    &mut scratch.committed_ins,
                )
                .is_err()
                {
                    continue;
                }
                for (i, &b) in scratch.col_bytes_buf.iter().enumerate() {
                    if b < FLAT_MSA_GAP_BYTE {
                        scratch.scratch_row[i] = b;
                        non_gap += 1;
                        last_non_gap = i;
                    }
                }
                if non_gap >= 2 {
                    canonicalize_centroid_row_insertions(
                        &scratch.committed_ins,
                        last_non_gap,
                        &mut scratch.row_ins,
                    );
                }
            }
        }
        if non_gap == 0 {
            continue;
        }
        if builder.n_rows == 0 && ctx.centroid_admitted && raw_id == ctx.meta.first_seq_id {
            has_pinned_row0 = true;
        }
        builder.push_row_with_insertions(&scratch.scratch_row, &scratch.row_ins);
    }
    has_pinned_row0
}

fn project_query_onto_centroid(
    anchor_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Option<Vec<u8>> {
    let aligned_pairs = aligned_pairs_from_frame_projection(anchor_residues, centroid_residues);
    if aligned_pairs.is_empty() {
        return None;
    }
    let c_len = centroid_residues.len();
    let mut query_on_centroid = vec![FLAT_MSA_GAP_BYTE; c_len];
    let mut has_aligned_aa = false;
    for &pair in &aligned_pairs {
        if let Some(&res) = anchor_residues.get(usize::from(pair.anchor_col)) {
            let b = res.as_u8();
            if b < FLAT_MSA_GAP_BYTE && usize::from(pair.centroid_col) < c_len {
                query_on_centroid[usize::from(pair.centroid_col)] = b;
                has_aligned_aa = true;
            }
        }
    }
    has_aligned_aa.then_some(query_on_centroid)
}

/// Builds a subfamily-aware, centroid-frame [`PooledEpistasisResult`] for a broad-superfamily
/// domain fallback cluster (e.g., `pfam_a_fallback`, `INV-MSA-POOL-QUALITY-1`).
///
/// Preserves the Pfam cluster centroid coordinate frame (so downstream fusion observes truthful
/// `wt_id_frac` and zero unaligned flanking residues), enforces strict tenant filtering via
/// `params.filtered_seqs`, weights each member's AA frequency contribution by
/// `w_s^col = w_s^Ekeberg * subfamily_proximity_weight(u_s)` while preserving exact Ekeberg
/// occupancy homogeneity, and caps memory at `<= 8 MiB` / `<= 2,048` rows with intrinsic
/// insertion-aware `> 1,024 -> 1,024` stratification for `SampledRowBitmask` and `PVEP` v5.
pub fn build_subfamily_weighted_cluster_epistasis_table<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    cluster_id: ClusterId,
    params: &PooledEpistasisParams<'_>,
) -> anyhow::Result<Option<PooledEpistasisResult>> {
    if anchor_residues.is_empty() {
        return Ok(None);
    }
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(cluster_id) else {
        return Ok(None);
    };
    let Ok(profile) = reader.unpack_centroid_profile(cluster_id) else {
        return Ok(None);
    };
    let c_len = profile.residues.len();
    if c_len == 0 || c_len > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return Ok(None);
    }

    let Some(query_on_centroid) = project_query_onto_centroid(anchor_residues, &profile.residues)
    else {
        return Ok(None);
    };

    let max_pool_rows = extended_pool_max_rows(c_len);
    let (sampled_ids, centroid_admitted) =
        select_fallback_cluster_member_ids(&meta, params.filtered_seqs, max_pool_rows);
    if sampled_ids.is_empty() {
        return Ok(None);
    }

    let block_bytes = if meta.member_count > 1 {
        let Some(extent) = meta.delta_extent() else {
            return Ok(None);
        };
        let Ok(bytes) = reader.storage().fetch_extent(extent) else {
            return Ok(None);
        };
        bytes
    } else {
        bytes::Bytes::new()
    };

    let mut builder = FlatMsaBuilder::new_with_row_cap(
        c_len,
        max_pool_rows,
        ClusterQuotaPolicy::FixedPerCluster(max_pool_rows),
        reader.entity_kind(),
    );
    let has_pinned_row0 = decode_fallback_cluster_rows(
        &FallbackDecodeCtx {
            view: &view,
            cluster_id,
            meta: &meta,
            profile: &profile,
            block_bytes: &block_bytes,
            luts: reader.decode_luts(),
            centroid_admitted,
        },
        &sampled_ids,
        &mut builder,
    );
    if builder.n_rows == 0 {
        return Ok(None);
    }

    let n_rows = builder.n_rows;
    let ekeberg = compute_ekeberg_weights_and_neff(&builder.flat_msa, n_rows, c_len);
    let col_weights: Vec<f32> = ekeberg
        .weights
        .iter()
        .enumerate()
        .map(|(r, &w_ek)| {
            let row = &builder.flat_msa[r * c_len..(r + 1) * c_len];
            let u_s = non_gap_identity_to_ref(row, &query_on_centroid);
            w_ek * subfamily_proximity_weight(u_s)
        })
        .collect();

    let (clade_profile, hoisted) = finalize_pooled_profile_and_table(PooledFinalizeSpec {
        cluster_id,
        anchor_residues: &profile.residues,
        builder: &builder,
        ekeberg_weights: &ekeberg.weights,
        ekeberg_neff: ekeberg.neff,
        reported_effective_neff: ekeberg.neff,
        col_weights: &col_weights,
        stratify_ref: &query_on_centroid,
        has_pinned_row0,
        total_cluster_seqs: meta.member_count,
        max_active_cols: params.max_active_cols,
        top_k: params.top_k,
        apc_init: params.apc_init,
        potts_column_scope: params.potts_column_scope,
        potts_policy: params.potts_policy,
        gemme_policy: params.gemme_policy,
    });

    Ok(Some(PooledEpistasisResult {
        clade_profile,
        hoisted,
        pooled_cluster_count: 1,
        pooled_raw_seqs: n_rows,
        structural_aug: StructuralAugmentationOutcome::NotRequested,
        resolved_3d_ca_coords: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    fn residues_from_str(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn test_ekeberg_sequence_weights_symmetry_duplicate_invariance_and_disjoint_gaps() {
        // 3 identical copies of seq A (20 cols) + 1 diverged seq B (50% id) + 1 disjoint-gap seq C
        let l = 20usize;
        let seq_a = [0u8; 20];
        let mut seq_b = [0u8; 20];
        for slot in &mut seq_b[10..] {
            *slot = 1;
        }
        // Disjoint partial hits: seq_c has residues on [0..10], seq_d on [10..20] -> union == 20, matches == 0
        let mut seq_c = [FLAT_MSA_GAP_BYTE; 20];
        seq_c[..10].fill(2);
        let mut seq_d = [FLAT_MSA_GAP_BYTE; 20];
        seq_d[10..].fill(3);

        let mut flat = Vec::new();
        flat.extend_from_slice(&seq_a);
        flat.extend_from_slice(&seq_a);
        flat.extend_from_slice(&seq_a);
        flat.extend_from_slice(&seq_b);
        flat.extend_from_slice(&seq_c);
        flat.extend_from_slice(&seq_d);

        let w = compute_ekeberg_sequence_weights(&flat, 6, l);
        assert_eq!(w.len(), 6);
        // 3 identical copies each have m_s = 3 -> weight = 1/3 -> total weight = 1.0 (duplicate-invariant!)
        for &wi in &w[..3] {
            assert!((wi - (1.0 / 3.0)).abs() < 1e-6, "got {wi}");
        }
        assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-6);
        assert!((w[3] - 1.0).abs() < 1e-6);
        assert!((w[4] - 1.0).abs() < 1e-6);
        assert!((w[5] - 1.0).abs() < 1e-6);
        assert!((w.iter().sum::<f32>() - 4.0).abs() < 1e-5);

        // Permutation invariance: reverse row order -> identical total weight and reversed per-row weights
        let mut rev_flat = Vec::new();
        for r in (0..6).rev() {
            rev_flat.extend_from_slice(&flat[r * l..(r + 1) * l]);
        }
        let w_rev = compute_ekeberg_sequence_weights(&rev_flat, 6, l);
        for r in 0..6 {
            assert!((w[r] - w_rev[5 - r]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_pooled_epistasis_pools_homologs_respects_tenant_filter_and_4096_cap()
    -> anyhow::Result<()> {
        let base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let mut sto =
            format!("# STOCKHOLM 1.0\n#=GF ID PrimaryShallow\n#=GF AC PF80001.1\nP00 {base}\n//\n");
        // Add 6 distinct homologous clusters at ~60-75% identity to `base`, each with 4 members
        let alts = *b"VLIMFY";
        for (c_idx, &alt) in alts.iter().enumerate() {
            let _ = writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID HomologCluster{c_idx}\n#=GF AC PF8000{}.1",
                c_idx + 2
            );
            for m in 0..4usize {
                let mut seq = base.as_bytes().to_vec();
                let slen = seq.len();
                for pos in (0..slen).step_by(4) {
                    seq[(pos + c_idx) % slen] = alt;
                }
                if m > 0 {
                    seq[(m * 3) % slen] = b'A';
                }
                let s = std::str::from_utf8(&seq)?;
                let _ = writeln!(sto, "H{c_idx}_{m} {s}");
            }
            sto.push_str("//\n");
        }

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("pooled_epistasis.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(base);
        let primary_cid = reader.resolve_cluster(
            pvault_storage::reader::ClusterSelector::ByFamily("PF80001.1"),
        )?;
        let primary_first_sid = reader
            .cluster_meta(primary_cid)
            .expect("primary cluster meta")
            .first_seq_id;

        // 1. Unfiltered pooling should pool > 1 cluster and boost Neff above singleton 1.0
        let res = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(primary_cid),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("pooled result");
        assert!(
            res.pooled_cluster_count >= 2,
            "expected >= 2 pooled clusters, got {}",
            res.pooled_cluster_count
        );
        assert!(
            res.clade_profile.neff > 2.0,
            "expected pooled Neff > 2.0, got {}",
            res.clade_profile.neff
        );
        assert_eq!(
            res.hoisted.effective_neff.to_bits(),
            res.clade_profile.neff.to_bits()
        );

        // 2. Tenant isolation: restricting candidate_seqs strictly to primary cluster's SeqId must NOT decode other clusters
        let mut tenant_bm = RoaringBitmap::new();
        tenant_bm.insert(primary_first_sid);
        let res_tenant = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(primary_cid),
                filtered_seqs: Some(&tenant_bm),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("tenant pooled result");
        assert_eq!(res_tenant.pooled_cluster_count, 1);
        assert!(
            res_tenant.clade_profile.neff <= 1.01,
            "expected singleton tenant Neff <= 1.01, got {}",
            res_tenant.clade_profile.neff
        );

        // 3. Oversized anchor (> 4,096 aa) must abstain cleanly with Ok(None)
        let huge = vec![Residue::A; POOLED_EPISTASIS_MAX_QUERY_LEN + 1];
        assert!(
            build_pooled_epistasis_table(&reader, &huge, &PooledEpistasisParams::default())?
                .is_none()
        );

        Ok(())
    }

    #[test]
    fn test_pooled_epistasis_rejects_low_complexity_repeats_and_admits_single_domain_homolog()
    -> anyhow::Result<()> {
        // 448-aa multi-domain SPG1-like query: 196-aa poly-Ala low-complexity flank + 56-aa GB1 domain + 196-aa flank.
        let flank: String = "A".repeat(196);
        let gb1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE";
        let full_query = format!("{flank}{gb1}{flank}");
        assert_eq!((flank.len(), gb1.len(), full_query.len()), (196, 56, 448));

        // Low-complexity 75%-Ala/25%-Asp decoy: +2.5/col under Disabled (spurious hit), -0.5/col under LocalSlidingWindow20 (rejected).
        let repeat_decoy: String = "AAAD".repeat(70);
        let mut gb1_h1 = gb1.as_bytes().to_vec();
        gb1_h1[5] = b'V';
        gb1_h1[20] = b'I';
        gb1_h1[40] = b'F';
        let mut gb1_h2 = gb1.as_bytes().to_vec();
        gb1_h2[6] = b'V';
        gb1_h2[21] = b'L';
        gb1_h2[41] = b'Y';

        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Spg1Primary\n#=GF AC PF90001.1\n\
             SPG1_STRSG {full_query}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID LowCompDecoy\n#=GF AC PF90002.1\n\
             DECOY_0 {repeat_decoy}\nDECOY_1 {repeat_decoy}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Gb1Domain\n#=GF AC PF90003.1\n\
             GB1_0 {gb1}\nGB1_1 {}\nGB1_2 {}\n//\n",
            std::str::from_utf8(&gb1_h1)?,
            std::str::from_utf8(&gb1_h2)?
        );

        let mut writer = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::FullLengthProtein);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("spg1_domain_pooling.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(&full_query);
        let by_fam =
            |ac| reader.resolve_cluster(pvault_storage::reader::ClusterSelector::ByFamily(ac));
        let (primary_cid, decoy_cid, gb1_cid) = (
            by_fam("PF90001.1")?,
            by_fam("PF90002.1")?,
            by_fam("PF90003.1")?,
        );

        // Control check: legacy CompositionBiasMode::Disabled produces a spurious hit on the low-complexity decoy.
        let disabled_hits = reader.search_homologous_clusters_with_params(
            &anchor,
            &HomologSearchParams {
                min_pct_id: POOLED_EPISTASIS_MIN_CENTROID_PCT_ID,
                min_cov: 0,
                max_e_value: EValueThreshold::new(1e-2),
                comp_bias: CompositionBiasMode::Disabled,
                pass_mode: HomologSearchPassMode::TwoPassAdaptive,
                ..HomologSearchParams::default()
            },
        );
        assert!(disabled_hits.iter().any(|h| h.cluster_id == decoy_cid));

        let params = PooledEpistasisParams {
            primary_cluster_id: Some(primary_cid),
            ..PooledEpistasisParams::default()
        };
        let planned_cids: Vec<ClusterId> = collect_pooled_cluster_plans(&reader, &anchor, &params)
            .into_iter()
            .map(|p| p.cluster_id)
            .collect();
        assert!(!planned_cids.contains(&decoy_cid));
        assert!(planned_cids.contains(&gb1_cid));

        let res =
            build_pooled_epistasis_table(&reader, &anchor, &params)?.expect("pooled SPG1 result");
        assert_eq!(res.pooled_cluster_count, 2);
        assert!(res.clade_profile.columns[196].non_gap_count >= 4);
        assert_eq!(res.clade_profile.columns[0].non_gap_count, 2);
        Ok(())
    }

    fn make_test_pooling_hit(cov_q: u8, cov_t: u8, e_val: f64) -> TransitiveClusterHit {
        TransitiveClusterHit {
            cluster_id: ClusterId::new(0).unwrap(),
            centroid_seq_id: SeqId::new(0).unwrap(),
            alignment_score: 100,
            bit_score: 40.0,
            e_value: e_val,
            pct_id_to_query: 12,
            pct_id_aligned: 90,
            core_pct_id: 90,
            cov_query: cov_q,
            cov_target: cov_t,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 56).unwrap(),
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 56).unwrap(),
            centroid_len: 56,
            member_count: 3,
            aln_len: 56,
            matches_1d: 50,
            mismatches_1d: 6,
            gap_opens: 0,
            cigar: String::new(),
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        }
    }

    #[test]
    fn test_pooling_coverage_policy_enforces_cov_mode1_evalue_and_nan_fail_closed() {
        assert!(hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 100, 1e-10),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 100, 5e-3),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 100, f64::NAN),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 49, 1e-10),
            VaultEntityKind::FullLengthProtein,
            448
        ));

        // Unified E <= 1e-3 gate on cov_query >= 50% (closes 1e-3..1e-2 noise leak)
        assert!(hit_passes_pooling_coverage(
            &make_test_pooling_hit(80, 80, 1e-4),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(80, 80, 5e-3),
            VaultEntityKind::FullLengthProtein,
            448
        ));
    }

    #[test]
    fn test_pooling_paralog_filter_bits_per_col_and_reciprocal_coverage() {
        // Fail-closed on aln_len == 0, non-finite/non-positive bit_score, low bits/col paralog,
        // and chimeric multi-domain low reciprocal target coverage (unless high-confidence >= 0.50 bits/col)
        let mut zero_aln = make_test_pooling_hit(80, 80, 1e-10);
        zero_aln.aln_len = 0;
        assert!(!hit_passes_pooling_coverage(
            &zero_aln,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut nan_bits = make_test_pooling_hit(80, 80, 1e-10);
        nan_bits.bit_score = f32::NAN;
        assert!(!hit_passes_pooling_coverage(
            &nan_bits,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut distant_paralog = make_test_pooling_hit(80, 80, 1e-6);
        distant_paralog.bit_score = 12.0; // 12 / 56 = 0.214 < 0.25 bidir bits/col
        assert!(!hit_passes_pooling_coverage(
            &distant_paralog,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut remote_ortholog = make_test_pooling_hit(80, 80, 1e-6);
        remote_ortholog.bit_score = 15.0; // 15 / 56 = 0.268 >= 0.25 bidir bits/col
        assert!(hit_passes_pooling_coverage(
            &remote_ortholog,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut asym_repeat = make_test_pooling_hit(15, 80, 1e-5);
        asym_repeat.bit_score = 16.0; // 16 / 56 = 0.286 < 0.35 asymmetric bits/col
        assert!(!hit_passes_pooling_coverage(
            &asym_repeat,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut chimeric_paralog = make_test_pooling_hit(80, 10, 1e-8);
        chimeric_paralog.bit_score = 22.0; // 22 / 56 = 0.393 < 0.50, cov_target 10% < 15%
        assert!(!hit_passes_pooling_coverage(
            &chimeric_paralog,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut high_conf_fusion = make_test_pooling_hit(80, 10, 1e-20);
        high_conf_fusion.bit_score = 34.0; // 34 / 56 = 0.607 >= 0.50 bits/col
        assert!(hit_passes_pooling_coverage(
            &high_conf_fusion,
            VaultEntityKind::FullLengthProtein,
            448
        ));
    }

    #[test]
    fn test_pooled_epistasis_scaling_constants_trap_a_insertions_and_trap_b_smoothed_entropy()
    -> anyhow::Result<()> {
        assert_eq!(POOLED_EPISTASIS_MAX_CLUSTERS, 512);
        assert_eq!(POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER, 4);
        assert_eq!(POOLED_EPISTASIS_MATRIX_BUDGET_BYTES, 8 * 1024 * 1024);
        assert_eq!(POOLED_EPISTASIS_PASS1_MAX_ROWS, 2_048);
        assert_eq!(POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS, 4_096);
        assert_eq!(
            POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES,
            16 * 1024 * 1024
        );
        assert!((POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD - 100.0).abs() < 1e-6);

        // Long protein L = 1,500 must preserve full 2,048-row Pass-1 cap under the 8 MiB budget.
        let long_builder = FlatMsaBuilder::new(
            1_500,
            ClusterQuotaPolicy::from_params(POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER),
            VaultEntityKind::FullLengthProtein,
        );
        assert_eq!(long_builder.max_total_rows, POOLED_EPISTASIS_PASS1_MAX_ROWS);

        // Build a 2-cluster vault where Cluster 1 members carry an internal 3-aa insertion after
        // anchor column 19 (Trap A) while column 0 is invariant 'A' (Trap B smoothed entropy > 0).
        let base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID PrimaryIns\n#=GF AC PF81001.1\n\
             P00 {base}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID LoopInsCluster\n#=GF AC PF81002.1\n\
             H00 ACDEFGHIKLMNPQRSTVWY---ACDEFGHIKLMNPQRSTVWY\n\
             H01 ACDEFGHIKLMNPQRSTVWYGGGACDEFGHIKLMNPQRSTVWY\n\
             H02 ACDEFGHIKLMNPQRSTVWYSSSACDEFGHIKLMNPQRSTVWY\n\
             H03 ACDEFGHIKLMNPQRSTVWYTTTACDEFGHIKLMNPQRSTVWY\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("pooled_traps.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(base);
        let primary_cid = reader.resolve_cluster(
            pvault_storage::reader::ClusterSelector::ByFamily("PF81001.1"),
        )?;
        let res = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(primary_cid),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("pooled traps result");

        // Trap A: empirical column_insertion_counts must be non-empty at junction col 19!
        let ins_counts = res.hoisted.column_insertion_counts();
        assert!(
            !ins_counts.is_empty(),
            "pooled table must attach real empirical col_ins_counts (Trap A)"
        );
        assert!(
            ins_counts[19].ins_open_rows >= 3,
            "expected >= 3 internal insertion rows at col 19, got {:?}",
            ins_counts[19]
        );
        assert!(
            ins_counts[19].ins_total_residues >= 9,
            "expected >= 9 inserted residues at col 19, got {:?}",
            ins_counts[19]
        );
        // Insertion-tolerant loop column 19 must incur strictly less insertion-open penalty than core col 5!
        let prof = res.hoisted.column_indel_profiles();
        assert!(
            prof[19].ins_open_bits > prof[5].ins_open_bits,
            "loop col 19 ({}) must be strictly more insertion-tolerant than core col 5 ({})",
            prof[19].ins_open_bits,
            prof[5].ins_open_bits
        );

        // Trap B: invariant col 0 must have shannon_entropy == 0.0 yet Dirichlet smoothed_entropy > 0.0
        // computed using weighted `neff_col` (~1.0 on this 100%-identical match-column cluster -> ~0.76 bits).
        let col0 = &res.clade_profile.columns[0];
        assert_eq!(col0.shannon_entropy_bits, 0.0);
        assert!(
            col0.smoothed_entropy_bits > 0.05 && col0.smoothed_entropy_bits < 1.0,
            "Trap B: expected alpha=0.10 weighted-neff Dirichlet smoothed_entropy_bits in (0.05, 1.0), got {}",
            col0.smoothed_entropy_bits
        );
        Ok(())
    }

    #[test]
    fn test_rm155_twilight_zone_and_domain_fallback_admission_guards() {
        // 1. Twilight-zone hit (18% ID) admitted iff E <= 1e-5 && bits/col >= 0.35 && cov >= 50%.
        let mut tw = make_test_pooling_hit(80, 80, 1e-6);
        tw.pct_id_to_query = 18;
        tw.pct_id_aligned = 18;
        tw.bit_score = 22.4; // 22.4 / 56 = 0.40 >= 0.35
        assert!(hit_passes_pooling_coverage(
            &tw,
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(hit_passes_pooling_coverage(
            &tw,
            VaultEntityKind::DomainSlice,
            448
        ));
        assert_eq!(
            ClusterOrthologTier::from_hit(&tw, 100),
            ClusterOrthologTier::AsymmetricDomainHit
        );

        // Fails at E = 1e-4 (> 1e-5) or bits/col = 0.30 (< 0.35) or 14% ID (< 15%).
        let mut tw_bad_e = tw.clone();
        tw_bad_e.e_value = 1e-4;
        assert!(!hit_passes_pooling_coverage(
            &tw_bad_e,
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &tw_bad_e,
            VaultEntityKind::DomainSlice,
            448
        ));

        let mut tw_bad_bits = tw.clone();
        tw_bad_bits.bit_score = 16.8; // 0.30 < 0.35
        assert!(!hit_passes_pooling_coverage(
            &tw_bad_bits,
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &tw_bad_bits,
            VaultEntityKind::DomainSlice,
            448
        ));

        let mut below_15 = tw.clone();
        below_15.pct_id_to_query = 14;
        below_15.pct_id_aligned = 14;
        below_15.e_value = 1e-20;
        below_15.bit_score = 40.0;
        assert!(!hit_passes_pooling_coverage(
            &below_15,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        // 2. Domain-fallback guard rejects sub-25% aligned ID and admits >= 25%.
        assert!(!admits_domain_fallback_hit(&tw));
        let mut fb_ok = tw;
        fb_ok.pct_id_aligned = 25;
        assert!(admits_domain_fallback_hit(&fb_ok));
        let mut fb_nan = fb_ok.clone();
        fb_nan.e_value = f64::NAN;
        assert!(!admits_domain_fallback_hit(&fb_nan));
    }

    #[test]
    fn test_rm155_subfamily_weighted_fallback_preserves_centroid_frame_and_occupancy()
    -> anyhow::Result<()> {
        let centroid_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        // Close subfamily member (~85% to query, has 'W' at col 0) vs distant subfamily (~35% to query, has 'Y' at col 0).
        let mut query_bytes = centroid_str.as_bytes().to_vec();
        query_bytes[0] = b'W';
        query_bytes[1] = b'W';
        query_bytes[2] = b'W';
        let query_str = std::str::from_utf8(&query_bytes)?;
        let close_mem = query_str;
        let mut dist_bytes = b"YYYYYYYYYYYYYYYYYYYYYYYYYYACDEFGHIKLMNPQ".to_vec();
        dist_bytes.truncate(centroid_str.len());
        dist_bytes[0] = b'Y';
        let dist_mem = std::str::from_utf8(&dist_bytes)?;

        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID BroadSuperfamily\n#=GF AC PF82001.1\n\
             CENT {centroid_str}\n\
             CLOSE {close_mem}\n\
             DIST {dist_mem}\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::DomainSlice);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("pfam_subfamily.pvault");
        writer.finish(&path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;
        let cid = reader.resolve_cluster(pvault_storage::reader::ClusterSelector::ByFamily(
            "PF82001.1",
        ))?;
        let query_res = residues_from_str(query_str);
        let res = build_subfamily_weighted_cluster_epistasis_table(
            &reader,
            &query_res,
            cid,
            &PooledEpistasisParams::default(),
        )?
        .expect("subfamily fallback result");

        // 1. Centroid coordinate frame strictly preserved (never overwritten with anchor_residues).
        assert_eq!(
            res.hoisted.centroid_residues,
            residues_from_str(centroid_str)
        );
        assert_eq!(
            res.clade_profile.centroid_residues,
            residues_from_str(centroid_str)
        );
        // 2. Dimensional homogeneity: gapless column has exact occupancy == 1.0.
        assert!((res.clade_profile.columns[0].occupancy - 1.0).abs() < 1e-6);
        // 3. Close subfamily AA ('W') carries strictly higher frequency than distant subfamily AA ('Y') at col 0.
        let p_w = res.clade_profile.columns[0].aa_frequencies[Residue::W.as_usize()];
        let p_y = res.clade_profile.columns[0].aa_frequencies[Residue::Y.as_usize()];
        assert!(
            p_w > p_y,
            "expected close subfamily W ({p_w}) > distant Y ({p_y})"
        );

        // 4. Strict monotonic proximity weight bounds + fail-closed NaN.
        assert!((subfamily_proximity_weight(0.0) - 0.15).abs() < 1e-6);
        assert!((subfamily_proximity_weight(1.0) - 1.0).abs() < 1e-6);
        assert!((subfamily_proximity_weight(f32::NAN) - 0.15).abs() < 1e-6);
        assert!(subfamily_proximity_weight(0.8) > subfamily_proximity_weight(0.3));

        // 5. Tenant isolation: empty filtered_seqs fails closed to Ok(None).
        let empty_bm = RoaringBitmap::new();
        assert!(
            build_subfamily_weighted_cluster_epistasis_table(
                &reader,
                &query_res,
                cid,
                &PooledEpistasisParams {
                    filtered_seqs: Some(&empty_bm),
                    ..PooledEpistasisParams::default()
                },
            )?
            .is_none()
        );
        Ok(())
    }

    fn write_test_sto_vault(
        dir: &std::path::Path,
        name: &str,
        sto: &str,
        kind: VaultEntityKind,
    ) -> anyhow::Result<VaultReader<LocalMmapStorage>> {
        let mut w = VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(kind);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        let p = dir.join(name);
        w.finish(&p)?;
        VaultReader::open(LocalMmapStorage::open(&p)?)
    }

    #[test]
    fn test_rm155_envdb_federation_isolation_empty_primary_and_dedup() -> anyhow::Result<()> {
        let base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let sto_primary =
            format!("# STOCKHOLM 1.0\n#=GF ID PrimaryOnly\n#=GF AC PF83001.1\nP00 {base}\n//\n");
        let mut sto_env = String::new();
        for (i, &alt) in b"VLIMFY".iter().enumerate() {
            let _ = writeln!(
                sto_env,
                "# STOCKHOLM 1.0\n#=GF ID EnvCluster{i}\n#=GF AC ENV00{i}.1"
            );
            let mut seq = base.as_bytes().to_vec();
            let slen = seq.len();
            for pos in (0..slen).step_by(5) {
                seq[(pos + i) % slen] = alt;
            }
            let _ = writeln!(sto_env, "E{i}_0 {}", std::str::from_utf8(&seq)?);
            seq[(i * 3 + 1) % slen] = b'G';
            let _ = writeln!(sto_env, "E{i}_1 {}", std::str::from_utf8(&seq)?);
            sto_env.push_str("//\n");
        }
        let sto_unrelated = "# STOCKHOLM 1.0\n#=GF ID Unrelated\n#=GF AC UNR001.1\n\
            U00 QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ\n//\n";

        let tmp = tempfile::tempdir()?;
        let r_primary = write_test_sto_vault(
            tmp.path(),
            "prim.pvault",
            &sto_primary,
            VaultEntityKind::FullLengthProtein,
        )?;
        let r_env = write_test_sto_vault(
            tmp.path(),
            "env.pvault",
            &sto_env,
            VaultEntityKind::DomainSlice,
        )?;
        let r_unrel = write_test_sto_vault(
            tmp.path(),
            "unrel.pvault",
            sto_unrelated,
            VaultEntityKind::FullLengthProtein,
        )?;

        let anchor = residues_from_str(base);
        let p_cid = r_primary.resolve_cluster(
            pvault_storage::reader::ClusterSelector::ByFamily("PF83001.1"),
        )?;
        let base_params = PooledEpistasisParams {
            primary_cluster_id: Some(p_cid),
            ..PooledEpistasisParams::default()
        };

        // 1. Shallow primary (Neff ~ 1 < 30) federates envdb (heterogeneous VaultEntityKind) & dedups ptrs.
        let res_no_env =
            build_pooled_epistasis_table_with_env_vaults(&r_primary, &[], &anchor, &base_params)?
                .expect("primary only");
        let res_fed = build_pooled_epistasis_table_with_env_vaults(
            &r_primary,
            &[&r_primary, &r_env, &r_env],
            &anchor,
            &base_params,
        )?
        .expect("federated result");
        assert!(res_fed.pooled_cluster_count > res_no_env.pooled_cluster_count);
        assert!(res_fed.clade_profile.neff > res_no_env.clade_profile.neff);

        // 2. Empty-primary (0 hits) + non-empty envdb succeeds cleanly without panicking.
        let res_rescue = build_pooled_epistasis_table_with_env_vaults(
            &r_unrel,
            &[&r_env],
            &anchor,
            &PooledEpistasisParams::default(),
        )?
        .expect("envdb rescue on empty primary");
        assert!(res_rescue.pooled_cluster_count >= 1 && res_rescue.clade_profile.neff > 1.0);

        // 3. Strict tenant isolation: active filtered_seqs MUST block envdb federation completely.
        let p_sid = r_primary.cluster_meta(p_cid).unwrap().first_seq_id;
        let mut bm = RoaringBitmap::new();
        bm.insert(p_sid);
        let res_tenant = build_pooled_epistasis_table_with_env_vaults(
            &r_primary,
            &[&r_env],
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(p_cid),
                filtered_seqs: Some(&bm),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("tenant isolated result");
        assert_eq!(res_tenant.pooled_cluster_count, 1);

        // 4. 0-hit envdb vault leaves primary bit-exact unchanged.
        let res_zero_env = build_pooled_epistasis_table_with_env_vaults(
            &r_primary,
            &[&r_unrel],
            &anchor,
            &base_params,
        )?
        .expect("zero-hit envdb result");
        assert_eq!(
            res_zero_env.pooled_cluster_count,
            res_no_env.pooled_cluster_count
        );
        assert_eq!(
            res_zero_env.clade_profile.neff.to_bits(),
            res_no_env.clade_profile.neff.to_bits()
        );
        Ok(())
    }

    #[test]
    fn test_rm155_extended_2048_stratification_csr_insertions_and_permutation_invariance() {
        // Synthesize 1,400 rows (> 1,024) where pairs of rows share IDENTICAL match-column bytes
        // but carry DISTINCT internal insertion events, then permute non-anchor rows and verify
        // bit-identical stratified bitmasks, col_ins_counts, and PVEP v5 round-trip!
        let l_cols = 12usize;
        let anchor = vec![Residue::A; l_cols];
        let anchor_bytes = pvault_core::simd::residue_slice_as_u8(&anchor);
        let total_rows = 1_400usize;

        let build_from_order =
            |order: &[usize]| -> (CladeConservationProfile, HoistedClusterEpistasisTable) {
                let mut builder = FlatMsaBuilder::new_extended(
                    l_cols,
                    ClusterQuotaPolicy::FixedPerCluster(2048),
                    VaultEntityKind::FullLengthProtein,
                );
                builder.push_anchor_row(&anchor);
                for &id in order {
                    let mut row = vec![Residue::A.as_u8(); l_cols];
                    // Identical match columns for pairs (id / 2), differing insertions on id % 2
                    let pair = id / 2;
                    row[pair % l_cols] = Residue::ALL[(pair % 19) + 1].as_u8();
                    row[(pair * 3) % l_cols] = Residue::ALL[((pair * 7) % 19) + 1].as_u8();
                    let ins: &[(u16, u32)] = if id % 2 == 0 {
                        &[(2, 3), (7, 1)]
                    } else {
                        &[(4, 2)]
                    };
                    builder.push_row_with_insertions(&row, ins);
                }
                let ekeberg =
                    compute_ekeberg_weights_and_neff(&builder.flat_msa, builder.n_rows, l_cols);
                finalize_pooled_profile_and_table(PooledFinalizeSpec {
                    cluster_id: ClusterId::new(9).unwrap(),
                    anchor_residues: &anchor,
                    builder: &builder,
                    ekeberg_weights: &ekeberg.weights,
                    ekeberg_neff: ekeberg.neff,
                    reported_effective_neff: ekeberg.neff,
                    col_weights: &ekeberg.weights,
                    stratify_ref: anchor_bytes,
                    has_pinned_row0: true,
                    total_cluster_seqs: u32::try_from(builder.n_rows).expect("rows fit u32"),
                    max_active_cols: 12,
                    top_k: 8,
                    apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
                    potts_column_scope:
                        pvault_core::epistasis::PottsColumnScope::FullOccupancyFiltered,
                    potts_policy: pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly,
                    gemme_policy: GemmeBuildPolicy::FromFlatMsaAlignedDomain,
                })
            };

        let fwd: Vec<usize> = (0..(total_rows - 1)).collect();
        let rev: Vec<usize> = (0..(total_rows - 1)).rev().collect();
        let (clade_fwd, tbl_fwd) = build_from_order(&fwd);
        let (clade_rev, tbl_rev) = build_from_order(&rev);

        assert_eq!(clade_fwd.matched_seq_count as usize, total_rows);
        assert!(
            (clade_fwd.neff - clade_rev.neff).abs() < 1e-5,
            "neff must be permutation-invariant: {} vs {}",
            clade_fwd.neff,
            clade_rev.neff
        );
        assert_eq!(
            usize::from(tbl_fwd.sampled_rows),
            MAX_EPISTASIS_SAMPLED_ROWS
        );
        // Exact un-clamped CSR col_ins_counts invariant (`ins_open_rows <= sampled_rows == 1024`).
        let ins_fwd = tbl_fwd.column_insertion_counts();
        let ins_rev = tbl_rev.column_insertion_counts();
        assert_eq!(ins_fwd, ins_rev);
        assert_eq!(
            tbl_fwd.column_indel_profiles(),
            tbl_rev.column_indel_profiles()
        );
        assert!(
            ins_fwd
                .iter()
                .all(|c| usize::from(c.ins_open_rows) <= MAX_EPISTASIS_SAMPLED_ROWS)
        );
        assert!(ins_fwd[2].ins_open_rows > 0 && ins_fwd[4].ins_open_rows > 0);
        // Valid PVEP v5 round-trip parity.
        let wire = tbl_fwd.encode_wire_bytes();
        let decoded =
            HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP v5");
        assert_eq!(decoded.sampled_rows, tbl_fwd.sampled_rows);
        assert_eq!(
            decoded.column_insertion_counts(),
            tbl_fwd.column_insertion_counts()
        );
    }

    #[test]
    fn test_epistasis_pool_pass2_policy_niche_lattice_and_fail_closed_nan() {
        assert_eq!(core::mem::size_of::<EpistasisPoolPass2Policy>(), 1);
        assert_eq!(core::mem::size_of::<Option<EpistasisPoolPass2Policy>>(), 1);
        assert_eq!(core::mem::size_of::<PoolEscalationState>(), 1);
        assert_eq!(core::mem::size_of::<Option<PoolEscalationState>>(), 1);
        assert_eq!(
            PooledEpistasisParams::default().pass2_policy,
            EpistasisPoolPass2Policy::FullAdaptive
        );
        let ordered = [
            EpistasisPoolPass2Policy::Pass1Only,
            EpistasisPoolPass2Policy::AdaptiveShallow15,
            EpistasisPoolPass2Policy::AdaptiveShallow20,
            EpistasisPoolPass2Policy::FullAdaptive,
        ];
        for (i, &a) in ordered.iter().enumerate() {
            for (j, &b) in ordered.iter().enumerate() {
                let sup = ordered[i.max(j)];
                assert_eq!(a.join(b), sup);
                assert_eq!(b.join(a), sup);
                assert_eq!(a.satisfies(b), i >= j);
            }
        }
        assert_eq!(EpistasisPoolPass2Policy::Pass1Only.pass2_neff_floor(), None);
        assert_eq!(
            EpistasisPoolPass2Policy::AdaptiveShallow15.pass2_neff_floor(),
            Some(15.0)
        );
        assert_eq!(
            EpistasisPoolPass2Policy::AdaptiveShallow20.pass2_neff_floor(),
            Some(20.0)
        );
        assert_eq!(
            EpistasisPoolPass2Policy::FullAdaptive.pass2_neff_floor(),
            Some(POOLED_EPISTASIS_PSSM_SECOND_PASS_NEFF_FLOOR)
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let anchor_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID P2_UNIT\n#=GF AC PF99881\nA1/1-92 {anchor_str}\n//\n"
        );
        let vault_path = dir.path().join("p2_unit.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse");
        writer.finish(&vault_path).expect("finish");
        let reader =
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader");
        let anchor = residues_from_str(anchor_str);
        let params = PooledEpistasisParams {
            pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
            ..PooledEpistasisParams::default()
        };
        let mut state = SequencePoolState {
            seen_cids: Vec::new(),
            plans: Vec::new(),
            pass1_hits: Vec::new(),
            builder: FlatMsaBuilder::new(
                anchor.len(),
                ClusterQuotaPolicy::from_params(params.max_seqs_per_cluster),
                reader.entity_kind(),
            ),
            pooled_cluster_count: 0,
            ekeberg: crate::reader::conservation::EkebergWeightingResult {
                weights: Vec::new(),
                neff: f32::NAN,
            },
        };
        let outcome = maybe_expand_with_pssm_pass2(&reader, &anchor, &params, None, &mut state);
        assert!(
            matches!(outcome, PoolingPassOutcome::SkippedByPolicy { pass1_neff } if pass1_neff.is_nan()),
            "Pass1Only must fail closed to SkippedByPolicy even when pass1_neff is NaN"
        );
    }

    #[test]
    fn test_epistasis_pool_pass1_only_skips_pass2_twilight_but_preserves_pass1_tenant_and_envdb()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH";
        let mut hop1_bytes = base.as_bytes().to_vec();
        // ~75% identical to base: directly recalled by Pass-1 syncmers.
        for i in (0..hop1_bytes.len()).step_by(4) {
            hop1_bytes[i] = if hop1_bytes[i] == b'V' { b'I' } else { b'V' };
        }
        let hop1 = std::str::from_utf8(&hop1_bytes)?.to_owned();
        // ~40% identical to base with all 15-mer syncmers disrupted (every 3rd residue mutated
        // conservatively), while sharing homologous profile columns with base + hop1.
        let mut twilight_bytes = base.as_bytes().to_vec();
        for (i, slot) in twilight_bytes.iter_mut().enumerate() {
            if i % 3 == 0 {
                *slot = match *slot {
                    b'A' => b'S',
                    b'I' | b'L' | b'V' => b'M',
                    b'K' | b'R' => b'Q',
                    b'D' | b'E' => b'N',
                    b'F' | b'Y' | b'W' => b'H',
                    _ => b'A',
                };
            }
        }
        let twilight = std::str::from_utf8(&twilight_bytes)?.to_owned();

        let sto_primary = format!(
            "# STOCKHOLM 1.0\n#=GF ID P_BASE\n#=GF AC PF99882\nBASE/1-92 {base}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID P_HOP1\n#=GF AC PF99883\nHOP1/1-92 {hop1}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID P_TWILIGHT\n#=GF AC PF99884\nTWIL/1-92 {twilight}\n//\n"
        );
        let sto_env =
            format!("# STOCKHOLM 1.0\n#=GF ID E_HOP1\n#=GF AC PF99885\nEHOP1/1-92 {hop1}\n//\n");
        let build_vault =
            |name: &str, sto: &str| -> anyhow::Result<VaultReader<LocalMmapStorage>> {
                let p = dir.path().join(name);
                let mut w = VaultWriter::new(TopologyMode::Monolithic);
                parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
                w.finish(&p)?;
                VaultReader::open(LocalMmapStorage::open(&p)?)
            };
        let r_primary = build_vault("p2_primary.pvault", &sto_primary)?;
        let r_env = build_vault("p2_env.pvault", &sto_env)?;
        let anchor = residues_from_str(base);
        let primary_cid = ClusterId::new(0).expect("cid 0");

        let run_pool = |envs: &[&VaultReader<LocalMmapStorage>],
                        filtered: Option<&RoaringBitmap>,
                        policy: EpistasisPoolPass2Policy| {
            build_pooled_epistasis_table_with_env_vaults(
                &r_primary,
                envs,
                &anchor,
                &PooledEpistasisParams {
                    primary_cluster_id: Some(primary_cid),
                    filtered_seqs: filtered,
                    pass2_policy: policy,
                    ..PooledEpistasisParams::default()
                },
            )
            .expect("pool build ok")
            .expect("pool result some")
        };

        let res_pass1 = run_pool(&[], None, EpistasisPoolPass2Policy::Pass1Only);
        let res_full = run_pool(&[], None, EpistasisPoolPass2Policy::FullAdaptive);

        // Pass1Only retains Pass-1 multi-cluster pooling (>= 2 clusters: base + hop1) and never
        // exceeds FullAdaptive cluster count (which can additionally pull twilight hits via Pass-2).
        assert!(res_pass1.pooled_cluster_count >= 2);
        assert!(res_full.pooled_cluster_count >= res_pass1.pooled_cluster_count);
        assert!(res_full.clade_profile.neff + 1e-5 >= res_pass1.clade_profile.neff);

        // INV-5: Pass1Only skips env_vaults federation (0 I/O beyond Pass-1) while escalated
        // AdaptiveShallow20 and FullAdaptive federate env_vaults when filtered_seqs is None.
        let res_pass1_env = run_pool(&[&r_env], None, EpistasisPoolPass2Policy::Pass1Only);
        assert_eq!(
            res_pass1_env.pooled_cluster_count, res_pass1.pooled_cluster_count,
            "Pass1Only must skip env_vaults federation (INV-5)"
        );
        let res_shallow_env =
            run_pool(&[&r_env], None, EpistasisPoolPass2Policy::AdaptiveShallow20);
        assert!(
            res_shallow_env.pooled_cluster_count > res_pass1.pooled_cluster_count,
            "Escalated AdaptiveShallow20 (pass1_neff < 20) must federate env_vaults"
        );

        // Tenant filtered_seqs isolation blocks env_vaults across Pass1Only and escalated tiers.
        let p_sid = r_primary.cluster_meta(primary_cid).unwrap().first_seq_id;
        let mut tenant_bm = RoaringBitmap::new();
        tenant_bm.insert(p_sid);
        for policy in [
            EpistasisPoolPass2Policy::Pass1Only,
            EpistasisPoolPass2Policy::AdaptiveShallow20,
            EpistasisPoolPass2Policy::FullAdaptive,
        ] {
            assert_eq!(
                run_pool(&[&r_env], Some(&tenant_bm), policy).pooled_cluster_count,
                1
            );
        }
        Ok(())
    }

    #[test]
    fn test_allows_downstream_escalation_lattice_monotonicity() {
        let policies = [
            EpistasisPoolPass2Policy::Pass1Only,
            EpistasisPoolPass2Policy::AdaptiveShallow15,
            EpistasisPoolPass2Policy::AdaptiveShallow20,
            EpistasisPoolPass2Policy::FullAdaptive,
        ];
        for neff in [
            0.0_f32,
            10.0,
            14.9,
            15.0,
            17.5,
            20.0,
            25.0,
            30.0,
            200.0,
            f32::NAN,
        ] {
            let mut prev = false;
            for policy in policies {
                let st = match policy.pass2_neff_floor() {
                    None => PoolEscalationState::SkippedByPolicy,
                    Some(floor) if neff.is_finite() && neff >= floor => {
                        PoolEscalationState::SatisfiedAtPass1
                    }
                    Some(_) => PoolEscalationState::Escalated,
                };
                let cur = allows_downstream_escalation(policy, st);
                assert!(
                    cur >= prev,
                    "Downstream escalation must be monotone at neff={neff}: policy={policy:?} cur={cur} prev={prev}"
                );
                prev = cur;
            }
        }
    }

    #[test]
    fn test_excised_domain_containment_admission_and_ortholog_tier() {
        let mk_hit =
            |cov_q: u8, cov_t: u8, pct_id: u8, aln_len: u16, bits_per_col: f32, ev: f64| {
                TransitiveClusterHit {
                    cluster_id: ClusterId::new(1).expect("cid"),
                    centroid_seq_id: SeqId::new(1).expect("sid"),
                    alignment_score: 100,
                    bit_score: bits_per_col * f32::from(aln_len),
                    e_value: ev,
                    pct_id_to_query: pct_id,
                    pct_id_aligned: pct_id,
                    core_pct_id: pct_id,
                    cov_query: cov_q,
                    cov_target: cov_t,
                    query_span: pvault_core::types::ConstructSpan1::from_raw_1based(
                        1,
                        aln_len.max(1),
                    )
                    .expect("qspan"),
                    centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(
                        100,
                        100 + aln_len.max(1),
                    )
                    .expect("cspan"),
                    centroid_len: 800,
                    member_count: 10,
                    aln_len: u32::from(aln_len),
                    matches_1d: aln_len / 2,
                    mismatches_1d: aln_len / 2,
                    gap_opens: 0,
                    cigar: String::new(),
                    query_to_centroid: SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                }
            };

        // 44-aa excised domain embedded inside an 800-aa host (cov_t = 5% < 15%, bits/col = 0.46 >= 0.45):
        // MUST be admitted as StandardZone ExcisedDomainContained while staying capped as AsymmetricDomainHit.
        let contained = mk_hit(95, 5, 35, 42, 0.46, 1e-6);
        assert!(hit_passes_pooling_coverage(
            &contained,
            VaultEntityKind::FullLengthProtein,
            44,
        ));
        assert_eq!(
            ClusterOrthologTier::from_hit(&contained, 44),
            ClusterOrthologTier::AsymmetricDomainHit
        );

        // Low-density 0.38 bits/col contained hit (< 0.45) is rejected to block zinc-finger/HTH paralog noise.
        let low_density_contained = mk_hit(95, 5, 35, 42, 0.38, 1e-6);
        assert!(!hit_passes_pooling_coverage(
            &low_density_contained,
            VaultEntityKind::FullLengthProtein,
            44,
        ));

        // Partial 55%-query fragment inside 800-aa host (cov_t = 5%, bits/col = 0.46): MUST be rejected.
        let partial_frag = mk_hit(55, 5, 35, 30, 0.46, 1e-6);
        assert!(!hit_passes_pooling_coverage(
            &partial_frag,
            VaultEntityKind::FullLengthProtein,
            60,
        ));

        // Twilight-zone (20% ID) low-target-coverage (5%) contained hit is rejected unless high-conf >= 0.50 bits/col.
        let tw_low_density = mk_hit(90, 5, 20, 40, 0.46, 1e-6);
        assert!(!hit_passes_pooling_coverage(
            &tw_low_density,
            VaultEntityKind::FullLengthProtein,
            44,
        ));
        let tw_high_conf = mk_hit(90, 5, 20, 40, 0.55, 1e-6);
        assert!(hit_passes_pooling_coverage(
            &tw_high_conf,
            VaultEntityKind::FullLengthProtein,
            44,
        ));
        assert_eq!(
            ClusterOrthologTier::from_hit(&tw_high_conf, 44),
            ClusterOrthologTier::AsymmetricDomainHit
        );
        let tw_bad_ev = mk_hit(90, 5, 20, 40, 0.55, 1e-4);
        assert!(!hit_passes_pooling_coverage(
            &tw_bad_ev,
            VaultEntityKind::FullLengthProtein,
            44,
        ));

        // NaN / zero aln_len fail closed.
        let nan_hit = mk_hit(95, 5, 35, 42, f32::NAN, 1e-6);
        assert!(!hit_passes_pooling_coverage(
            &nan_hit,
            VaultEntityKind::FullLengthProtein,
            44,
        ));
        let zero_aln = mk_hit(95, 5, 35, 0, 0.40, 1e-6);
        assert!(!hit_passes_pooling_coverage(
            &zero_aln,
            VaultEntityKind::FullLengthProtein,
            44,
        ));
    }

    #[test]
    fn test_waterfill_quotas_redistribute_to_orthologs_while_capping_asymmetric_paralogs() {
        // 1. Sparse-clade top-up: one deep close BidirectionalOrtholog cluster (500 members) + 10
        //    singletons: deep close ortholog absorbs surplus budget up to 512 instead of 32/48.
        let mut tiers = vec![ClusterOrthologTier::BidirectionalOrtholog];
        let mut close_flags = vec![true];
        let mut counts = vec![500usize];
        for _ in 0..10 {
            tiers.push(ClusterOrthologTier::BidirectionalOrtholog);
            close_flags.push(true);
            counts.push(1);
        }
        let topup_pol = ClusterQuotaPolicy::sparse_clade_topup_from_params(
            POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
        );
        let q = compute_waterfill_cluster_quotas(&tiers, &close_flags, &counts, 300, topup_pol);
        assert!(
            q[0] > POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING,
            "deep close ortholog must exceed 48-row ceiling under sparse-clade top-up (got {})",
            q[0]
        );
        assert!(q[1..].iter().all(|&x| x == 1));

        // 2. Shallow ortholog (20 members) + giant TwilightZone/AsymmetricDomainHit (10,000 members):
        //    asymmetric cluster MUST stay strictly capped at <= 32 (Pass-1) / <= 48 (Extended/TopUp).
        let tiers_paralog = [
            ClusterOrthologTier::BidirectionalOrtholog,
            ClusterOrthologTier::AsymmetricDomainHit,
        ];
        let close_paralog = [true, false];
        let counts_paralog = [20usize, 10_000usize];
        let pass1_pol = ClusterQuotaPolicy::from_params(POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER);
        let q_p1 = compute_waterfill_cluster_quotas(
            &tiers_paralog,
            &close_paralog,
            &counts_paralog,
            2_048,
            pass1_pol,
        );
        assert_eq!(q_p1[0], 20);
        assert_eq!(q_p1[1], POOLED_EPISTASIS_ADAPTIVE_CLUSTER_CEILING);

        let ext_pol =
            ClusterQuotaPolicy::extended_from_params(POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER);
        let q_ext = compute_waterfill_cluster_quotas(
            &tiers_paralog,
            &close_paralog,
            &counts_paralog,
            4_096,
            ext_pol,
        );
        assert_eq!(q_ext[0], 20);
        assert_eq!(q_ext[1], POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING);

        let q_top = compute_waterfill_cluster_quotas(
            &tiers_paralog,
            &close_paralog,
            &counts_paralog,
            4_096,
            topup_pol,
        );
        assert_eq!(q_top[0], 20);
        assert_eq!(q_top[1], POOLED_EPISTASIS_EXTENDED_CLUSTER_CEILING);

        // 3. FixedPerCluster preserves exact cap.
        let fixed_pol = ClusterQuotaPolicy::FixedPerCluster(5);
        let q_fixed =
            compute_waterfill_cluster_quotas(&tiers, &close_flags, &counts, 300, fixed_pol);
        assert_eq!(q_fixed[0], 5);
        assert!(q_fixed[1..].iter().all(|&x| x == 1));
    }

    #[test]
    fn test_excised_domain_pass1b_recovers_multidomain_hosts_beyond_2x_len() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let domain = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG"; // 50 aa
        let left_flank = "ACDEFGHIKLMNPQRSTVWY".repeat(12); // 240 aa
        let right_flank = "YWVTSRQPNMLKIHGFEDCA".repeat(12); // 240 aa

        // Build 6 multi-domain host clusters (~530 aa >> 2 * 50 = 100 aa) embedding diverged
        // homologs of `domain` at residues 240..290, plus 600 unrelated 20-aa decoy clusters so
        // `total_clusters (606) > shortlist_cap (512)` exercises the production SyncmerIndex +
        // centroid-length-bounds prefilter path rather than the small-vault full scan.
        let mut sto = String::new();
        for d in 0..600usize {
            let aa = b"WWWWWWWWWWWWWWWWWWWW";
            let decoy = std::str::from_utf8(aa)?;
            writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID DEC_{d}\n#=GF AC PF77{d:04}\nD{d}_1/1-20 {decoy}\n//"
            )?;
        }
        for c in 0..6usize {
            let mut dom_bytes = domain.as_bytes().to_vec();
            // Introduce distinct ~22% divergence per cluster (<80% Ekeberg identity threshold) so
            // each multi-domain host cluster contributes an independent Ekeberg effective sequence.
            for k in 0..11usize {
                let pos = (c * 7 + k * 4) % dom_bytes.len();
                dom_bytes[pos] = match dom_bytes[pos] {
                    b'A' => b'S',
                    b'I' => b'L',
                    b'K' => b'R',
                    b'E' => b'D',
                    _ => b'V',
                };
            }
            let dom_str = std::str::from_utf8(&dom_bytes)?;
            let host = format!("{left_flank}{dom_str}{right_flank}");
            writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID HOST_{c}\n#=GF AC PF8800{c}\nH{c}_1/1-{} {host}\n//",
                host.len()
            )?;
        }

        let vault_path = dir.path().join("multidomain_hosts.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::FullLengthProtein);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(domain);

        // Standard default search (2 * 50 = 100 aa ceiling) sees 0 hits.
        assert!(
            reader
                .search_homologous_clusters(&anchor, 20, None)
                .is_empty(),
            "Standard 2*L bounds must remain unchanged and skip 530-aa hosts"
        );

        // Excised-domain pooling MUST recover the multi-domain host clusters via Pass-1b!
        let res =
            build_pooled_epistasis_table(&reader, &anchor, &PooledEpistasisParams::default())?
                .expect("excised-domain Pass-1b must recover multi-domain hosts");
        assert!(
            res.pooled_cluster_count >= 4,
            "expected >= 4 recovered multi-domain host clusters, got {}",
            res.pooled_cluster_count
        );
        assert!(
            res.clade_profile.neff >= 3.0,
            "expected recovered Neff >= 3.0, got {}",
            res.clade_profile.neff
        );
        Ok(())
    }

    fn build_rm161_test_p3d_with_two_remote_homologs(
        anchor: &[Residue],
        remote1: &[Residue],
        remote2: &[Residue],
    ) -> anyhow::Result<(
        tempfile::TempDir,
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    )> {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence_with_gaps;
        use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
        use pvault_storage::p3d::{
            LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
        };
        use std::f32::consts::PI;

        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); anchor.len()];
        let atoms = synthesize_ideal_backbone(anchor, &angles);
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);

        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("rm161_pool.p3d");
        let mut writer = StructureVaultWriter::new();
        for (acc, seq) in [("ANCHOR", anchor), ("REM1", remote1), ("REM2", remote2)] {
            let frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None)?;
            writer.add_chain(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: format!("rm161 {acc}"),
                tax_id: TaxId::new(9606),
                residues: seq.to_vec(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len())?)
                    .ok_or_else(|| anyhow::anyhow!("invalid span"))?,
                resolution: None,
                source: StructureSource::WwPdb,
                col0_quality_q: 95,
                col1_worst_quality_q: 95,
                states_3di: states_3di.clone(),
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        writer.finish(&p3d_path)?;
        let reader = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        Ok((dir, reader, atoms))
    }

    #[test]
    fn test_rm161_saturated_headroom_zero_ulp_invariance_and_homogeneous_occupancy()
    -> anyhow::Result<()> {
        use crate::reader::structural_msa_aug::{
            Query3dEvidenceSource, Query3dStructureEvidence, StructuralMsaAugConfig,
            StructuralMsaAugInput,
        };
        use std::borrow::Cow;

        let anchor = residues_from_str("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG");
        let remote1 = residues_from_str("LRSVYVTNKKDITFLKTHYTRKMDDRIGMIDIQTPVLTRIGNGTRENMTQ");
        let remote2 = residues_from_str("IRTLWLAQRRDVTYVRANWSKPLEEKVGVVDLQSPLMTRVSEGSQEQLTA");
        let l_cols = anchor.len();
        let (_dir, p3d, atoms) =
            build_rm161_test_p3d_with_two_remote_homologs(&anchor, &remote1, &remote2)?;

        // Saturated 4,096-row viral-like MSA (`>= 96%` identical -> `Neff == 1.0 < 30.0`).
        let n_seq = extended_pool_max_rows(l_cols);
        let anchor_bytes = pvault_core::simd::residue_slice_as_u8(&anchor);
        let mut flat_msa = Vec::with_capacity(n_seq * l_cols);
        flat_msa.extend_from_slice(anchor_bytes);
        for r in 1..n_seq {
            let mut row = anchor_bytes.to_vec();
            row[r % l_cols] = (row[r % l_cols] + 1) % 20;
            flat_msa.extend_from_slice(&row);
        }
        let pre_ek = compute_ekeberg_weights_and_neff(&flat_msa, n_seq, l_cols);
        assert!((pre_ek.neff - 1.0).abs() < 1e-4);

        let msa = ExternalFlatMsaMatrix {
            anchor_residues: anchor.clone(),
            flat_msa,
            n_rows: n_seq,
            row_ins_offsets: vec![0u32; n_seq + 1],
            row_ins_events: Vec::new(),
        };
        let aug_input = StructuralMsaAugInput {
            p3d: &p3d,
            query_3d: Query3dEvidenceSource::Precomputed(Query3dStructureEvidence {
                residues: Cow::Borrowed(&anchor),
                atoms0: Cow::Borrowed(&atoms),
                gap_runs: Cow::Borrowed(&[]),
                quality_q: Cow::Borrowed(&[]),
                is_experimental: true,
                precomputed_3di: None,
            }),
            config: StructuralMsaAugConfig::default(),
        };
        let params = PooledEpistasisParams {
            potts_policy: pvault_core::epistasis::PottsSolvePolicy::Skip,
            ..PooledEpistasisParams::default()
        };
        let res = build_epistasis_table_from_external_flat_msa_with_3di(
            msa,
            &params,
            pvault_core::epistasis::GemmeDistanceScope::FullQuery,
            Some(&aug_input),
        )
        .expect("RM-161 saturated headroom build must succeed");

        assert_eq!(
            res.pooled_raw_seqs,
            n_seq + 2,
            "Headroom cap must append both structural rows without evicting any sequence rows"
        );
        assert!(matches!(
            res.structural_aug,
            StructuralAugmentationOutcome::Augmented { added_rows: 2, .. }
        ));
        assert!(
            (res.hoisted.effective_neff - res.clade_profile.neff).abs() < 1e-6,
            "clade_profile.neff and hoisted.effective_neff must match downweighted Neff"
        );
        // 1.0 sequence Neff + 2 downweighted structural rows (each in [0.20, 0.50]).
        assert!(
            res.clade_profile.neff > 1.35 && res.clade_profile.neff <= 2.05,
            "Unexpected downweighted reported_effective_neff: {}",
            res.clade_profile.neff
        );
        for col in &res.clade_profile.columns {
            assert!(
                (0.0..=1.0).contains(&col.occupancy),
                "Occupancy must be dimensionally homogeneous in [0, 1], got {}",
                col.occupancy
            );
        }
        Ok(())
    }

    #[test]
    fn test_rm161_zero_sequence_orphan_rescue_and_mode_a_streaming_gemme_parity()
    -> anyhow::Result<()> {
        use crate::reader::structural_msa_aug::{
            Query3dEvidenceSource, Query3dStructureEvidence, StructuralMsaAugConfig,
            StructuralMsaAugInput,
        };
        use std::borrow::Cow;
        use std::io::Cursor;

        let anchor = residues_from_str("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG");
        let remote1 = residues_from_str("LRSVYVTNKKDITFLKTHYTRKMDDRIGMIDIQTPVLTRIGNGTRENMTQ");
        let remote2 = residues_from_str("IRTLWLAQRRDVTYVRANWSKPLEEKVGVVDLQSPLMTRVSEGSQEQLTA");
        let (_dir, p3d, atoms) =
            build_rm161_test_p3d_with_two_remote_homologs(&anchor, &remote1, &remote2)?;

        // 1. Zero-sequence orphan rescue via `.pvault` with only an unrelated decoy cluster.
        let vdir = tempfile::tempdir()?;
        let vpath = vdir.path().join("decoy.pvault");
        let sto =
            "# STOCKHOLM 1.0\n#=GF ID DEC\n#=GF AC PF99999\nD1/1-20 WWWWWWWWWWWWWWWWWWWW\n//\n";
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vpath)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vpath)?)?;

        let aug_input = StructuralMsaAugInput {
            p3d: &p3d,
            query_3d: Query3dEvidenceSource::Precomputed(Query3dStructureEvidence {
                residues: Cow::Borrowed(&anchor),
                atoms0: Cow::Borrowed(&atoms),
                gap_runs: Cow::Borrowed(&[]),
                quality_q: Cow::Borrowed(&[]),
                is_experimental: true,
                precomputed_3di: None,
            }),
            config: StructuralMsaAugConfig::default(),
        };
        let params = PooledEpistasisParams {
            potts_policy: pvault_core::epistasis::PottsSolvePolicy::Skip,
            ..PooledEpistasisParams::default()
        };
        let orphan = build_pooled_epistasis_table_with_env_and_3di(
            &reader,
            &[],
            &anchor,
            &params,
            Some(&aug_input),
        )?
        .expect("Zero-sequence orphan with >= 2 fold-pure 3Di homologs must be rescued");
        assert_eq!(orphan.pooled_cluster_count, 0);
        assert_eq!(orphan.pooled_raw_seqs, 3);
        assert_eq!(orphan.structural_aug.added_rows(), 2);

        // 2. Mode A in-memory vs streaming GEMME exact parity under RM-161 augmentation.
        let l_cols = anchor.len();
        let anchor_bytes = pvault_core::simd::residue_slice_as_u8(&anchor);
        let mut seq2 = anchor_bytes.to_vec();
        seq2[5] = (seq2[5] + 3) % 20;
        let mut flat = Vec::with_capacity(2 * l_cols);
        flat.extend_from_slice(anchor_bytes);
        flat.extend_from_slice(&seq2);
        let msa_direct = ExternalFlatMsaMatrix {
            anchor_residues: anchor.clone(),
            flat_msa: flat.clone(),
            n_rows: 2,
            row_ins_offsets: vec![0, 0, 0],
            row_ins_events: Vec::new(),
        };
        let msa_stream = msa_direct.clone();
        let direct = build_epistasis_table_from_external_flat_msa_with_3di(
            msa_direct,
            &params,
            pvault_core::epistasis::GemmeDistanceScope::FullQuery,
            Some(&aug_input),
        )
        .expect("direct Mode A + RM-161");
        let streamed = build_epistasis_table_from_external_flat_msa_with_gemme_stream_and_3di(
            msa_stream,
            &params,
            pvault_core::epistasis::GemmeDistanceScope::FullQuery,
            |stats| {
                stats.push_row(&seq2);
            },
            Some(&aug_input),
        )
        .expect("streamed Mode A + RM-161");

        assert_eq!(direct.structural_aug.added_rows(), 2);
        assert_eq!(streamed.structural_aug.added_rows(), 2);
        assert_eq!(direct.hoisted.dms_delta_e, streamed.hoisted.dms_delta_e);
        assert_eq!(
            direct.hoisted.dms_delta_e_epistatic(),
            streamed.hoisted.dms_delta_e_epistatic()
        );
        Ok(())
    }

    #[test]
    fn flat_msa_builder_compaction_and_stratification_preserve_pinned_parent_row() {
        let l_cols = 20usize;
        let mut builder = FlatMsaBuilder::new_with_row_cap(
            l_cols,
            2_048,
            ClusterQuotaPolicy::FixedPerCluster(2_048),
            VaultEntityKind::FullLengthProtein,
        );
        let anchor = vec![0u8; l_cols];
        builder.push_row_with_insertions(&anchor, &[]);
        // Push 2,047 diverse rows; pin row 1,200 with a distinctive residue signature.
        let pinned_sig: Vec<u8> = (0..l_cols)
            .map(|c| u8::try_from((c + 11) % 20).expect("mod 20"))
            .collect();
        for r in 1..2_048usize {
            let row: Vec<u8> = if r == 1_200 {
                pinned_sig.clone()
            } else {
                (0..l_cols)
                    .map(|c| u8::try_from((r + c * 3) % 20).expect("mod 20"))
                    .collect()
            };
            builder.push_row_with_insertions(&row, &[]);
        }
        builder.pinned_parent_row = Some(1_200);
        builder.compact_to_target_rows(&anchor, true, 1_536);
        assert_eq!(builder.n_rows, 1_536);
        let compacted_pin = builder
            .pinned_parent_row
            .expect("pinned parent row must survive compaction");
        assert_eq!(
            &builder.flat_msa[compacted_pin * l_cols..(compacted_pin + 1) * l_cols],
            pinned_sig.as_slice()
        );
        assert_eq!(&builder.flat_msa[..l_cols], anchor.as_slice());

        // Final 1,024-row stratification must preserve BOTH row 0 and compacted_pin.
        let selected = select_stratified_row_indices(&StratifyRowsInput {
            flat_msa: &builder.flat_msa,
            l_cols,
            n_rows: builder.n_rows,
            row_ins_offsets: &builder.row_ins_offsets,
            row_ins_events: &builder.row_ins_events,
            reference_row: &anchor,
            has_pinned_row0: true,
            pinned_extra_row: builder.pinned_parent_row,
            target_rows: MAX_EPISTASIS_SAMPLED_ROWS,
        });
        assert_eq!(selected.len(), MAX_EPISTASIS_SAMPLED_ROWS);
        assert_eq!(selected[0], 0);
        assert!(selected.contains(&compacted_pin));
        let unique: std::collections::HashSet<usize> = selected.iter().copied().collect();
        assert_eq!(unique.len(), MAX_EPISTASIS_SAMPLED_ROWS);
    }

    #[test]
    fn env_vault_federation_preserves_primary_pinned_parent_row_on_numeric_id_collision()
    -> Result<(), Box<dyn std::error::Error>> {
        let base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let primary_pin = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWW";
        let env_collider = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVYY";

        let primary_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID PrimaryShallow\n#=GF AC PF94101.1\n\
             P00 {base}\n\
             P01 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWA\n\
             P02 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWC\n\
             P_PIN {primary_pin}\n\
             P04 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWD\n//\n"
        );
        let env_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID EnvCollide\n#=GF AC PF94201.1\n\
             E00 {base}\n\
             E01 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWE\n\
             E02 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWF\n\
             E_COL {env_collider}\n\
             E04 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWG\n\
             E05 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWH\n//\n"
        );

        let tmp = tempfile::tempdir()?;
        let p_path = tmp.path().join("primary_pin.pvault");
        let e_path = tmp.path().join("env_collide.pvault");
        let mut pw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(primary_sto.as_bytes()), |c| pw.add_cluster(c))?;
        pw.finish(&p_path)?;
        let mut ew = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(env_sto.as_bytes()), |c| ew.add_cluster(c))?;
        ew.finish(&e_path)?;

        let primary_reader = VaultReader::open(LocalMmapStorage::open(&p_path)?)?;
        let env_reader = VaultReader::open(LocalMmapStorage::open(&e_path)?)?;
        let primary_cid = ClusterId::ZERO;
        let pin_sid = (0..u32::try_from(primary_reader.index_view().header().num_seqs)?)
            .find_map(|raw| {
                let sid = SeqId::new(raw)?;
                (primary_reader.metadata().get_accession(sid).ok().as_deref() == Some("P_PIN"))
                    .then_some(sid)
            })
            .expect("P_PIN seq_id");
        assert!(
            env_reader
                .index_view()
                .cluster_meta(primary_cid)
                .expect("env cluster 0")
                .seq_id_range()
                .contains(&pin_sid.get()),
            "env vault must overlap primary numeric (ClusterId(0), pin_sid)"
        );

        let anchor = residues_from_str(base);
        let expected_pin_row: Vec<u8> = residues_from_str(primary_pin)
            .iter()
            .map(|r| r.as_u8())
            .collect();
        let params = PooledEpistasisParams {
            primary_cluster_id: Some(primary_cid),
            pinned_seq_id: Some(pin_sid),
            ..PooledEpistasisParams::default()
        };
        let staged = stage_pooled_sequence_msa_with_env_vaults(
            &primary_reader,
            &[&env_reader],
            &anchor,
            &params,
        )
        .expect("staged pooled MSA");

        assert!(
            staged.pooled_cluster_count >= 2 && staged.builder.n_rows > 5,
            "auxiliary env vault must actually federate rows into the shallow primary builder (clusters={}, rows={})",
            staged.pooled_cluster_count,
            staged.builder.n_rows
        );
        let pinned_row = staged
            .builder
            .pinned_parent_row
            .expect("primary pinned_parent_row must remain set after env federation");
        let l_cols = anchor.len();
        assert_eq!(
            &staged.builder.flat_msa[pinned_row * l_cols..(pinned_row + 1) * l_cols],
            expected_pin_row.as_slice(),
            "env vault with colliding (ClusterId, SeqId) must never overwrite primary pinned_parent_row"
        );
        Ok(())
    }

    fn assert_pooled_results_bit_identical(
        actual: &PooledEpistasisResult,
        expected: &PooledEpistasisResult,
        ctx: &str,
    ) {
        assert_eq!(
            actual.pooled_cluster_count, expected.pooled_cluster_count,
            "{ctx}: pooled_cluster_count mismatch"
        );
        assert_eq!(
            actual.pooled_raw_seqs, expected.pooled_raw_seqs,
            "{ctx}: pooled_raw_seqs mismatch"
        );
        assert_eq!(
            actual.clade_profile.neff.to_bits(),
            expected.clade_profile.neff.to_bits(),
            "{ctx}: neff bit mismatch ({} vs {})",
            actual.clade_profile.neff,
            expected.clade_profile.neff
        );
        assert_eq!(
            actual.hoisted.sampled_rows, expected.hoisted.sampled_rows,
            "{ctx}: sampled_rows mismatch"
        );
        assert_eq!(
            actual.clade_profile.columns.len(),
            expected.clade_profile.columns.len(),
            "{ctx}: column count mismatch"
        );
        for (idx, (a, b)) in actual
            .clade_profile
            .columns
            .iter()
            .zip(expected.clade_profile.columns.iter())
            .enumerate()
        {
            assert_eq!(
                a.shannon_entropy_bits.to_bits(),
                b.shannon_entropy_bits.to_bits(),
                "{ctx}: col {idx} entropy mismatch"
            );
            assert_eq!(
                a.occupancy.to_bits(),
                b.occupancy.to_bits(),
                "{ctx}: col {idx} occupancy mismatch"
            );
        }
        assert_eq!(
            actual.hoisted.epistasis_report.top_couplings.len(),
            expected.hoisted.epistasis_report.top_couplings.len(),
            "{ctx}: top_couplings len mismatch"
        );
        for (idx, (a, b)) in actual
            .hoisted
            .epistasis_report
            .top_couplings
            .iter()
            .zip(expected.hoisted.epistasis_report.top_couplings.iter())
            .enumerate()
        {
            assert_eq!(
                (a.col_i, a.col_j, a.mi_apc_bits.to_bits()),
                (b.col_i, b.col_j, b.mi_apc_bits.to_bits()),
                "{ctx}: coupling {idx} mismatch"
            );
        }
    }

    fn mutate_pattern(base: &str, step: usize, offset: usize) -> String {
        let aa = b"ACDEFGHIKLMNPQRSTVWY";
        let mut bytes = base.as_bytes().to_vec();
        for (i, b) in bytes.iter_mut().enumerate() {
            if step > 0 && (i + offset).is_multiple_of(step) {
                *b = aa[(i.wrapping_mul(7) + offset.wrapping_mul(13)) % aa.len()];
            }
        }
        String::from_utf8(bytes).expect("ascii")
    }

    fn open_temp_sto_vault(
        dir: &std::path::Path,
        name: &str,
        sto: &str,
    ) -> Result<VaultReader<LocalMmapStorage>, Box<dyn std::error::Error>> {
        let path = dir.join(name);
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        w.finish(&path)?;
        Ok(VaultReader::open(LocalMmapStorage::open(&path)?)?)
    }

    struct Lane7ReuseFixture {
        _tmp: tempfile::TempDir,
        reader: VaultReader<LocalMmapStorage>,
        alt_reader: VaultReader<LocalMmapStorage>,
        anchor: Vec<Residue>,
        other_query: Vec<Residue>,
        stage1_hits: Vec<TransitiveClusterHit>,
    }

    fn build_lane7_reuse_fixture() -> Result<Lane7ReuseFixture, Box<dyn std::error::Error>> {
        let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEH";
        let hom1 = mutate_pattern(base, 5, 1);
        let hom2 = mutate_pattern(base, 4, 2);
        let sto_primary = format!(
            "# STOCKHOLM 1.0\n#=GF ID PrimA\nP0_0 {base}\nP0_1 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID HomB\nH1_0 {hom1}\nH1_1 {}\nH1_2 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID HomC\nH2_0 {hom2}\nH2_1 {}\nH2_2 {}\n//\n",
            mutate_pattern(base, 17, 3),
            mutate_pattern(&hom1, 13, 4),
            mutate_pattern(&hom1, 11, 5),
            mutate_pattern(&hom2, 13, 6),
            mutate_pattern(&hom2, 11, 7),
        );
        let alt_base = mutate_pattern(base, 2, 9);
        let sto_equal_shape = format!(
            "# STOCKHOLM 1.0\n#=GF ID AltA\nA0_0 {alt_base}\nA0_1 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID AltB\nA1_0 {}\nA1_1 {}\nA1_2 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID AltC\nA2_0 {}\nA2_1 {}\nA2_2 {}\n//\n",
            mutate_pattern(&alt_base, 17, 3),
            mutate_pattern(&alt_base, 5, 1),
            mutate_pattern(&alt_base, 13, 4),
            mutate_pattern(&alt_base, 11, 5),
            mutate_pattern(&alt_base, 4, 2),
            mutate_pattern(&alt_base, 13, 6),
            mutate_pattern(&alt_base, 11, 7),
        );
        let tmp = tempfile::tempdir()?;
        let reader = open_temp_sto_vault(tmp.path(), "primary.pvault", &sto_primary)?;
        let alt_reader = open_temp_sto_vault(tmp.path(), "alt_shape.pvault", &sto_equal_shape)?;
        let anchor = residues_from_str(base);
        let other_query = residues_from_str(&hom1);
        let (stage1_hits, is_pure_pass1) = reader.search_audit_homologous_clusters_with_provenance(
            &anchor,
            None,
            HomologSearchPassMode::SinglePassFast,
            None,
        );
        assert!(is_pure_pass1 && stage1_hits.len() >= 2);
        Ok(Lane7ReuseFixture {
            _tmp: tmp,
            reader,
            alt_reader,
            anchor,
            other_query,
            stage1_hits,
        })
    }

    #[test]
    fn lane7_stage1_hit_reuse_matches_fresh_search_0_ulp_and_env_isolation()
    -> Result<(), Box<dyn std::error::Error>> {
        let fx = build_lane7_reuse_fixture()?;
        let fp_primary = VaultIdentityFingerprint::from_reader(&fx.reader);
        for policy in [
            EpistasisPoolPass2Policy::Pass1Only,
            EpistasisPoolPass2Policy::FullAdaptive,
        ] {
            let ref_params = PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                pass2_policy: policy,
                ..PooledEpistasisParams::default()
            };
            let expected = build_pooled_epistasis_table(&fx.reader, &fx.anchor, &ref_params)?
                .expect("ref pooled");
            let reused = build_pooled_epistasis_table(
                &fx.reader,
                &fx.anchor,
                &PooledEpistasisParams {
                    precomputed_primary_hits: Some(PrecomputedPrimarySearchHits {
                        vault_fingerprint: fp_primary,
                        query_residues: &fx.anchor,
                        hits: &fx.stage1_hits,
                        filtered_seqs: None,
                    }),
                    ..ref_params
                },
            )?
            .expect("reused pooled");
            assert_pooled_results_bit_identical(
                &reused,
                &expected,
                &format!("exact reuse {policy:?}"),
            );

            let mut dup_fwd = fx.stage1_hits.clone();
            dup_fwd.extend(fx.stage1_hits.iter().cloned());
            let mut dup_rev = dup_fwd.clone();
            dup_rev.reverse();
            for (tag, slice) in [("dup fwd", &dup_fwd), ("dup rev", &dup_rev)] {
                let res = build_pooled_epistasis_table(
                    &fx.reader,
                    &fx.anchor,
                    &PooledEpistasisParams {
                        precomputed_primary_hits: Some(PrecomputedPrimarySearchHits {
                            vault_fingerprint: fp_primary,
                            query_residues: &fx.anchor,
                            hits: slice,
                            filtered_seqs: None,
                        }),
                        ..ref_params
                    },
                )?
                .expect(tag);
                assert_pooled_results_bit_identical(&res, &expected, tag);
            }
        }

        // env_vaults isolation: primary precomputed hits must never alias auxiliary env vault.
        let env_ref = build_pooled_epistasis_table_with_env_vaults(
            &fx.reader,
            &[&fx.alt_reader],
            &fx.anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("env ref");
        let env_reused = build_pooled_epistasis_table_with_env_vaults(
            &fx.reader,
            &[&fx.alt_reader],
            &fx.anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                precomputed_primary_hits: Some(PrecomputedPrimarySearchHits {
                    vault_fingerprint: fp_primary,
                    query_residues: &fx.anchor,
                    hits: &fx.stage1_hits,
                    filtered_seqs: None,
                }),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("env reused");
        assert_pooled_results_bit_identical(&env_reused, &env_ref, "env_vaults isolation");
        Ok(())
    }

    #[test]
    fn lane7_stage1_hit_reuse_fail_closes_on_vault_query_filter_and_tampered_hits()
    -> Result<(), Box<dyn std::error::Error>> {
        let fx = build_lane7_reuse_fixture()?;
        let fp_primary = VaultIdentityFingerprint::from_reader(&fx.reader);
        let fp_alt = VaultIdentityFingerprint::from_reader(&fx.alt_reader);
        assert_eq!(fp_primary.num_clusters, fp_alt.num_clusters);
        assert_eq!(fp_primary.num_seqs, fp_alt.num_seqs);
        assert_ne!(
            fp_primary.dataset_uuid, fp_alt.dataset_uuid,
            "equal-shape distinct vaults must carry distinct dataset_uuid"
        );

        let mut bm = RoaringBitmap::new();
        bm.insert(0);
        let mut tampered = fx.stage1_hits.clone();
        if let Some(h) = tampered.get_mut(0) {
            h.alignment_score = 0;
        }
        if let Some(h) = tampered.get_mut(1) {
            h.e_value = f64::NAN;
            h.aln_len = 0;
        }

        for policy in [
            EpistasisPoolPass2Policy::Pass1Only,
            EpistasisPoolPass2Policy::FullAdaptive,
        ] {
            let ref_params = PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                pass2_policy: policy,
                ..PooledEpistasisParams::default()
            };
            let expected = build_pooled_epistasis_table(&fx.reader, &fx.anchor, &ref_params)?
                .expect("ref pooled");
            let cases = [
                (
                    "cross-vault uuid",
                    PrecomputedPrimarySearchHits {
                        vault_fingerprint: fp_alt,
                        query_residues: &fx.anchor,
                        hits: &fx.stage1_hits,
                        filtered_seqs: None,
                    },
                ),
                (
                    "anchor != query",
                    PrecomputedPrimarySearchHits {
                        vault_fingerprint: fp_primary,
                        query_residues: &fx.other_query,
                        hits: &fx.stage1_hits,
                        filtered_seqs: None,
                    },
                ),
                (
                    "filtered_seqs mismatch",
                    PrecomputedPrimarySearchHits {
                        vault_fingerprint: fp_primary,
                        query_residues: &fx.anchor,
                        hits: &fx.stage1_hits,
                        filtered_seqs: Some(&bm),
                    },
                ),
                (
                    "tampered hits",
                    PrecomputedPrimarySearchHits {
                        vault_fingerprint: fp_primary,
                        query_residues: &fx.anchor,
                        hits: &tampered,
                        filtered_seqs: None,
                    },
                ),
            ];
            for (label, pre) in cases {
                let res = build_pooled_epistasis_table(
                    &fx.reader,
                    &fx.anchor,
                    &PooledEpistasisParams {
                        precomputed_primary_hits: Some(pre),
                        ..ref_params
                    },
                )?
                .expect(label);
                assert_pooled_results_bit_identical(&res, &expected, label);
            }
        }
        Ok(())
    }

    #[test]
    fn lane7_full_adaptive_0_ulp_parity_on_degenerate_anchors_and_tandem_repeats()
    -> Result<(), Box<dyn std::error::Error>> {
        let unit = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let tandem = format!("{unit}GGGGS{unit}");
        let hom_unit = mutate_pattern(unit, 6, 1);
        let x_anchor = format!("{}XXXXX{}", &unit[..25], &unit[30..]);
        let poly_a = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID TandemHost\nT0 {tandem}\nT1 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID SingleUnit\nU0 {hom_unit}\nU1 {}\nU2 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID XMasked\nX0 {x_anchor}\nX1 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID PolyA\nPA0 {poly_a}\nPA1 {poly_a}\n//\n",
            mutate_pattern(&tandem, 19, 2),
            mutate_pattern(&hom_unit, 15, 3),
            mutate_pattern(&hom_unit, 13, 4),
            mutate_pattern(&x_anchor, 17, 5),
        );
        let tmp = tempfile::tempdir()?;
        let reader = open_temp_sto_vault(tmp.path(), "degenerate.pvault", &sto)?;
        let fp = VaultIdentityFingerprint::from_reader(&reader);

        // 1. Tandem-repeat query with single-copy Stage-1 hit leaving flank repeat room:
        //    `has_unprobed_repeat_flank_room` forces fresh `push_pass1_candidate_hits` on FullAdaptive.
        let tandem_res = residues_from_str(&tandem);
        let single_unit_hits: Vec<TransitiveClusterHit> = reader
            .search_audit_homologous_clusters(
                &tandem_res,
                None,
                HomologSearchPassMode::SinglePassFast,
                None,
            )
            .into_iter()
            .fold(Vec::new(), |mut acc, h| {
                if !acc.iter().any(|x| x.cluster_id == h.cluster_id) {
                    acc.push(h);
                }
                acc
            });
        let base_tandem = build_pooled_epistasis_table(
            &reader,
            &tandem_res,
            &PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("tandem base");
        let reused_tandem = build_pooled_epistasis_table(
            &reader,
            &tandem_res,
            &PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
                precomputed_primary_hits: Some(PrecomputedPrimarySearchHits {
                    vault_fingerprint: fp,
                    query_residues: &tandem_res,
                    hits: &single_unit_hits,
                    filtered_seqs: None,
                }),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("tandem reused");
        assert_pooled_results_bit_identical(
            &reused_tandem,
            &base_tandem,
            "FullAdaptive tandem flank guard",
        );

        // 2. X-masked and homopolymer anchors exercise `certify_primary_self_skip` fallback cleanly.
        for (cid_raw, seq_str, label) in [
            (2u32, x_anchor.as_str(), "X-masked"),
            (3u32, poly_a, "PolyA"),
        ] {
            let cid = ClusterId::new(cid_raw).expect("cid");
            let anchor = residues_from_str(seq_str);
            let ref_res = build_pooled_epistasis_table(
                &reader,
                &anchor,
                &PooledEpistasisParams {
                    primary_cluster_id: Some(cid),
                    pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
                    ..PooledEpistasisParams::default()
                },
            )?;
            let with_pre = build_pooled_epistasis_table(
                &reader,
                &anchor,
                &PooledEpistasisParams {
                    primary_cluster_id: Some(cid),
                    pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
                    precomputed_primary_hits: Some(PrecomputedPrimarySearchHits {
                        vault_fingerprint: fp,
                        query_residues: &anchor,
                        hits: &[],
                        filtered_seqs: None,
                    }),
                    ..PooledEpistasisParams::default()
                },
            )?;
            assert_eq!(ref_res.is_some(), with_pre.is_some(), "{label}: presence");
            if let (Some(a), Some(b)) = (with_pre, ref_res) {
                assert_pooled_results_bit_identical(&a, &b, label);
            }
        }
        Ok(())
    }

    #[test]
    fn lane7_staged_pool_finalize_if_improves_over_gates_depth_and_non_finite_inputs()
    -> Result<(), Box<dyn std::error::Error>> {
        let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEH";
        let hom1 = mutate_pattern(base, 5, 1);
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Prim\nP0 {base}\nP1 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Hom\nH0 {hom1}\nH1 {}\nH2 {}\n//\n",
            mutate_pattern(base, 17, 2),
            mutate_pattern(&hom1, 13, 3),
            mutate_pattern(&hom1, 11, 4),
        );
        let tmp = tempfile::tempdir()?;
        let reader = open_temp_sto_vault(tmp.path(), "gate.pvault", &sto)?;
        let anchor = residues_from_str(base);
        let params = PooledEpistasisParams {
            primary_cluster_id: Some(ClusterId::ZERO),
            pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
            ..PooledEpistasisParams::default()
        };

        let ref_pool = stage_pooled_sequence_msa_with_env_vaults(&reader, &[], &anchor, &params)
            .expect("staged")
            .finalize_with_optional_3di::<LocalMmapStorage>(None)?
            .expect("finalized");
        assert!(ref_pool.pooled_cluster_count >= 2);
        let pooled_neff = ref_pool.clade_profile.neff;

        // Rejects equal, higher, and all non-finite baselines without finalizing.
        for bad_baseline in [
            pooled_neff,
            pooled_neff + 1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let staged = stage_pooled_sequence_msa_with_env_vaults(&reader, &[], &anchor, &params)
                .expect("staged");
            assert!(
                staged
                    .finalize_if_improves_over::<LocalMmapStorage>(bad_baseline, None)
                    .is_none(),
                "must reject baseline={bad_baseline}"
            );
        }

        // Accepts baseline = 0.0 (matching `.max(1.0)` floor) and baseline strictly below pooled_neff.
        for good_baseline in [0.0_f32, (pooled_neff - 0.25).max(0.0)] {
            let staged = stage_pooled_sequence_msa_with_env_vaults(&reader, &[], &anchor, &params)
                .expect("staged");
            let improved = staged
                .finalize_if_improves_over::<LocalMmapStorage>(good_baseline, None)
                .expect("must improve");
            assert_pooled_results_bit_identical(
                &improved,
                &ref_pool,
                &format!("finalize_if_improves_over({good_baseline})"),
            );
        }
        Ok(())
    }

    #[test]
    fn lane7_pass1only_mmseqs_pssm3mer_prefilter_recall_determinism_and_fallbacks()
    -> Result<(), Box<dyn std::error::Error>> {
        let base = concat!(
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEH",
            "GKVYFDLTTGDKVVLRRFLGDRHVVFGKVTKEGMDIVEAIEKYGSQSGKTSKKITIADCGQL"
        );
        let mut sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Prim0\nP0_0 {base}\nP0_1 {}\n//\n",
            mutate_pattern(base, 19, 1)
        );
        // 4 genuine homologous clusters at ~60–80% identity.
        for h in 0..4usize {
            let cent = mutate_pattern(base, 4 + h, h + 2);
            let m1 = mutate_pattern(&cent, 13, h + 10);
            let m2 = mutate_pattern(&cent, 11, h + 20);
            let _ = std::fmt::Write::write_fmt(
                &mut sto,
                format_args!(
                    "# STOCKHOLM 1.0\n#=GF ID Hom_{h}\nH{h}_0 {cent}\nH{h}_1 {m1}\nH{h}_2 {m2}\n//\n"
                ),
            );
        }
        // 300 unrelated deterministic decoy clusters so `num_clusters > SHORTLIST_CAP_SINGLE_PASS` (256).
        let aa = b"ACDEFGHIKLMNPQRSTVWY";
        for d in 0..300usize {
            let mut seq = Vec::with_capacity(base.len());
            let mut state = (d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
            for _ in 0..base.len() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                seq.push(aa[((state >> 33) as usize) % aa.len()]);
            }
            let s = String::from_utf8(seq).expect("ascii");
            let _ = std::fmt::Write::write_fmt(
                &mut sto,
                format_args!("# STOCKHOLM 1.0\n#=GF ID Decoy_{d}\nD{d}_0 {s}\n//\n"),
            );
        }

        let tmp = tempfile::tempdir()?;
        let reader = open_temp_sto_vault(tmp.path(), "large_prefilter.pvault", &sto)?;
        assert!(reader.index_view().num_clusters() > 256);

        let anchor = residues_from_str(base);
        let full_params = PooledEpistasisParams {
            primary_cluster_id: Some(ClusterId::ZERO),
            pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
            ..PooledEpistasisParams::default()
        };
        let p1_params = PooledEpistasisParams {
            primary_cluster_id: Some(ClusterId::ZERO),
            pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
            ..PooledEpistasisParams::default()
        };
        let expected_full =
            build_pooled_epistasis_table(&reader, &anchor, &full_params)?.expect("full");
        let p1_res = build_pooled_epistasis_table(&reader, &anchor, &p1_params)?.expect("p1");
        assert!(
            p1_res.pooled_cluster_count >= 5,
            "Pass1Only MMseqs2 3-mer prefilter must recall primary + all 4 homologs, got {}",
            p1_res.pooled_cluster_count
        );
        assert_eq!(
            p1_res.pooled_cluster_count, expected_full.pooled_cluster_count,
            "Pass1Only must recall the exact same homolog cluster count as FullAdaptive"
        );

        // 1-thread vs 4-thread determinism (`INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`).
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let res_1t = pool1
            .install(|| build_pooled_epistasis_table(&reader, &anchor, &p1_params))?
            .expect("1t");
        let res_4t = pool4
            .install(|| build_pooled_epistasis_table(&reader, &anchor, &p1_params))?
            .expect("4t");
        assert_pooled_results_bit_identical(&res_1t, &res_4t, "1-thread vs 4-thread determinism");

        // All-X anchor (`!has_postings()`) falls back cleanly without panicking.
        let all_x = vec![Residue::X; 60];
        let _ = build_pooled_epistasis_table(
            &reader,
            &all_x,
            &PooledEpistasisParams {
                pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
                ..PooledEpistasisParams::default()
            },
        )?;

        // `L > 512` anchor falls back unconditionally to exact `QueryKmerScorer`.
        let long_anchor = residues_from_str(&base.repeat(4));
        assert!(long_anchor.len() > 512);
        let long_p1 = build_pooled_epistasis_table(
            &reader,
            &long_anchor,
            &PooledEpistasisParams {
                pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
                ..PooledEpistasisParams::default()
            },
        )?;
        let long_full = build_pooled_epistasis_table(
            &reader,
            &long_anchor,
            &PooledEpistasisParams {
                pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
                ..PooledEpistasisParams::default()
            },
        )?;
        assert_eq!(long_p1.is_some(), long_full.is_some());
        Ok(())
    }

    #[test]
    fn pooled_gemme_policy_skip_preserves_clade_profile_epistasis_and_lattice_laws()
    -> Result<(), Box<dyn std::error::Error>> {
        // Lattice laws on GemmeBuildPolicy
        let all = [
            GemmeBuildPolicy::FromFlatMsaAlignedDomain,
            GemmeBuildPolicy::FromFlatMsaFullQuery,
            GemmeBuildPolicy::DeferredToCaller,
            GemmeBuildPolicy::Skip,
        ];
        for p in all {
            assert!(p.satisfies(GemmeBuildPolicy::Skip));
            assert!(p.satisfies(p));
            assert_eq!(GemmeBuildPolicy::Skip.join_audit_policy(p), p);
            assert_eq!(p.join_audit_policy(GemmeBuildPolicy::Skip), p);
            assert_eq!(p.join_audit_policy(p), p);
        }
        assert!(!GemmeBuildPolicy::Skip.satisfies(GemmeBuildPolicy::FromFlatMsaAlignedDomain));
        assert!(!GemmeBuildPolicy::Skip.computes_in_builder());
        assert!(GemmeBuildPolicy::FromFlatMsaAlignedDomain.computes_in_builder());
        assert!(GemmeBuildPolicy::FromFlatMsaFullQuery.computes_in_builder());

        let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PoolGemme0\n");
        let _ = writeln!(sto, "P0_0 {base}");
        for i in 1..24usize {
            let _ = writeln!(sto, "P0_{i} {}", mutate_pattern(base, 5 + (i % 7), i));
        }
        sto.push_str("//\n");
        for h in 0..3usize {
            let cent = mutate_pattern(base, 4 + h, h + 3);
            let _ = writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID PoolGemmeHom_{h}\nH{h}_0 {cent}"
            );
            for m in 1..12usize {
                let _ = writeln!(
                    sto,
                    "H{h}_{m} {}",
                    mutate_pattern(&cent, 6 + (m % 5), m + h * 7)
                );
            }
            sto.push_str("//\n");
        }
        let tmp = tempfile::tempdir()?;
        let reader = open_temp_sto_vault(tmp.path(), "pool_gemme_skip.pvault", &sto)?;
        let anchor = residues_from_str(base);

        let full = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                gemme_policy: GemmeBuildPolicy::FromFlatMsaAlignedDomain,
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("full pooled");
        let skipped = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(ClusterId::ZERO),
                gemme_policy: GemmeBuildPolicy::Skip,
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("skipped pooled");

        assert_eq!(
            full.hoisted.fitness_model(),
            pvault_core::epistasis::EpistaticFitnessModel::GemmeTraceAndMinDist
        );
        assert_eq!(
            skipped.hoisted.fitness_model(),
            pvault_core::epistasis::EpistaticFitnessModel::IndependentDirichlet
        );
        assert!(skipped.hoisted.dms_delta_e_epistatic().is_empty());
        assert_eq!(skipped.hoisted.column_t_jet(0), None);
        assert_eq!(
            skipped.clade_profile.neff.to_bits(),
            full.clade_profile.neff.to_bits()
        );
        assert_eq!(skipped.clade_profile.columns, full.clade_profile.columns);
        assert_eq!(skipped.hoisted.sampled_rows, full.hoisted.sampled_rows);
        assert_eq!(
            skipped.hoisted.column_residue_masks(),
            full.hoisted.column_residue_masks()
        );
        assert_eq!(
            skipped.hoisted.column_insertion_counts(),
            full.hoisted.column_insertion_counts()
        );
        assert_eq!(
            skipped.hoisted.epistasis_report,
            full.hoisted.epistasis_report
        );
        assert_eq!(skipped.hoisted.potts_regime(), full.hoisted.potts_regime());
        assert_eq!(
            skipped.hoisted.top_potts_direct_couplings(5, 16),
            full.hoisted.top_potts_direct_couplings(5, 16)
        );
        Ok(())
    }
}
