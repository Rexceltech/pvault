//! Audit Cluster Seeding, `ClusterPin` Provenance, Exact-Member Probing & Pass-2 Enrichment
//! (`pvault_audit::search_seed`).
//!
//! Extracted from `lib.rs` to isolate:
//! - [`ClusterPin`]: closed ADT separating user-explicit `--cluster-id`/`--family` pins from
//!   internal suite auto-seeding (DMS, batch, parent+DMS, WHERE single-cluster inference) so
//!   auto-seeding never blocks Phase C solved-PDB template reconciliation (`INV-SEAM-PIN-2`).
//! - Stage 1a (centroid exact), Stage 1b (compact-vault exact), Stage 1c (zero-byte `SeqHash64` +
//!   `.p3djoin` `chain_to_seq_id` bridge with mandatory byte-exact verification), and Stage 2
//!   (`take(64)`) exact-member probing guarded by the Fragment-Centroid Guard and total
//!   [`ExactAnchorClusterScope`] classification (`INV-SEAM-STAGE1C-BRIDGE-4`).
//! - Bounded Pass-2 uncovered-flank enrichment and shallow-cluster near-exact stabilization.

use crate::AuditSvc;
use crate::chain_eval;
use crate::chain_eval::frames::{PreparedChainState, normalize_sequence_for_batch_seeding};
use crate::dto::{
    ConstructAuditQuery, ConstructAuditReportDto, ResolvedParentChain, ResolvedParentSource,
};
use crate::fasta_input::finalize_empty_audit_report;
use crate::sibling_assembly::{SubunitEquivalencePartition, group_indices_by_exact_residues};
use crate::structural_model;
use crate::{MAX_AUDIT_RESIDUES, TolerantParsedChains};
use pvault_core::biophysics::MIN_MATURE_CORE_LEN;
use pvault_core::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use pvault_core::search::{
    HomologSearchPassMode, KarlinAltschulParams, compute_e_value_from_bit_score,
    compute_local_composition_bias,
};
use pvault_core::types::{
    ClusterId, ConstructSpan1, DeltaOp, ReferenceAccessionTier, Residue, SeqHash64, SeqId,
};
use pvault_query::colabfold::{ParsedFastaChain, lookup_header_accession_seq_id};
use pvault_query::reader::{CentroidProfile, TransitiveClusterHit, VaultLookupExt, VaultSearchExt};
use pvault_query::service::colabfold::ChainClusterHitCsr;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::CrossTableJoinKey;
use roaring::RoaringBitmap;

/// Closed provenance ADT distinguishing an unpinned audit, an internal suite auto-seed (DMS,
/// cold batch, parent+DMS, single-cluster `WHERE`, or MCP multi-vault suite routing), and an
/// explicit user `--cluster-id`/`--family` pin (`INV-SEAM-PIN-2`).
///
/// Only [`ClusterPin::UserExplicit`] suppresses Phase C `reconcile_solved_primary_template` and
/// marks `explicit_cluster_selector`; [`ClusterPin::AutoSeededForSuite`] locks cluster reuse
/// across suite evaluations without causing `COH-SOLVED-PDB-DRIFT-1`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClusterPin {
    #[default]
    None,
    AutoSeededForSuite(ClusterId),
    UserExplicit(ClusterId),
}

const _: () = assert!(core::mem::size_of::<ClusterPin>() == 8);
const _: () = assert!(core::mem::align_of::<ClusterPin>() == 4);
const _: () = assert!(core::mem::size_of::<Option<ClusterPin>>() == 8);

impl ClusterPin {
    /// Returns the pinned [`ClusterId`] for both [`Self::AutoSeededForSuite`] and
    /// [`Self::UserExplicit`], or `None` when unpinned.
    #[inline]
    #[must_use]
    pub const fn cluster_id(self) -> Option<ClusterId> {
        match self {
            Self::None => None,
            Self::AutoSeededForSuite(cid) | Self::UserExplicit(cid) => Some(cid),
        }
    }

    /// Returns `Some(cid)` strictly when this pin originated from an explicit user
    /// `--cluster-id`/`--family` selector.
    #[inline]
    #[must_use]
    pub const fn user_explicit_id(self) -> Option<ClusterId> {
        match self {
            Self::UserExplicit(cid) => Some(cid),
            Self::None | Self::AutoSeededForSuite(_) => None,
        }
    }

    /// Returns `true` when any cluster pin (`AutoSeededForSuite` or `UserExplicit`) is active.
    #[inline]
    #[must_use]
    pub const fn is_pinned(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` strictly when this pin originated from an explicit user `--cluster-id`/`--family`.
    #[inline]
    #[must_use]
    pub const fn is_user_explicit(self) -> bool {
        matches!(self, Self::UserExplicit(_))
    }

    /// Scopes a top-level construct pin to chain `idx` (monomer chain 0 only).
    #[inline]
    #[must_use]
    pub const fn for_chain(self, idx: usize, is_monomer: bool) -> Self {
        if idx == 0 && is_monomer {
            self
        } else {
            Self::None
        }
    }
}

/// Single-authority Stage-1 cluster resolution provenance (`INV-W6-ANCHOR-PREC-2`), consolidating
/// hard pins, suite auto-seeds, homologous explicit `parent` vault anchors, singleton `WHERE`
/// seeds, and homologous FASTA header anchors into one total precedence hierarchy:
/// `UserExplicitPin > SuiteAutoSeed > ExplicitParentMember > UniqueWhereSeed > HomologousHeaderSeed > Unanchored`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ClusterResolutionAnchor {
    UserExplicitPin(ClusterId),
    SuiteAutoSeed(ClusterId),
    ExplicitParentMember {
        cluster_id: ClusterId,
        seq_id: Option<SeqId>,
    },
    UniqueWhereSeed(ClusterId),
    HomologousHeaderSeed(ClusterId),
    #[default]
    Unanchored,
}

impl ClusterResolutionAnchor {
    /// Returns the soft-promotion [`SeqId`] when this anchor came from an exact-member parent lookup.
    #[inline]
    #[must_use]
    pub(crate) const fn promote_primary_seq_id(self) -> Option<SeqId> {
        match self {
            Self::ExplicitParentMember { seq_id, .. } => seq_id,
            Self::UserExplicitPin(_)
            | Self::SuiteAutoSeed(_)
            | Self::UniqueWhereSeed(_)
            | Self::HomologousHeaderSeed(_)
            | Self::Unanchored => None,
        }
    }

    /// Returns the hard search-forcing [`ClusterId`] (suppresses Pass-2 uncovered-flank search).
    #[inline]
    #[must_use]
    pub(crate) const fn search_forced_cid(self) -> Option<ClusterId> {
        match self {
            Self::UserExplicitPin(cid) | Self::SuiteAutoSeed(cid) => Some(cid),
            Self::ExplicitParentMember { .. }
            | Self::UniqueWhereSeed(_)
            | Self::HomologousHeaderSeed(_)
            | Self::Unanchored => None,
        }
    }

    /// Returns the soft-promoted primary [`ClusterId`] (keeps Pass-2 uncovered-flank search active).
    #[inline]
    #[must_use]
    pub(crate) const fn promote_primary_cid(self) -> Option<ClusterId> {
        match self {
            Self::ExplicitParentMember { cluster_id, .. } => Some(cluster_id),
            Self::UniqueWhereSeed(cid) | Self::HomologousHeaderSeed(cid) => Some(cid),
            Self::UserExplicitPin(_) | Self::SuiteAutoSeed(_) | Self::Unanchored => None,
        }
    }
}

/// Bundled N-terminal synthetic cassette / cloning-scar probing hints shared across an equivalence
/// class (`INV-SEAM-5`, `INV-W6-ANCHOR-PREC-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ExactProbeScarHints {
    pub(crate) n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar,
    pub(crate) n_term_cassette_stripped: bool,
}

#[inline]
const fn is_n_term_1aa_cloning_scar(r: Residue) -> bool {
    matches!(
        r,
        Residue::G | Residue::S | Residue::A | Residue::H | Residue::M
    )
}

#[inline]
const fn is_n_term_2aa_cloning_scar(a: Residue, b: Residue) -> bool {
    matches!(
        (a, b),
        (
            Residue::G,
            Residue::S | Residue::G | Residue::A | Residue::H
        ) | (Residue::S, Residue::G | Residue::H | Residue::S)
            | (Residue::H, Residue::M)
            | (Residue::A, Residue::S)
    )
}

#[inline]
const fn is_n_term_3aa_cloning_scar(a: Residue, b: Residue, c: Residue) -> bool {
    matches!(
        (a, b, c),
        (Residue::G, Residue::H, Residue::M) | (Residue::G, Residue::S, Residue::H | Residue::S)
    )
}

fn push_unique_exact_probe_with_ux(
    out: &mut Vec<(ExactMemberMatchFrame, Vec<Residue>)>,
    frame: ExactMemberMatchFrame,
    slice: &[Residue],
) {
    if !out.iter().any(|(_, existing)| existing.as_slice() == slice) {
        out.push((frame, slice.to_vec()));
    }
    if slice.contains(&Residue::U) {
        let ux: Vec<Residue> = slice
            .iter()
            .map(|&r| if r == Residue::U { Residue::X } else { r })
            .collect();
        if !out.iter().any(|(_, existing)| existing == &ux) {
            out.push((frame, ux));
        }
    }
}

fn push_n_term_cloning_scar_probes(
    out: &mut Vec<(ExactMemberMatchFrame, Vec<Residue>)>,
    slice: &[Residue],
) {
    if slice.len() < MIN_MATURE_CORE_LEN {
        return;
    }
    if slice.len() > MIN_MATURE_CORE_LEN && is_n_term_1aa_cloning_scar(slice[0]) {
        push_unique_exact_probe_with_ux(
            out,
            ExactMemberMatchFrame::NTermCassetteShifted,
            &slice[1..],
        );
    }
    if slice.len() >= MIN_MATURE_CORE_LEN + 2 && is_n_term_2aa_cloning_scar(slice[0], slice[1]) {
        push_unique_exact_probe_with_ux(
            out,
            ExactMemberMatchFrame::NTermCassetteShifted,
            &slice[2..],
        );
    }
    if slice.len() >= MIN_MATURE_CORE_LEN + 3
        && is_n_term_3aa_cloning_scar(slice[0], slice[1], slice[2])
    {
        push_unique_exact_probe_with_ux(
            out,
            ExactMemberMatchFrame::NTermCassetteShifted,
            &slice[3..],
        );
    }
    if slice[0] != Residue::M {
        let mut with_m = Vec::with_capacity(slice.len() + 1);
        with_m.push(Residue::M);
        with_m.extend_from_slice(slice);
        push_unique_exact_probe_with_ux(out, ExactMemberMatchFrame::NTermCassetteShifted, &with_m);
    }
    if slice.len() > MIN_MATURE_CORE_LEN
        && is_n_term_1aa_cloning_scar(slice[0])
        && slice[1] != Residue::M
    {
        let mut with_m = Vec::with_capacity(slice.len());
        with_m.push(Residue::M);
        with_m.extend_from_slice(&slice[1..]);
        push_unique_exact_probe_with_ux(out, ExactMemberMatchFrame::NTermCassetteShifted, &with_m);
    }
}

/// Verified mismatch metadata emitted when a user-explicit `--cluster-id`/`--family` pin
/// (`ClusterPin::UserExplicit`) fails the Karlin–Altschul homology admission gate against a
/// non-empty construct sequence (`INV-AUDIT-ADT-TRUST-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExplicitClusterPinMismatch {
    pub(crate) cluster_id: ClusterId,
    pub(crate) family_name: Option<String>,
    pub(crate) aligned_cols: u16,
    pub(crate) aligned_pct_id: u8,
}

/// Closed Stage-1 typestate classifying the resolved cluster relationship for a chain
/// (`INV-AUDIT-ADT-TRUST-3`), separating true orphans, verified homologous matches, and
/// unrelated user-explicit cluster pins.
#[derive(Clone, Debug)]
pub(crate) enum ResolvedClusterMatch {
    Orphan,
    Homologous,
    UnrelatedExplicitPin(ExplicitClusterPinMismatch),
}

/// Closed Karlin–Altschul homology admission gate for [`ClusterPin::UserExplicit`] against a
/// non-empty construct sequence (`INV-AUDIT-ADT-TRUST-3`).
///
/// Rejects (`false`) iff:
/// - `hit` is `None` or `hit.cluster_id != cid`, OR
/// - `aligned_cols < 15` UNLESS it is a genuine high-identity short-peptide cluster match
///   (`aligned_cols >= 8 && aligned_pct_id >= 60 && cov_target >= 70`), OR
/// - `aligned_cols < 30 && aligned_pct_id < 25`, OR
/// - `aligned_pct_id < 20 && (bit_score < 30.0 || e_value > 1e-3)`.
///
/// Preserves genuine twilight-zone remote homologs (`15–19%` ID with strong Karlin–Altschul
/// `bit_score >= 30.0` and `E <= 1e-3`) and short-peptide clusters (`8–14 aa` covering `>= 70%`
/// of the centroid at `>= 60%` identity) while fail-closing on unrelated family pins.
#[inline]
#[must_use]
fn explicit_pin_passes_homology_gate(cid: ClusterId, hit: Option<&TransitiveClusterHit>) -> bool {
    let Some(h) = hit else {
        return false;
    };
    if h.cluster_id != cid {
        return false;
    }
    let aligned_cols = h.matches_1d.saturating_add(h.mismatches_1d);
    let aligned_pct_id = h.pct_id_aligned;
    if aligned_cols < 15 {
        return aligned_cols >= 8 && aligned_pct_id >= 60 && h.cov_target >= 70;
    }
    if aligned_cols < 30 && aligned_pct_id < 25 {
        return false;
    }
    if aligned_pct_id < 20 && (!h.bit_score.is_finite() || h.bit_score < 30.0 || h.e_value > 1e-3) {
        return false;
    }
    true
}

impl ResolvedClusterMatch {
    /// Classifies a chain's Stage-1 search result under `cluster_pin` and
    /// `seeded_from_cluster_centroid` (`true` ONLY for cluster-only audits whose sequence was
    /// unpacked directly from the pinned cluster centroid, never for `parent`-seeded audits).
    #[must_use]
    pub(crate) fn classify(
        cluster_pin: ClusterPin,
        seeded_from_cluster_centroid: bool,
        top_hit: Option<&TransitiveClusterHit>,
        pinned_family_name: Option<String>,
    ) -> Self {
        if let ClusterPin::UserExplicit(cid) = cluster_pin
            && !seeded_from_cluster_centroid
            && !explicit_pin_passes_homology_gate(cid, top_hit)
        {
            let aligned_cols = top_hit
                .filter(|h| h.cluster_id == cid)
                .map_or(0, |h| h.matches_1d.saturating_add(h.mismatches_1d));
            let aligned_pct_id = top_hit
                .filter(|h| h.cluster_id == cid)
                .map_or(0, |h| h.pct_id_aligned);
            return Self::UnrelatedExplicitPin(ExplicitClusterPinMismatch {
                cluster_id: cid,
                family_name: pinned_family_name,
                aligned_cols,
                aligned_pct_id,
            });
        }
        match top_hit {
            Some(_) => Self::Homologous,
            None => Self::Orphan,
        }
    }
}

/// Coordinate-frame relationship between a submitted construct sequence and an exact-member
/// vault sequence anchor (`INV-D1-EXACT-ANCHOR-4`, `INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`,
/// `size_of::<Option<...>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExactMemberMatchFrame {
    /// Submitted sequence matches a vault member verbatim across `1..=L` (allowing `U -> X`
    /// storage equivalence). Suppresses extreme C-terminal `C-tag` (`EPEA`) false positives.
    FullLengthVerbatim = 1,
    /// Construct N-terminus is flush (`n_synthetic_end == 0`), but a synthetic C-terminal cassette
    /// (`c_synthetic_start < L`, e.g., `GFP-EPEA`) was stripped before matching.
    CTermCassetteStripped = 2,
    /// Construct carries an N-terminal synthetic tag/protease cassette (`n_synthetic_end > 0`)
    /// stripped prior to matching the native vault member.
    NTermCassetteShifted = 3,
}

const _: () = assert!(core::mem::size_of::<ExactMemberMatchFrame>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExactMemberMatchFrame>>() == 1);

/// Total post-promotion cluster membership scope of an [`ExactMemberAnchor`]
/// (`INV-SEAM-STAGE1C-BRIDGE-4`, `size_of::<Option<...>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExactAnchorClusterScope {
    /// `seq_id` resides inside `matched[0].cluster_id`.
    InPrimaryCluster = 1,
    /// Exact member `seq_id` was byte-verified in another cluster (e.g. a fragment-centroid
    /// cluster blocked by the Fragment-Centroid Guard, `exact_hit == None`, or a pre-selected
    /// primary cluster); `matched[0]` remains the primary MSA/clade cluster while `seq_id`
    /// certifies exact wild-type vault identity when `!cluster_pin.is_user_explicit()`.
    CrossClusterFragmentGuarded = 2,
}

const _: () = assert!(core::mem::size_of::<ExactAnchorClusterScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExactAnchorClusterScope>>() == 1);

/// Resolved exact vault member identity, coordinate-frame provenance, and primary-cluster scope
/// (`INV-D1-EXACT-ANCHOR-4`, `INV-SEAM-STAGE1C-BRIDGE-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExactMemberAnchor {
    pub(crate) seq_id: SeqId,
    pub(crate) match_frame: ExactMemberMatchFrame,
    pub(crate) scope: ExactAnchorClusterScope,
}

impl ExactMemberAnchor {
    #[inline]
    #[must_use]
    const fn in_primary(seq_id: SeqId, match_frame: ExactMemberMatchFrame) -> Self {
        Self {
            seq_id,
            match_frame,
            scope: ExactAnchorClusterScope::InPrimaryCluster,
        }
    }
}

/// Cohesive Pass-1 domain-cover indices, effective segment topologies, and complementary uncovered
/// 0-based `[s0, e0)` segments produced when Pass-2 multi-domain enrichment is warranted
/// (`INV-W2A-COVER-INTERVALS-1`).
pub(crate) struct Pass1CoverUncoveredPlan {
    pub(crate) cover_indices: Vec<usize>,
    pub(crate) cover_topologies: Vec<structural_model::DomainTopologySpan>,
    pub(crate) uncovered_segments: Vec<(usize, usize)>,
}

/// Maximum surviving Pass-2 cluster hits retained per uncovered domain segment
/// (`INV-W2A-PASS2-BOUNDED-2`).
const PASS2_MAX_HITS_PER_SEGMENT: usize = 8;
/// Minimum alignment length and query-span width (`30 aa`, matching `MIN_COMPOSITE_DOMAIN_LEN`)
/// required to admit a Pass-2 domain hit.
const PASS2_MIN_DOMAIN_ALN_LEN: u32 = 30;
/// Minimum aligned sequence identity (`25%`) required to admit a Pass-2 domain hit.
const PASS2_MIN_DOMAIN_PCT_ID: u8 = 25;
/// Minimum calibrated Karlin-Altschul bit-score (`30.0 bits`) required to admit a Pass-2 domain hit.
const PASS2_MIN_DOMAIN_BIT_SCORE: f32 = 30.0;
/// Maximum full-construct Karlin-Altschul E-value (`1e-3`, matching `MULTIDOMAIN_UNIT_MAX_E_VALUE`)
/// required to admit a Pass-2 domain hit.
const PASS2_MAX_DOMAIN_E_VALUE: f64 = 1.0e-3;
/// Minimum target centroid coverage (`50%`) for a globular domain hit unless the aligned span
/// itself covers at least `PASS2_MIN_DOMAIN_CROP_ALIGNED_COLS` (`45 aa`).
const PASS2_MIN_DOMAIN_TARGET_COV: u8 = 50;
const PASS2_MIN_DOMAIN_CROP_ALIGNED_COLS: usize = 45;
const GIANT_QUERY_PASS2_GUARD_LEN: usize = 2_048;
const ULTRA_GIANT_QUERY_PASS2_GUARD_LEN: usize = 8_192;

/// Maximum batch candidates sampled for modal-cluster cold batch seeding (`INV-W1A-MODAL-BATCH-SEED-5`).
pub(crate) const MAX_MODAL_BATCH_SEED_SAMPLES: usize = 16;

/// Maximum unique `.pvault` `SeqId`s decoded during Stage 1c `SeqHash64` + `.p3djoin` bridging
/// (`INV-SEAM-STAGE1C-BRIDGE-4`).
const MAX_STAGE1C_UNIQUE_SIDS: usize = 16;

/// Widened Stage 2 Syncmer-cluster exact-member probe window (`INV-SEAM-STAGE1C-BRIDGE-4`).
const STAGE2_EXACT_PROBE_CLUSTER_WINDOW: usize = 64;

/// Fragment-Centroid Guard thresholds (`INV-SEAM-STAGE1C-BRIDGE-4`): prevents downgrading an
/// intact higher-identity Syncmer leader (`matched[0]`) to a fragment/degraded-centroid cluster
/// solely because the exact wild-type member was clustered under a truncated representative.
const FRAGMENT_GUARD_COV_LOSS_PP: u8 = 10;
const FRAGMENT_GUARD_EXACT_MIN_COV: u8 = 80;
const FRAGMENT_GUARD_SYNCMER_INTACT_COV: u8 = 85;

/// Minimum canonical aligned substitution columns (`Match | Substitute`) required to evaluate
/// composition-based statistics (`INV-5`).
const CBS_MIN_ALIGNED_SUB_COLS: usize = 15;
/// High-identity unconditional exemption floor (`>= 70%`) for CBS homolog admission (`INV-5`).
const CBS_EXEMPT_HIGH_ID_PCT: u8 = 70;
/// Minimum compositional score inflation (`half-bit raw/col`) to trigger CBS gating (`INV-5`).
const CBS_TRIGGER_DELTA_MU_MIN: f64 = 0.40;
/// Shannon entropy trigger ceiling (`bits`, Wootton & Federhen 1993) for CBS gating.
const CBS_TRIGGER_ENTROPY_MAX_BITS: f64 = 3.45;
/// Top-4 amino acid cumulative fraction trigger floor for CBS gating.
const CBS_TRIGGER_TOP4_MIN_FRAC: f64 = 0.58;
/// Minimum composition-adjusted bit score (`bits`) for biased alignment admission.
const CBS_MIN_BIT_SCORE: f64 = 30.0;
/// Maximum database-wide composition-adjusted E-value (`Altschul et al. 2001`) for biased admission.
const CBS_MAX_E_VALUE: f64 = 1.0e-3;
/// Severe compositional skew Shannon entropy ceiling (`bits`) triggering secondary $\kappa_{\text{id}}$ check.
const CBS_SEVERE_ENTROPY_MAX_BITS: f64 = 3.25;
/// Severe compositional skew top-4 fraction floor triggering secondary $\kappa_{\text{id}}$ check.
const CBS_SEVERE_TOP4_MIN_FRAC: f64 = 0.60;
/// Bit-score ceiling (`bits`) below which severely skewed alignments require $\kappa_{\text{id}} \ge 0.20$.
const CBS_SEVERE_BIT_SCORE_MIN: f64 = 35.0;
/// Minimum Cohen's $\kappa_{\text{id}}$ identity excess over compositional chance on marginal severely skewed hits.
const CBS_SEVERE_MIN_ID_KAPPA: f64 = 0.20;

/// Exact half-bit BLOSUM62 background pair expectation
/// $\mu_{\text{bg}} = \sum_{a,b < 20} \tilde{p}_{\text{bg},a} \tilde{p}_{\text{bg},b} S_{\text{B62}}(a,b) \approx -0.9957$
/// computed at compile time directly from `BLOSUM62_BG_PROBS` (renormalized to 1.0) and `BLOSUM62_SCORES`.
const fn compute_blosum62_bg_pair_mu() -> f64 {
    let mut sum_p = 0.0_f64;
    let mut i = 0usize;
    while i < 20 {
        sum_p += BLOSUM62_BG_PROBS[i] as f64;
        i += 1;
    }
    let inv_p = 1.0_f64 / sum_p;
    let mut mu = 0.0_f64;
    let mut a = 0usize;
    while a < 20 {
        let pa = (BLOSUM62_BG_PROBS[a] as f64) * inv_p;
        let mut b = 0usize;
        while b < 20 {
            let pb = (BLOSUM62_BG_PROBS[b] as f64) * inv_p;
            mu += pa * pb * (BLOSUM62_SCORES[a][b] as f64);
            b += 1;
        }
        a += 1;
    }
    mu
}

const BLOSUM62_BG_PAIR_MU: f64 = compute_blosum62_bg_pair_mu();

/// Exact ungapped Karlin-Altschul scale `lambda_u_bg` solving
/// `sum_{a,b<20} p_bg[a] * p_bg[b] * exp(lambda_u * BLOSUM62[a][b]) = 1`
/// directly on normalized `BLOSUM62_BG_PROBS` and `BLOSUM62_SCORES` (`Altschul et al., 2001`, Eq. 2).
/// Using the exact MGF root of `BLOSUM62_BG_PROBS` (distinct from the rounded 4-digit NCBI constant
/// `0.3176`) guarantees exact `lambda_scale_ratio == 1.0` (`< 1e-12`) on canonical background composition.
const BLOSUM62_BG_EXACT_LAMBDA_U: f64 = 0.320_785_298_332_895_2;

/// Minimum integer score in `BLOSUM62_SCORES[0..20][0..20]` (`-4`) and histogram span (`[-4, +11]`).
const BLOSUM62_SCORE_MIN: i32 = -4;
const BLOSUM62_SCORE_HIST_LEN: usize = 16;

/// Closed 1-byte rejection reason for audit-seam Composition-Based Statistics (CBS) homolog
/// admission gating (`INV-5`, `size_of::<CbsRejectionReason>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum CbsRejectionReason {
    /// Composition-adjusted bit score $S'_{\text{cbs}} < 30.0\text{ bits}$ or database-wide
    /// Altschul (2001) $E_{\text{cbs}} > 10^{-3}$ on a compositionally biased alignment.
    CompositionInflatedScore = 1,
    /// Severe compositional skew ($H_{\min} < 3.25\text{ bits}$ or $f_{\text{top4,max}} \ge 0.60$)
    /// with both marginal $S'_{\text{cbs}} < 35.0\text{ bits}$ and insufficient composition-corrected
    /// identity excess (Cohen's $\kappa_{\text{id}} < 0.20$).
    LowEntropyInsufficientIdentityExcess = 2,
}

const _: () = assert!(core::mem::size_of::<CbsRejectionReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CbsRejectionReason>>() == 1);

/// Stack-only diagnostic summary of a single alignment's Composition-Based Statistics evaluation
/// (`INV-5`, Altschul et al. 2001 Eq. 2 $\lambda_u$-rescaling with zero-double-penalization
/// `LocalSlidingWindow20` accounting).
#[derive(Copy, Clone, Debug, PartialEq)]
struct CbsAlignmentEval {
    aligned_sub_cols: usize,
    query_entropy_bits: f64,
    target_entropy_bits: f64,
    query_top4_frac: f64,
    target_top4_frac: f64,
    mu_comp: f64,
    delta_mu_bias: f64,
    local_bias_deducted_mean: f64,
    lambda_u: f64,
    lambda_scale_ratio: f64,
    cbs_bit_score: f64,
    cbs_e_value: f64,
    id_kappa: f64,
}

/// Evaluates the collapsed 16-bin BLOSUM62 MGF `f(lambda) = sum_{s=-4..=11} w[s] * exp(lambda * s) - 1`
/// and its derivative `f'(lambda) = sum_{s=-4..=11} s * w[s] * exp(lambda * s)` using a single
/// `f64::exp` call and sequential multiplications (zero heap allocation).
#[inline]
fn eval_blosum62_hist_mgf(hist: &[f64; BLOSUM62_SCORE_HIST_LEN], lam: f64) -> (f64, f64) {
    let r = lam.exp();
    let inv_r = 1.0_f64 / r;
    let mut f = hist[4] - 1.0_f64; // s = 0 term
    let mut df = 0.0_f64;

    let mut p_neg = inv_r;
    for k in 1..=4usize {
        let w = hist[4 - k];
        if w > 0.0 {
            let term = w * p_neg;
            f += term;
            df -= (k as f64) * term;
        }
        p_neg *= inv_r;
    }

    let mut p_pos = r;
    for k in 1..=11usize {
        let w = hist[4 + k];
        if w > 0.0 {
            let term = w * p_pos;
            f += term;
            df += (k as f64) * term;
        }
        p_pos *= r;
    }
    (f, df)
}

/// Solves the exact 20x20 BLOSUM62 composition-specific ungapped Karlin-Altschul scale
/// `lambda_u > 0` satisfying `sum_{a,b<20} p_q[a] * p_t[b] * exp(lambda_u * BLOSUM62[a][b]) = 1`
/// (Altschul et al., *Nucleic Acids Res.* 2001, Eq. 2) via bracketed safeguarded Newton-Raphson
/// over the collapsed 16-bin integer score histogram (`< 1 us`, zero heap allocation).
///
/// Returns `(lambda_u, mu_comp, p_id_comp)`; returns `lambda_u = 0.0` whenever `mu_comp >= 0.0`
/// or no positive-scoring residue pair exists in the `(p_q, p_t)` support.
#[must_use]
fn solve_blosum62_composition_lambda_u(p_q: &[f64; 20], p_t: &[f64; 20]) -> (f64, f64, f64) {
    let mut hist = [0.0_f64; BLOSUM62_SCORE_HIST_LEN];
    let mut mu_comp = 0.0_f64;
    let mut p_id_comp = 0.0_f64;
    for a in 0..20 {
        let pa = p_q[a];
        if pa == 0.0 {
            continue;
        }
        p_id_comp += pa * p_t[a];
        let row = &BLOSUM62_SCORES[a];
        for b in 0..20 {
            let pb = p_t[b];
            if pb > 0.0 {
                let s = i32::from(row[b]);
                let w = pa * pb;
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "BLOSUM62_SCORES[0..20][0..20] values lie strictly in [-4, +11], so s - (-4) is in 0..=15"
                )]
                let idx = (s - BLOSUM62_SCORE_MIN) as usize;
                hist[idx] += w;
                mu_comp += w * f64::from(s);
            }
        }
    }

    let has_pos = hist[5..].iter().any(|&w| w > 0.0);
    if mu_comp >= 0.0 || !has_pos {
        return (0.0, mu_comp, p_id_comp);
    }

    let mut lo = 0.0_f64;
    let mut hi = BLOSUM62_BG_EXACT_LAMBDA_U;
    while hi < 64.0 {
        let (f_hi, _) = eval_blosum62_hist_mgf(&hist, hi);
        if f_hi.is_finite() && f_hi > 0.0 {
            break;
        }
        if !f_hi.is_finite() {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }

    let mut lam = if eval_blosum62_hist_mgf(&hist, hi).0.is_finite() {
        hi
    } else {
        f64::midpoint(lo, hi)
    };
    for _ in 0..32 {
        let (f, df) = eval_blosum62_hist_mgf(&hist, lam);
        if !f.is_finite() || !df.is_finite() {
            hi = lam;
            lam = f64::midpoint(lo, hi);
            continue;
        }
        if f.abs() <= 1.0e-13 {
            break;
        }
        if f > 0.0 {
            hi = lam;
        } else {
            lo = lam;
        }
        let newton = if df > 0.0 { lam - f / df } else { -1.0 };
        let next = if newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
        if (next - lam).abs() <= 1.0e-13 * lam.max(1.0) {
            lam = next;
            break;
        }
        lam = next;
    }
    (lam.max(0.0), mu_comp, p_id_comp)
}

fn shannon_entropy_and_top4_frac(probs: &[f64; 20]) -> (f64, f64) {
    let mut h = 0.0_f64;
    let mut top4 = [0.0_f64; 4];
    for &p in probs {
        if p > 0.0 {
            h -= p * p.log2();
        }
        if p > top4[3] {
            top4[3] = p;
            let mut idx = 3usize;
            while idx > 0 && top4[idx] > top4[idx - 1] {
                top4.swap(idx, idx - 1);
                idx -= 1;
            }
        }
    }
    (h, top4[0] + top4[1] + top4[2] + top4[3])
}

/// Evaluates target-length-invariant database-wide Altschul (2001) $E_{\text{cbs}}$ directly via
/// canonical [`compute_e_value_from_bit_score`] (`INV-KA-DB-TARGET-INVARIANCE-1`).
#[must_use]
fn compute_cbs_database_e_value(
    cbs_bit_score: f64,
    full_query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
) -> f64 {
    compute_e_value_from_bit_score(
        cbs_bit_score,
        full_query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        KarlinAltschulParams::BLOSUM62_GAPPED,
    )
}

struct CbsAlignedSubTallies {
    q_counts: [u32; 20],
    t_counts: [u32; 20],
    aligned_sub_cols: usize,
    exact_canon_matches: usize,
    local_bias_abs_sum: u64,
}

fn accumulate_cbs_aligned_sub_columns(
    query_residues: &[Residue],
    query_comp_bias: &[i8],
    centroid_residues: &[Residue],
    delta: &pvault_core::types::SequenceDelta,
) -> CbsAlignedSubTallies {
    let mut tallies = CbsAlignedSubTallies {
        q_counts: [0u32; 20],
        t_counts: [0u32; 20],
        aligned_sub_cols: 0,
        exact_canon_matches: 0,
        local_bias_abs_sum: 0,
    };
    let mut record_run = |q_start: usize, t_start: usize, n: usize| {
        for k in 0..n {
            if let (Some(&qr), Some(&tr)) = (
                query_residues.get(q_start + k),
                centroid_residues.get(t_start + k),
            ) {
                let qi = qr.as_usize();
                let ti = tr.as_usize();
                if qi < 20 && ti < 20 {
                    tallies.q_counts[qi] += 1;
                    tallies.t_counts[ti] += 1;
                    tallies.aligned_sub_cols += 1;
                    if qi == ti {
                        tallies.exact_canon_matches += 1;
                    }
                    let bias_abs = query_comp_bias
                        .get(q_start + k)
                        .copied()
                        .unwrap_or(0)
                        .unsigned_abs();
                    tallies.local_bias_abs_sum += u64::from(bias_abs);
                }
            }
        }
    };
    let mut q_pos = usize::from(delta.start_pos);
    let mut t_pos = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                record_run(q_pos, t_pos, n);
                q_pos = q_pos.saturating_add(n);
                t_pos = t_pos.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                record_run(q_pos, t_pos, n);
                q_pos = q_pos.saturating_add(n);
                t_pos = t_pos.saturating_add(n);
            }
            DeltaOp::Insert { residues } => {
                t_pos = t_pos.saturating_add(residues.len());
            }
            DeltaOp::Delete { len } => {
                q_pos = q_pos.saturating_add(usize::from(len.get()));
            }
        }
    }
    tallies
}

/// Evaluates exact Altschul et al. (2001) Eq. 2 $\lambda_u$-rescaling Composition-Based Statistics
/// (`Wootton & Federhen 1993`; `Altschul et al., Nucleic Acids Res. 2001`) for a single cluster hit
/// (`INV-5`).
///
/// Walks `hit.query_to_centroid.ops` strictly over `DeltaOp::Match | DeltaOp::Substitute` columns
/// so query/target residue frequencies, `lambda_u`, and `LocalSlidingWindow20` non-double-penalization
/// share exact 1-to-1 domain parity with `seq_dp.rs`/`pssm_dp.rs` and exhibit strict indel invariance.
#[must_use]
fn evaluate_alignment_cbs(
    query_residues: &[Residue],
    query_comp_bias: &[i8],
    centroid_residues: &[Residue],
    hit: &pvault_query::reader::TransitiveClusterHit,
    full_query_len: u16,
    db_space: (u64, u64),
) -> Option<CbsAlignmentEval> {
    if !hit.bit_score.is_finite() || !hit.e_value.is_finite() {
        return None;
    }
    let tallies = accumulate_cbs_aligned_sub_columns(
        query_residues,
        query_comp_bias,
        centroid_residues,
        &hit.query_to_centroid,
    );
    let aligned_sub_cols = tallies.aligned_sub_cols;
    if aligned_sub_cols < CBS_MIN_ALIGNED_SUB_COLS {
        return None;
    }

    let n_cols_f = aligned_sub_cols as f64;
    let local_bias_sum_f = tallies.local_bias_abs_sum as f64;
    let local_bias_deducted_mean = local_bias_sum_f / n_cols_f;
    let exact_f = tallies.exact_canon_matches as f64;
    let inv_n = 1.0_f64 / n_cols_f;

    let mut p_q = [0.0_f64; 20];
    let mut p_t = [0.0_f64; 20];
    for a in 0..20 {
        p_q[a] = f64::from(tallies.q_counts[a]) * inv_n;
        p_t[a] = f64::from(tallies.t_counts[a]) * inv_n;
    }
    let (query_entropy_bits, query_top4_frac) = shannon_entropy_and_top4_frac(&p_q);
    let (target_entropy_bits, target_top4_frac) = shannon_entropy_and_top4_frac(&p_t);

    let (lambda_u, mu_comp, p_id_comp) = solve_blosum62_composition_lambda_u(&p_q, &p_t);
    let delta_mu_bias = (mu_comp - BLOSUM62_BG_PAIR_MU).max(0.0);
    let lambda_scale_ratio = (lambda_u / BLOSUM62_BG_EXACT_LAMBDA_U).clamp(0.0, 1.0);

    let ka = KarlinAltschulParams::BLOSUM62_GAPPED;
    let ln_k = ka.k.ln();
    let s_dp = ((f64::from(hit.bit_score) * core::f64::consts::LN_2 + ln_k) / ka.lambda).max(0.0);
    let s_raw = s_dp + local_bias_sum_f;
    let s_adj = if lambda_scale_ratio == 0.0 || s_dp <= 0.0 {
        0.0
    } else {
        s_dp.min(s_raw * lambda_scale_ratio)
    };
    let cbs_bit_score = if s_adj <= 0.0 {
        0.0
    } else {
        ((ka.lambda * s_adj - ln_k) / core::f64::consts::LN_2).max(0.0)
    };
    let cbs_e_value = if cbs_bit_score <= 0.0 {
        f64::INFINITY
    } else {
        compute_cbs_database_e_value(
            cbs_bit_score,
            full_query_len,
            hit.centroid_len,
            db_space.0,
            db_space.1,
        )
    };
    let p_id_obs = exact_f * inv_n;
    let id_kappa = (p_id_obs - p_id_comp) / (1.0_f64 - p_id_comp).max(1.0e-6);

    Some(CbsAlignmentEval {
        aligned_sub_cols,
        query_entropy_bits,
        target_entropy_bits,
        query_top4_frac,
        target_top4_frac,
        mu_comp,
        delta_mu_bias,
        local_bias_deducted_mean,
        lambda_u,
        lambda_scale_ratio,
        cbs_bit_score,
        cbs_e_value,
        id_kappa,
    })
}

/// Applies the `INV-5` compositional-bias admission decision to an evaluated alignment.
#[inline]
#[must_use]
fn classify_cbs_rejection(eval: &CbsAlignmentEval) -> Option<CbsRejectionReason> {
    let biased = eval.delta_mu_bias >= CBS_TRIGGER_DELTA_MU_MIN
        && (eval.query_entropy_bits < CBS_TRIGGER_ENTROPY_MAX_BITS
            || eval.target_entropy_bits < CBS_TRIGGER_ENTROPY_MAX_BITS
            || eval.query_top4_frac >= CBS_TRIGGER_TOP4_MIN_FRAC
            || eval.target_top4_frac >= CBS_TRIGGER_TOP4_MIN_FRAC);
    if !biased {
        return None;
    }
    if eval.cbs_bit_score < CBS_MIN_BIT_SCORE || eval.cbs_e_value > CBS_MAX_E_VALUE {
        return Some(CbsRejectionReason::CompositionInflatedScore);
    }
    let severe_skew = eval.query_entropy_bits.min(eval.target_entropy_bits)
        < CBS_SEVERE_ENTROPY_MAX_BITS
        || eval.query_top4_frac.max(eval.target_top4_frac) >= CBS_SEVERE_TOP4_MIN_FRAC;
    if severe_skew
        && eval.cbs_bit_score < CBS_SEVERE_BIT_SCORE_MIN
        && eval.id_kappa < CBS_SEVERE_MIN_ID_KAPPA
    {
        return Some(CbsRejectionReason::LowEntropyInsufficientIdentityExcess);
    }
    None
}

/// Closed length-tier policy governing bounded Pass-2 uncovered-segment enrichment on giant
/// (`> 2,048 aa`) constructs (`INV-GIANT-PASS2-ZERO-HIT-GUARD-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AuditPass2FlankPolicy {
    StandardLe2048 = 0,
    Giant2049To8192 = 1,
    UltraGiantGt8192 = 2,
}

impl AuditPass2FlankPolicy {
    #[inline]
    #[must_use]
    pub(crate) const fn from_query_len(query_len: usize) -> Self {
        if query_len <= GIANT_QUERY_PASS2_GUARD_LEN {
            Self::StandardLe2048
        } else if query_len <= ULTRA_GIANT_QUERY_PASS2_GUARD_LEN {
            Self::Giant2049To8192
        } else {
            Self::UltraGiantGt8192
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn requires_significant_pass1_hit(self) -> bool {
        !matches!(self, Self::StandardLe2048)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn max_secondary_flanks(self) -> usize {
        match self {
            Self::StandardLe2048 => 3,
            Self::Giant2049To8192 => 2,
            Self::UltraGiantGt8192 => 1,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn effective_segment_pass_mode(
        self,
        seg_len: usize,
        caller_mode: HomologSearchPassMode,
    ) -> HomologSearchPassMode {
        if matches!(self, Self::StandardLe2048) || seg_len <= GIANT_QUERY_PASS2_GUARD_LEN {
            caller_mode
        } else if matches!(caller_mode, HomologSearchPassMode::TwoPassAdaptive) {
            HomologSearchPassMode::SinglePassFast
        } else {
            caller_mode
        }
    }
}

/// Returns `true` iff `matched` contains at least one statistically significant Pass-1 homolog
/// hit (`bit_score >= 30.0`, `e_value <= 1e-3`, both finite) qualifying a giant (`> 2,048 aa`)
/// construct for bounded Pass-2 uncovered-flank enrichment (`INV-GIANT-PASS2-ZERO-HIT-GUARD-5`).
#[inline]
#[must_use]
pub(crate) fn has_significant_pass1_hit(
    matched: &[pvault_query::reader::TransitiveClusterHit],
) -> bool {
    matched.iter().any(|h| {
        h.bit_score.is_finite()
            && h.bit_score >= PASS2_MIN_DOMAIN_BIT_SCORE
            && h.e_value.is_finite()
            && h.e_value <= PASS2_MAX_DOMAIN_E_VALUE
    })
}

/// Query-length-only Karlin-Altschul $E$-value rescaling from an already-calibrated `bit_score`
/// $S'$ (`Karlin & Altschul 1990`; `Altschul et al. 2001`), preserving `1D-12`
/// $\lambda_{\text{PSSM}}/\lambda_{\text{B62}}$ calibration for Pass-2/Pass-3 PSSM hits while
/// adjusting the target-length-invariant database effective search space
/// (`INV-KA-DB-TARGET-INVARIANCE-1`) to full construct length.
#[must_use]
pub(crate) fn rescale_pass2_e_value_for_full_query_len(
    bit_score: f32,
    full_query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
) -> f64 {
    if !bit_score.is_finite() || bit_score < 0.0 {
        return f64::INFINITY;
    }
    compute_e_value_from_bit_score(
        f64::from(bit_score),
        full_query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        KarlinAltschulParams::BLOSUM62_GAPPED,
    )
}

/// Rebases a Pass-2 sub-segment hit into full cargo-frame coordinates, rescales strictly
/// query-length-dependent Karlin-Altschul `e_value` + `cov_query` / `pct_id_to_query`, and
/// enforces the non-trivial globular domain admission gate (`INV-W2A-PASS2-BOUNDED-2`).
pub(crate) fn rebase_and_gate_pass2_hit(
    mut sh: pvault_query::reader::TransitiveClusterHit,
    seg_s0: usize,
    full_len: usize,
    db_space: (u64, u64),
) -> Option<pvault_query::reader::TransitiveClusterHit> {
    if full_len == 0
        || sh.aln_len < PASS2_MIN_DOMAIN_ALN_LEN
        || sh.query_span.len() < PASS2_MIN_DOMAIN_ALN_LEN as usize
        || sh.pct_id_aligned < PASS2_MIN_DOMAIN_PCT_ID
        || !sh.bit_score.is_finite()
        || sh.bit_score < PASS2_MIN_DOMAIN_BIT_SCORE
    {
        return None;
    }
    let aligned_cols = usize::from(sh.matches_1d).saturating_add(usize::from(sh.mismatches_1d));
    if sh.cov_target < PASS2_MIN_DOMAIN_TARGET_COV
        && aligned_cols < PASS2_MIN_DOMAIN_CROP_ALIGNED_COLS
    {
        return None;
    }
    let off_u16 = u16::try_from(seg_s0).ok()?;
    let new_s1 = sh.query_span.start_1based().checked_add(off_u16)?;
    let new_e1 = sh.query_span.end_1based().checked_add(off_u16)?;
    if usize::from(new_e1) > full_len {
        return None;
    }
    let rebased_span = ConstructSpan1::from_raw_1based(new_s1, new_e1)?;
    let new_delta_start = sh.query_to_centroid.start_pos.checked_add(off_u16)?;
    let full_len_u16 = u16::try_from(full_len).unwrap_or(u16::MAX);
    let e_value_full = rescale_pass2_e_value_for_full_query_len(
        sh.bit_score,
        full_len_u16,
        sh.centroid_len,
        db_space.0,
        db_space.1,
    );
    if !e_value_full.is_finite() || e_value_full > PASS2_MAX_DOMAIN_E_VALUE {
        return None;
    }
    sh.query_span = rebased_span;
    sh.query_to_centroid.start_pos = new_delta_start;
    sh.e_value = e_value_full;
    sh.cov_query = u8::try_from(((aligned_cols * 100) / full_len).min(100)).unwrap_or(100);
    sh.pct_id_to_query =
        u8::try_from(((usize::from(sh.pct_id_aligned) * usize::from(sh.cov_query)) / 100).min(100))
            .unwrap_or(sh.pct_id_aligned);
    Some(sh)
}

fn overlaps_pass1_cover_or_accepted(
    cand: &pvault_query::reader::TransitiveClusterHit,
    cand_topology: &structural_model::DomainTopologySpan,
    pass1_cover_topologies: &[(ClusterId, structural_model::DomainTopologySpan)],
    accepted_pass2: &[pvault_query::reader::TransitiveClusterHit],
    seq_len: usize,
) -> bool {
    if pass1_cover_topologies
        .iter()
        .any(|(_, cov_topo)| cov_topo.overlaps(cand_topology, 10))
    {
        return true;
    }
    accepted_pass2.iter().any(|eh| {
        if eh.cluster_id != cand.cluster_id {
            return false;
        }
        let eh_topo = chain_eval::extract_effective_domain_topology(eh, seq_len);
        eh_topo.overlaps(cand_topology, 10)
    })
}

/// Merges accepted Pass-2 hits immediately behind Pass-1 cover leaders (preserving `matched[0]`
/// unconditionally at index `0`) and evicts any rejected non-cover Pass-1 entry superseded by an
/// accepted Pass-2 `(cluster_id, overlapping query_span)` hit (`INV-W2A-PASS2-BOUNDED-2`).
pub(crate) fn merge_pass2_domain_hits(
    matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    cover_indices: &[usize],
    accepted_pass2: Vec<pvault_query::reader::TransitiveClusterHit>,
) {
    if accepted_pass2.is_empty() || matched.is_empty() {
        return;
    }
    let old = std::mem::take(matched);
    let mut is_cover = vec![false; old.len()];
    for &idx in cover_indices {
        if let Some(slot) = is_cover.get_mut(idx) {
            *slot = true;
        }
    }
    let pass2_keys: Vec<(ClusterId, ConstructSpan1)> = accepted_pass2
        .iter()
        .map(|h| (h.cluster_id, h.query_span))
        .collect();
    let mut cover_leaders = Vec::with_capacity(cover_indices.len());
    let mut remaining_pass1 = Vec::with_capacity(old.len().saturating_sub(cover_indices.len()));
    for (idx, hit) in old.into_iter().enumerate() {
        if is_cover[idx] {
            cover_leaders.push(hit);
        } else {
            let superseded = pass2_keys.iter().any(|&(cid, sp)| {
                cid == hit.cluster_id
                    && pvault_query::reader::search::spans1_overlap(sp, hit.query_span, 10)
            });
            if !superseded {
                remaining_pass1.push(hit);
            }
        }
    }
    matched.reserve(cover_leaders.len() + accepted_pass2.len() + remaining_pass1.len());
    matched.extend(cover_leaders);
    matched.extend(accepted_pass2);
    matched.extend(remaining_pass1);
}

/// Closed 1-byte provenance ADT certifying whether a chain's Stage-1 `cluster_hits` were produced
/// exclusively by an unpinned, unforced, full-query Pass-1 primary-vault search with pairwise
/// distinct `cluster_id`s and zero fallback/sub-segment mutations (`INV-LANE7-STAGE1-REUSE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Stage1Pass1ReuseProvenance {
    #[default]
    Ineligible = 0,
    PureFullQueryPass1 = 1,
}

const _: () = assert!(core::mem::size_of::<Stage1Pass1ReuseProvenance>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Stage1Pass1ReuseProvenance>>() == 1);

/// Returns `true` iff every hit in `hits` carries a distinct `cluster_id` (certifying absence of
/// multi-copy tandem-repeat hits before CBS filtering, `INV-LANE7-STAGE1-REUSE-1`).
fn has_pairwise_distinct_cluster_ids(hits: &[pvault_query::reader::TransitiveClusterHit]) -> bool {
    if hits.len() <= 1 {
        return true;
    }
    let mut ids: Vec<u32> = hits.iter().map(|h| h.cluster_id.get()).collect();
    ids.sort_unstable();
    ids.windows(2).all(|w| w[0] != w[1])
}

pub(crate) struct ChainAuditSearchOutcome {
    pub(crate) clusters: ChainClusterHitCsr,
    pub(crate) exact_member_anchors: Vec<Option<ExactMemberAnchor>>,
    pub(crate) pass1_reuse_provenance: Vec<Stage1Pass1ReuseProvenance>,
}

/// Parsed labeled batch construct candidate retained for modal-cluster cold batch seeding.
#[derive(Clone)]
pub(crate) struct ParsedBatchCandidate {
    pub(crate) orig_idx: usize,
    pub(crate) label: String,
    pub(crate) residues: Vec<Residue>,
}

/// Deterministic per-cluster vote tally during modal-cluster cold batch seeding.
#[derive(Copy, Clone, Debug)]
struct ModalClusterVote {
    vote_count: usize,
    best_cluster_score: i32,
    best_cluster_pct_id: u8,
    best_rep_pct_id: u8,
    best_rep_score: i32,
    best_cand_idx: usize,
    /// Sampled index of `construct_seqs[0]` (`orig_idx == 0`) if it belongs to this cluster
    /// (`INV-BATCH-ANCHOR-2`), preventing cold-batch seeding from swapping `chains[0]` away from
    /// the user's submitted parent anchor.
    first_entry_cand_idx: Option<usize>,
}

#[derive(Copy, Clone)]
pub(crate) struct EmptyChainSeedSpec<'a> {
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) raw_is_empty: bool,
    pub(crate) sampled_batch_candidates: &'a [ParsedBatchCandidate],
    pub(crate) raw_parents: &'a [ResolvedParentChain],
}

fn seed_empty_chains_from_parent(
    raw_parents: &[ResolvedParentChain],
    has_suite_req: bool,
    has_candidate_seqs: bool,
    parsed: &mut TolerantParsedChains,
) -> anyhow::Result<bool> {
    if has_suite_req {
        if raw_parents.len() != 1 {
            anyhow::bail!(
                "Batch construct ranking and windowed DMS scanning with parent require a single-chain parent (got {} chains)",
                raw_parents.len()
            );
        }
        let p0 = &raw_parents[0];
        // Do NOT auto-pin `ClusterPin::AutoSeededForSuite` from `p0.cluster_id()` (`INV-7`):
        // standalone `parent=` and `parent= + mutations/construct_seqs/dms_span` must execute
        // the exact same Stage 1 cluster search, RW-14 promotion, and Stage 3 template admission.
        parsed.replace_with_seeded_chain(ParsedFastaChain {
            chain_id: 0,
            header: p0.label.clone(),
            raw_header: p0.label.clone(),
            residues: p0.residues.clone(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        });
        return Ok(true);
    }
    // Direct WT audit via `parent` (with or without pinned `cluster`, single accession or
    // multi-chain FASTA) without requiring redundant `fasta`, `mutations`, or `dms_window`
    // (`INV-T1-B8`, `INV-CORE-PARENT-CLUSTER-PREC-5`). Keeping `seeded_from_cluster_centroid = false`
    // ensures `ClusterHomologyMismatch` validates the pinned cluster against `parent`'s sequence.
    if !has_candidate_seqs {
        let seeded: Vec<ParsedFastaChain> = raw_parents
            .iter()
            .enumerate()
            .map(|(idx, p)| ParsedFastaChain {
                chain_id: u16::try_from(idx).unwrap_or(u16::MAX),
                header: p.label.clone(),
                raw_header: p.label.clone(),
                residues: p.residues.clone(),
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            })
            .collect();
        parsed.replace_with_seeded_chains(seeded);
        return Ok(true);
    }
    Ok(false)
}

/// Resolves the mature post-signal-peptide query span (`sp_end+1..=len`) when `residues` carries
/// a cleaved N-terminal signal peptide or canonical recombinant leader with at least
/// `MIN_MATURE_CORE_LEN` downstream residues (`A9 #2`).
#[must_use]
fn resolve_fragment_guard_mature_span(residues: &[Residue]) -> Option<ConstructSpan1> {
    let seq_len = residues.len();
    let seq_len_u16 = u16::try_from(seq_len).ok()?;
    let sp_end1 = pvault_core::biophysics::detect_canonical_expression_leader_with_core(residues)
        .map(|h| h.cleavage_end)
        .or_else(|| {
            pvault_core::biophysics::compute_soluble_core_crop(
                pvault_core::types::PolypeptideSlice::full_length(residues),
            )
            .signal_peptide_cleavage_pos
            .map(pvault_core::types::ConstructPos1::get)
        })?;
    let mature_start1 = sp_end1.checked_add(1)?;
    let mature_len = seq_len.saturating_sub(usize::from(sp_end1));
    if mature_start1 > seq_len_u16 || mature_len < pvault_core::biophysics::MIN_MATURE_CORE_LEN {
        return None;
    }
    ConstructSpan1::from_raw_1based(mature_start1, seq_len_u16)
}

#[inline]
#[must_use]
fn effective_fragment_guard_cov_pct(
    hit: &pvault_query::reader::TransitiveClusterHit,
    mature_span: Option<ConstructSpan1>,
) -> u8 {
    let Some(ms) = mature_span else {
        return hit.cov_query;
    };
    let mature_len = usize::from(ms.len_u16()).max(1);
    let overlap_len = hit
        .query_span
        .intersect(ms)
        .map_or(0usize, |ov| usize::from(ov.len_u16()));
    let mature_cov = overlap_len
        .saturating_mul(100)
        .saturating_add(mature_len / 2)
        / mature_len;
    let mature_cov_u8 = u8::try_from(mature_cov.min(100)).unwrap_or(100);
    hit.cov_query.max(mature_cov_u8)
}

/// Returns `true` iff `exact_hit`'s cluster centroid is strictly fragmented relative to
/// `syncmer_top` (`INV-SEAM-STAGE1C-BRIDGE-4`, `INV-W9-EXACT-VAULT-PARITY-9`, `A9 #2`).
///
/// Restricted strictly to coverage/fragment degradation so an intact full-length exact-member
/// cluster (e.g. `P00918` cluster `8005399`, `P07203` cluster `6142567`, or SP-bearing `P61823`
/// cluster `13414295` whose centroid covers 100% of mature `RNase` A) is never displaced by a sister
/// cluster solely because an arbitrary `UniRef30` centroid has higher 1D identity or matches a
/// cleaved N-terminal signal peptide. Harmonizes with `RW-14` (`INV-PR4-TIEBAND-STAB-2`): never
/// blocks promoting a deep evolutionary exact-member cluster (`member_count >= 16` and `>= 4x`
/// leader depth) over a shallow (`member_count < 16`) Syncmer leader so WT and 1-aa mutants
/// converge onto the same deep cluster.
#[inline]
#[must_use]
fn is_fragment_or_degraded_centroid_relative_to(
    exact_hit: &pvault_query::reader::TransitiveClusterHit,
    syncmer_top: &pvault_query::reader::TransitiveClusterHit,
    mature_span: Option<ConstructSpan1>,
) -> bool {
    const SHALLOW_LEADER_MAX_MEMBERS: u32 = 16;
    if syncmer_top.member_count < SHALLOW_LEADER_MAX_MEMBERS
        && exact_hit.member_count
            >= SHALLOW_LEADER_MAX_MEMBERS.max(syncmer_top.member_count.saturating_mul(4))
    {
        return false;
    }
    let exact_cov = effective_fragment_guard_cov_pct(exact_hit, mature_span);
    let top_cov = effective_fragment_guard_cov_pct(syncmer_top, mature_span);
    exact_cov < FRAGMENT_GUARD_EXACT_MIN_COV
        && (exact_cov.saturating_add(FRAGMENT_GUARD_COV_LOSS_PP) < top_cov
            || top_cov >= FRAGMENT_GUARD_SYNCMER_INTACT_COV)
}

/// Shifts every `cargo_chain`-frame [`pvault_query::reader::TransitiveClusterHit`]'s `query_span`
/// and `query_to_centroid.start_pos` by `+cargo_offset_in_eval` into `eval_chain` coordinates
/// (`INV-W4C-CARGO-NORM-1`).
fn rebase_cargo_hits_to_eval_frame(
    raw_hits: &[pvault_query::reader::TransitiveClusterHit],
    cargo_offset_in_eval: u16,
    eval_len: usize,
) -> Vec<pvault_query::reader::TransitiveClusterHit> {
    if cargo_offset_in_eval == 0 {
        return raw_hits.to_vec();
    }
    let mut out = Vec::with_capacity(raw_hits.len());
    for hit in raw_hits {
        let mut shifted = hit.clone();
        if let (Some(new_s1), Some(new_e1), Some(new_start)) = (
            hit.query_span
                .start_1based()
                .checked_add(cargo_offset_in_eval),
            hit.query_span
                .end_1based()
                .checked_add(cargo_offset_in_eval),
            hit.query_to_centroid
                .start_pos
                .checked_add(cargo_offset_in_eval),
        ) && usize::from(new_e1) <= eval_len
            && let Some(new_span) = ConstructSpan1::from_raw_1based(new_s1, new_e1)
        {
            shifted.query_span = new_span;
            shifted.query_to_centroid.start_pos = new_start;
            out.push(shifted);
        }
    }
    out
}

#[derive(Copy, Clone)]
struct NearExactMemberSpec<'a> {
    target_suffix: &'a [Residue],
    max_n_prefix_aa: usize,
    max_mismatches: usize,
    candidate_seqs: Option<&'a RoaringBitmap>,
    predecode_cap: usize,
    decode_cap: usize,
}

#[derive(Copy, Clone)]
struct DeeperNearExactCandidate {
    hit_idx: usize,
    cluster_id: ClusterId,
    member_count: u32,
    exact_matches: usize,
    best_tier: ReferenceAccessionTier,
}

/// Transitive, permutation-invariant two-phase winner selection among qualifying deeper clusters
/// (`INV-PR4-TIEBAND-STAB-2`): Phase A finds the unique canonical leader maximizing exact matches,
/// and Phase B picks the best `(Reverse(best_tier), member_count, exact_matches, Reverse(cid))`
/// within `<= 0.5%` identity of that canonical leader.
fn select_deeper_near_exact_winner(qualifying: &[DeeperNearExactCandidate]) -> Option<usize> {
    let leader_exact = qualifying
        .iter()
        .max_by_key(|c| {
            (
                c.exact_matches,
                core::cmp::Reverse(c.best_tier),
                c.member_count,
                core::cmp::Reverse(c.cluster_id.get()),
            )
        })?
        .exact_matches;
    let min_exact_x200 = leader_exact.saturating_mul(199);
    qualifying
        .iter()
        .filter(|c| c.exact_matches.saturating_mul(200) >= min_exact_x200)
        .max_by_key(|c| {
            (
                core::cmp::Reverse(c.best_tier),
                c.member_count,
                c.exact_matches,
                core::cmp::Reverse(c.cluster_id.get()),
            )
        })
        .map(|c| c.hit_idx)
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    fn select_modal_batch_cluster_and_seed(
        self,
        sampled: &[ParsedBatchCandidate],
        query: &ConstructAuditQuery<'_>,
    ) -> Option<(ClusterId, usize)> {
        let tally_with_mode = |pass_mode: HomologSearchPassMode| {
            let mut votes: std::collections::BTreeMap<ClusterId, ModalClusterVote> =
                std::collections::BTreeMap::new();
            for (cand_idx, cand) in sampled.iter().enumerate() {
                let norm_res = normalize_sequence_for_batch_seeding(&cand.residues);
                let mut hits = self.reader().search_audit_homologous_clusters(
                    norm_res,
                    None,
                    pass_mode,
                    query.candidate_seqs,
                );
                self.filter_cbs_spurious_cluster_hits(norm_res, None, None, None, &mut hits);
                let Some(top) = hits.first() else {
                    continue;
                };
                let first_entry_cand_idx = (cand.orig_idx == 0).then_some(cand_idx);
                votes
                    .entry(top.cluster_id)
                    .and_modify(|v| {
                        v.vote_count += 1;
                        if first_entry_cand_idx.is_some() {
                            v.first_entry_cand_idx = first_entry_cand_idx;
                        }
                        if (top.alignment_score, top.pct_id_aligned)
                            > (v.best_cluster_score, v.best_cluster_pct_id)
                        {
                            v.best_cluster_score = top.alignment_score;
                            v.best_cluster_pct_id = top.pct_id_aligned;
                        }
                        if (top.pct_id_aligned, top.alignment_score)
                            > (v.best_rep_pct_id, v.best_rep_score)
                        {
                            v.best_rep_pct_id = top.pct_id_aligned;
                            v.best_rep_score = top.alignment_score;
                            v.best_cand_idx = cand_idx;
                        }
                    })
                    .or_insert(ModalClusterVote {
                        vote_count: 1,
                        best_cluster_score: top.alignment_score,
                        best_cluster_pct_id: top.pct_id_aligned,
                        best_rep_pct_id: top.pct_id_aligned,
                        best_rep_score: top.alignment_score,
                        best_cand_idx: cand_idx,
                        first_entry_cand_idx,
                    });
            }
            votes
                .into_iter()
                .max_by_key(|&(cid, v)| {
                    (
                        v.vote_count,
                        v.best_cluster_score,
                        v.best_cluster_pct_id,
                        core::cmp::Reverse(cid),
                    )
                })
                .map(|(cid, v)| (cid, v.first_entry_cand_idx.unwrap_or(v.best_cand_idx)))
        };

        tally_with_mode(HomologSearchPassMode::SinglePassFast).or_else(|| {
            (query.pass_mode != HomologSearchPassMode::SinglePassFast)
                .then(|| tally_with_mode(query.pass_mode))
                .flatten()
        })
    }
}

/// Outcome of Stage-0 empty-chain seeding (`INV-AUDIT-ADT-TRUST-3`).
pub(crate) enum EmptyChainSeedOutcome {
    EarlyEmptyReport(Box<ConstructAuditReportDto>),
    Ready {
        seeded_from_parent: bool,
        seeded_from_cluster_centroid: bool,
    },
}

impl EmptyChainSeedOutcome {
    const READY_DIRECT: Self = Self::Ready {
        seeded_from_parent: false,
        seeded_from_cluster_centroid: false,
    };
    const READY_CLUSTER_CENTROID: Self = Self::Ready {
        seeded_from_parent: false,
        seeded_from_cluster_centroid: true,
    };
}

impl<S: VaultStorage> AuditSvc<'_, S> {
    pub(crate) fn seed_or_bail_on_empty_chains(
        self,
        spec: EmptyChainSeedSpec<'_>,
        cluster_pin: &mut ClusterPin,
        seeded_unique_member_sid: &mut Option<SeqId>,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<EmptyChainSeedOutcome> {
        let query = spec.query;
        if !parsed.chains.is_empty() {
            return Ok(EmptyChainSeedOutcome::READY_DIRECT);
        }
        let has_suite_req = query.batch_construct_seqs.is_some() || query.dms_span.is_some();
        if !spec.raw_is_empty {
            if has_suite_req {
                anyhow::bail!(
                    "construct_seq/fasta_query must contain at least one canonical amino acid"
                );
            }
            return Ok(EmptyChainSeedOutcome::EarlyEmptyReport(Box::new(
                finalize_empty_audit_report(
                    query.policy(),
                    std::mem::take(&mut parsed.conflicts),
                    std::mem::take(&mut parsed.observations),
                ),
            )));
        }

        if !spec.raw_parents.is_empty()
            && seed_empty_chains_from_parent(
                spec.raw_parents,
                has_suite_req,
                query.candidate_seqs.is_some(),
                parsed,
            )?
        {
            return Ok(EmptyChainSeedOutcome::Ready {
                seeded_from_parent: true,
                seeded_from_cluster_centroid: false,
            });
        }

        if !cluster_pin.is_pinned() && !spec.sampled_batch_candidates.is_empty() {
            let Some((modal_cid, rep_idx)) =
                self.select_modal_batch_cluster_and_seed(spec.sampled_batch_candidates, query)
            else {
                anyhow::bail!(
                    "No homologous cluster found for any sampled construct_seqs candidate in the active vault/filter"
                );
            };
            let rep = &spec.sampled_batch_candidates[rep_idx];
            *cluster_pin = ClusterPin::AutoSeededForSuite(modal_cid);
            parsed.replace_with_seeded_chain(ParsedFastaChain {
                chain_id: 0,
                header: rep.label.clone(),
                raw_header: rep.label.clone(),
                residues: rep.residues.clone(),
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            });
            return Ok(EmptyChainSeedOutcome::READY_DIRECT);
        }

        if spec.sampled_batch_candidates.is_empty()
            && let Some(cand_bm) = query.candidate_seqs
            && self.try_seed_from_candidate_bitmap(
                cand_bm,
                cluster_pin,
                seeded_unique_member_sid,
                parsed,
            )?
        {
            return Ok(EmptyChainSeedOutcome::READY_DIRECT);
        }

        if let Some(cid) = cluster_pin.cluster_id() {
            let profile = self.reader().unpack_centroid_profile(cid)?;
            if !profile.residues.is_empty() {
                let centroid_hdr = format!("cluster_{}_centroid", cid.get());
                let termini = self.reader().cluster_centroid_termini(cid);
                parsed.replace_with_seeded_chain(ParsedFastaChain {
                    chain_id: 0,
                    header: centroid_hdr.clone(),
                    raw_header: centroid_hdr,
                    residues: profile.residues,
                    termini,
                });
                return Ok(EmptyChainSeedOutcome::READY_CLUSTER_CENTROID);
            }
        }

        if has_suite_req {
            anyhow::bail!(
                "scan_mutagenesis_span / construct_seqs requires a resolved cluster_id/family or homologous construct sequence"
            );
        }
        Ok(EmptyChainSeedOutcome::EarlyEmptyReport(Box::new(
            finalize_empty_audit_report(
                query.policy(),
                std::mem::take(&mut parsed.conflicts),
                std::mem::take(&mut parsed.observations),
            ),
        )))
    }

    fn try_seed_from_candidate_bitmap(
        self,
        cand_bm: &RoaringBitmap,
        cluster_pin: &mut ClusterPin,
        seeded_unique_member_sid: &mut Option<SeqId>,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<bool> {
        if cand_bm.is_empty() {
            anyhow::bail!("candidate_seqs / WHERE filter matched 0 sequences");
        }
        if cand_bm.len() == 1 {
            let raw_sid = cand_bm
                .min()
                .ok_or_else(|| anyhow::anyhow!("Empty singleton candidate bitmap"))?;
            let sid =
                SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
            if self.reader().seq_entry(sid).is_none()
                || self.universe_mask().is_some_and(|u| !u.contains(raw_sid))
            {
                anyhow::bail!("Unique candidate sequence (seq_id={raw_sid}) is out of bounds");
            }
            let member_cid = self.reader().index_view().cluster_id_for_seq(sid);
            if let Some(exp_cid) = cluster_pin.cluster_id()
                && member_cid != Some(exp_cid)
            {
                anyhow::bail!(
                    "Unique candidate sequence (seq_id={raw_sid}) belongs to cluster {:?}, which does not match requested cluster_id {}",
                    member_cid.map(ClusterId::get),
                    exp_cid.get()
                );
            }
            let residues = self.reader().decode_sequence(sid)?;
            if residues.is_empty() {
                anyhow::bail!("Unique candidate sequence (seq_id={raw_sid}) has empty sequence");
            }
            let (acc, desc) = self
                .reader()
                .metadata()
                .get_header(sid)
                .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
            let raw_header = if desc.is_empty() {
                acc.clone()
            } else {
                format!("{acc} {desc}")
            };
            let termini = self.reader().seq_termini_at(sid);
            parsed.replace_with_seeded_chain(ParsedFastaChain {
                chain_id: 0,
                header: acc,
                raw_header,
                residues,
                termini,
            });
            *seeded_unique_member_sid = Some(sid);
            return Ok(true);
        }

        if let Some(exp_cid) = cluster_pin.cluster_id() {
            let meta = self
                .reader()
                .cluster_meta(exp_cid)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", exp_cid.get()))?;
            if cand_bm.range_cardinality(meta.seq_id_range()) == 0 {
                anyhow::bail!(
                    "candidate_seqs / WHERE filter matched 0 sequences inside cluster_id {}",
                    exp_cid.get()
                );
            }
            return Ok(false);
        }

        let mut inferred_cid: Option<ClusterId> = None;
        let view = self.reader().index_view();
        for raw_sid in cand_bm {
            let sid =
                SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
            let cid = view
                .cluster_id_for_seq(sid)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_sid} out of bounds"))?;
            match inferred_cid {
                None => inferred_cid = Some(cid),
                Some(prev) if prev == cid => {}
                Some(prev) => {
                    anyhow::bail!(
                        "Multi-sequence WHERE filter spans multiple clusters ({} and {}); narrow to a single cluster or single sequence, or provide construct_seq",
                        prev.get(),
                        cid.get()
                    );
                }
            }
        }
        if let Some(cid) = inferred_cid {
            *cluster_pin = ClusterPin::AutoSeededForSuite(cid);
        }
        Ok(false)
    }

    #[inline]
    pub(crate) fn should_probe_1aa_n_scar(
        scar: pvault_core::biophysics::NProteaseP1PrimeScar,
        slice: &[Residue],
    ) -> bool {
        if slice.len() <= MIN_MATURE_CORE_LEN {
            return false;
        }
        match scar {
            pvault_core::biophysics::NProteaseP1PrimeScar::None => false,
            pvault_core::biophysics::NProteaseP1PrimeScar::BlockedPro => slice[0] == Residue::P,
            pvault_core::biophysics::NProteaseP1PrimeScar::CleavableNonGs => true,
        }
    }

    pub(crate) fn build_exact_probe_variants(
        residues: &[Residue],
        scar_hints: ExactProbeScarHints,
    ) -> Vec<(ExactMemberMatchFrame, Vec<Residue>)> {
        let mut variants: Vec<(ExactMemberMatchFrame, Vec<Residue>)> = Vec::with_capacity(8);
        push_unique_exact_probe_with_ux(
            &mut variants,
            ExactMemberMatchFrame::FullLengthVerbatim,
            residues,
        );
        // P0-1 & Gap 2.9b (`INV-CORE-UNIFIED-PIPELINE-7`): When `search_cargo_bounds()` stripped
        // an N-terminal protease motif leaving a 1-aa `P1'` scar (`BlockedPro` before initiator
        // `M`, or `CleavableNonGs` such as `ENLYFQ↓R` + cargo), probe `&residues[1..]` strictly
        // AFTER `FullLengthVerbatim` so native `R...`/`P...` proteins match verbatim first while
        // `His6-TEV-R-<cargo>` and `His6-TEV-G-<cargo>` resolve the identical WT anchor/cluster.
        if Self::should_probe_1aa_n_scar(scar_hints.n_p1_prime_scar, residues) {
            push_unique_exact_probe_with_ux(
                &mut variants,
                ExactMemberMatchFrame::NTermCassetteShifted,
                &residues[1..],
            );
            push_n_term_cloning_scar_probes(&mut variants, &residues[1..]);
        }
        // P0-3 (`INV-W6-ANCHOR-PREC-2`): When Stage-0 cargo normalization stripped an N-terminal
        // synthetic cassette (e.g., `N-His6-TEV-GS`, `N-His6-TEV-GHM`, or `N-His6-TEV-G` missing
        // native `Met1`), probe bounded cloning scars and `Met1`-restoration strictly AFTER
        // `FullLengthVerbatim` so untagged native proteins still match verbatim first.
        if scar_hints.n_term_cassette_stripped {
            push_n_term_cloning_scar_probes(&mut variants, residues);
        }
        let cassette = pvault_core::biophysics::scan_terminal_engineering_cassettes(residues, None);
        let bounds = cassette.search_cargo_bounds(residues);
        let core_s0 = bounds.start.min(residues.len());
        let core_e0 = bounds.end.min(residues.len()).max(core_s0);
        if (core_s0 > 0 || core_e0 < residues.len()) && (core_e0 - core_s0) >= MIN_MATURE_CORE_LEN {
            let frame = if core_s0 > 0 {
                ExactMemberMatchFrame::NTermCassetteShifted
            } else {
                ExactMemberMatchFrame::CTermCassetteStripped
            };
            let core_slice = &residues[core_s0..core_e0];
            push_unique_exact_probe_with_ux(&mut variants, frame, core_slice);
            if Self::should_probe_1aa_n_scar(bounds.n_p1_prime_scar, core_slice) {
                push_unique_exact_probe_with_ux(
                    &mut variants,
                    ExactMemberMatchFrame::NTermCassetteShifted,
                    &core_slice[1..],
                );
                push_n_term_cloning_scar_probes(&mut variants, &core_slice[1..]);
            }
            if core_s0 > 0 {
                push_n_term_cloning_scar_probes(&mut variants, core_slice);
            }
        }
        // INV-2: When an exogenous canonical recombinant expression leader (gp67, melittin, IgK,
        // pelB, OmpA, yeast MFα prepro) sits at the N-terminus, probe the leader-stripped cargo
        // strictly AFTER verbatim probing and strictly tagged as `NTermCassetteShifted` so native
        // wild-type OmpA (`P0A910`) and MFα1 (`P01149`) match `FullLengthVerbatim` first while
        // exogenous fusions (`gp67-CAH2`, `IgK-GFP`) resolve their cargo cluster without poisoning
        // `eval_sp_override` / `cargo_sp_override`.
        if let Some(leader_hit) =
            pvault_core::biophysics::detect_canonical_expression_leader(residues)
        {
            let lead_end = usize::from(leader_hit.cleavage_end);
            if lead_end > 0
                && lead_end < residues.len()
                && residues.len().saturating_sub(lead_end) >= MIN_MATURE_CORE_LEN
            {
                let post_leader = &residues[lead_end..];
                push_unique_exact_probe_with_ux(
                    &mut variants,
                    ExactMemberMatchFrame::NTermCassetteShifted,
                    post_leader,
                );
                // Also probe bounded N-terminal cloning scars (e.g. `GS`, `AS`, `M`) and the
                // conserved pSecTag2 mouse IgK V-III `+1 Asp` P1' residue (`METDTLLLWVLLLWVPGSTGD`)
                // strictly AFTER verbatim & raw post-leader probing (`A9 #3`).
                if leader_hit.kind == pvault_core::biophysics::ExpressionLeaderKind::IgK
                    && post_leader.len() > MIN_MATURE_CORE_LEN
                    && post_leader[0] == Residue::D
                {
                    push_unique_exact_probe_with_ux(
                        &mut variants,
                        ExactMemberMatchFrame::NTermCassetteShifted,
                        &post_leader[1..],
                    );
                }
                push_n_term_cloning_scar_probes(&mut variants, post_leader);
            }
        }
        variants
    }

    /// Stage 1c zero-byte exact member bridge (`INV-SEAM-STAGE1C-BRIDGE-4`): resolves exact
    /// `.pvault` members on large (`> 512k`-cluster) vaults via $O(\log N)$ `structures.p3d`
    /// `CrossTableJoinKey::BySeqHash` lookup + $O(1)$ zero-copy `.p3djoin` `chain_to_seq_id`
    /// reverse lookup + mandatory byte-exact sequence verification (zero hash-collision trust).
    fn probe_exact_member_stage1c_p3d_bridge(
        self,
        variants: &[(ExactMemberMatchFrame, Vec<Residue>)],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, ExactMemberAnchor)> {
        const MAX_MATURE_NATIVE_SP_PREFIX_AA: usize = 50;

        let (Some(p3d), Some(join_idx)) = (self.structure_vault(), self.p3d_join_bitmaps()) else {
            return None;
        };
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let universe = self.universe_mask();
        let mut scratch: Vec<Residue> = Vec::new();
        let mut cluster_cache = None;
        let mut cands: Vec<(bool, ReferenceAccessionTier, SeqId, ClusterId)> =
            Vec::with_capacity(MAX_STAGE1C_UNIQUE_SIDS);

        for (frame, seq) in variants {
            if seq.is_empty() {
                continue;
            }
            cands.clear();
            let allow_native_sp_prefix = *frame == ExactMemberMatchFrame::NTermCassetteShifted;
            let max_member_len = if allow_native_sp_prefix {
                seq.len().saturating_add(MAX_MATURE_NATIVE_SP_PREFIX_AA)
            } else {
                seq.len()
            };
            let seq_hash = SeqHash64::compute(seq);
            for p3d_cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
                let Some(sid) = join_idx.chain_to_seq_id.seq_id_for_chain(p3d_cid) else {
                    continue;
                };
                let raw_sid = sid.get();
                if universe.is_some_and(|u| !u.contains(raw_sid))
                    || candidate_seqs.is_some_and(|bm| !bm.contains(raw_sid))
                {
                    continue;
                }
                let Some(entry) = view.seq_entry(sid) else {
                    continue;
                };
                let mlen = usize::from(entry.seq_len);
                if mlen < seq.len() || mlen > max_member_len {
                    continue;
                }
                if cands.iter().any(|&(_, _, prev_sid, _)| prev_sid == sid) {
                    continue;
                }
                let Some(cid) = view.cluster_id_for_seq(sid) else {
                    continue;
                };
                let tier =
                    ReferenceAccessionTier::classify(meta.get_accession(sid).ok().as_deref());
                cands.push((mlen > seq.len(), tier, sid, cid));
                if cands.len() >= MAX_STAGE1C_UNIQUE_SIDS {
                    break;
                }
            }
            if cands.is_empty() {
                continue;
            }
            cands.sort_unstable();
            for &(is_prefixed, _, sid, cid) in &cands {
                if reader
                    .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                    .is_ok()
                {
                    let matches = if is_prefixed {
                        scratch.len() >= seq.len()
                            && scratch.len() <= max_member_len
                            && scratch.ends_with(seq.as_slice())
                    } else {
                        scratch.as_slice() == seq.as_slice()
                    };
                    if matches {
                        return Some((cid, ExactMemberAnchor::in_primary(sid, *frame)));
                    }
                }
            }
        }
        None
    }

    fn probe_exact_member_stage1(
        self,
        variants: &[(ExactMemberMatchFrame, Vec<Residue>)],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, ExactMemberAnchor)> {
        // Stage 1a: Pass-1 CentroidArena exact probe (zero DP, zero DeltaArena)
        for (frame, seq) in variants {
            if let Some((cid, sid)) = self
                .reader()
                .find_exact_centroid_seq_id(seq, candidate_seqs)
            {
                return Some((cid, ExactMemberAnchor::in_primary(sid, *frame)));
            }
        }
        // Stage 1b: Bounded compact-vault zone-pruned member probe (O(1) skip on > 512k vaults)
        for (frame, seq) in variants {
            if let Some((cid, sid)) = self
                .reader()
                .find_exact_member_in_compact_vault(seq, candidate_seqs)
            {
                return Some((cid, ExactMemberAnchor::in_primary(sid, *frame)));
            }
        }
        // Stage 1c: Zero-byte `SeqHash64` + `.p3djoin` reverse-map exact member bridge
        self.probe_exact_member_stage1c_p3d_bridge(variants, candidate_seqs)
    }

    fn probe_exact_member_stage2(
        self,
        matched: &[pvault_query::reader::search::TransitiveClusterHit],
        variants: &[(ExactMemberMatchFrame, Vec<Residue>)],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<(ClusterId, ExactMemberAnchor)> {
        if matched.is_empty() {
            return None;
        }
        let cand_cids: Vec<ClusterId> = matched
            .iter()
            .take(STAGE2_EXACT_PROBE_CLUSTER_WINDOW)
            .map(|h| h.cluster_id)
            .collect();
        for (frame, seq) in variants {
            if let Some((cid, sid)) =
                self.reader()
                    .find_exact_member_in_clusters(&cand_cids, seq, candidate_seqs)
            {
                return Some((cid, ExactMemberAnchor::in_primary(sid, *frame)));
            }
        }
        None
    }

    /// Returns `true` iff `exact_sid` is a full-coverage (`>= 90%` aligned span) member of a
    /// non-fragment cluster (`centroid_len >= 80%` of `effective_query_len`), exempting canonical
    /// exact-member anchors (e.g., `P68871` in `cluster_id = 2210412`, `centroid_len = 132`,
    /// `aligned_span = 1..=147`) from local-SW-trimming fragment rejection
    /// (`INV-W11-EXACT-MEMBER-CLUSTER-PARITY-10`).
    fn is_exact_member_canonical_cluster_exempt(
        self,
        exact_cid: ClusterId,
        exact_sid: Option<SeqId>,
        residues: &[Residue],
        mature_span: Option<ConstructSpan1>,
    ) -> bool {
        let Some(sid) = exact_sid else {
            return false;
        };
        let reader = self.reader();
        let view = reader.index_view();
        if view.cluster_id_for_seq(sid) != Some(exact_cid) {
            return false;
        }
        let Some(cmeta) = view.cluster_meta(exact_cid) else {
            return false;
        };
        let effective_query_len = mature_span
            .as_ref()
            .map_or(residues.len(), ConstructSpan1::len);
        if effective_query_len == 0
            || usize::from(cmeta.centroid_len).saturating_mul(100)
                < effective_query_len.saturating_mul(80)
        {
            return false;
        }
        let Ok((member_seq, aligned_span)) = reader.decode_sequence_and_aligned_span(sid) else {
            return false;
        };
        if member_seq.is_empty()
            || aligned_span.start_1based == 0
            || aligned_span.end_1based < aligned_span.start_1based
        {
            return false;
        }
        let aligned_len =
            usize::from(aligned_span.end_1based - aligned_span.start_1based).saturating_add(1);
        aligned_len.saturating_mul(100) >= member_seq.len().saturating_mul(90)
    }

    /// Promotes an unguarded exact-member or explicit-parent cluster `exact_cid` to `matched[0]`
    /// unless the Fragment-Centroid Guard rejects promotion (either `exact_hit` failed alignment
    /// gating or its centroid is strictly fragmented/degraded relative to `matched[0]`,
    /// `INV-SEAM-STAGE1C-BRIDGE-4`, `INV-W11-EXACT-MEMBER-CLUSTER-PARITY-10`).
    ///
    /// Returns `true` iff a fresh `Some(exact_cid)` fallback hit was inserted into `matched`.
    fn maybe_promote_exact_cluster_with_fragment_guard(
        self,
        exact_cid: ClusterId,
        exact_sid: Option<SeqId>,
        residues: &[Residue],
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    ) -> bool {
        if matched.first().is_some_and(|h| h.cluster_id == exact_cid) {
            return false;
        }
        if let Some(pos) = matched.iter().position(|h| h.cluster_id == exact_cid) {
            let mature_span = resolve_fragment_guard_mature_span(residues);
            let guarded = is_fragment_or_degraded_centroid_relative_to(
                &matched[pos],
                &matched[0],
                mature_span,
            ) && !self.is_exact_member_canonical_cluster_exempt(
                exact_cid,
                exact_sid,
                residues,
                mature_span,
            );
            if !guarded {
                let exact_hit = matched.remove(pos);
                matched.insert(0, exact_hit);
            }
            return false;
        }
        let Some(exact_hit) = self
            .reader()
            .search_audit_homologous_clusters(residues, Some(exact_cid), pass_mode, candidate_seqs)
            .into_iter()
            .next()
        else {
            return false;
        };
        let guarded = matched.first().is_some_and(|top| {
            let mature_span = resolve_fragment_guard_mature_span(residues);
            is_fragment_or_degraded_centroid_relative_to(&exact_hit, top, mature_span)
                && !self.is_exact_member_canonical_cluster_exempt(
                    exact_cid,
                    exact_sid,
                    residues,
                    mature_span,
                )
        });
        if !guarded {
            matched.insert(0, exact_hit);
            return true;
        }
        false
    }

    fn resolve_audit_db_search_space(self) -> (u64, u64) {
        let view = self.reader().index_view();
        let db_num_seqs = (view.num_clusters() as u64).max(1);
        let actual_residues = (view.centroid_arena().len() as u64).saturating_mul(8) / 5;
        (actual_residues.max(db_num_seqs), db_num_seqs)
    }

    /// Filters composition-inflated spurious cluster hits at the audit admission seam (`INV-5`),
    /// reusing a single [`CentroidProfile`] and once-per-chain `LocalSlidingWindow20` scratch buffer.
    fn filter_cbs_spurious_cluster_hits(
        self,
        residues: &[Residue],
        search_forced_cid: Option<ClusterId>,
        promote_primary_cid: Option<ClusterId>,
        exact_anchor_cid: Option<ClusterId>,
        matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    ) {
        if search_forced_cid.is_some()
            || matched.is_empty()
            || residues.len() < CBS_MIN_ALIGNED_SUB_COLS
        {
            return;
        }
        let db_space = self.resolve_audit_db_search_space();
        let full_q_len = u16::try_from(residues.len()).unwrap_or(u16::MAX);
        let mut comp_bias_scratch: Vec<i8> = Vec::with_capacity(residues.len());
        compute_local_composition_bias(residues, &mut comp_bias_scratch);
        let mut centroid_profile = CentroidProfile {
            residues: Vec::new(),
            entropy_bins: Vec::new(),
        };
        let reader = self.reader();
        matched.retain(|hit| {
            if hit.pct_id_aligned >= CBS_EXEMPT_HIGH_ID_PCT
                || promote_primary_cid == Some(hit.cluster_id)
                || exact_anchor_cid == Some(hit.cluster_id)
            {
                return true;
            }
            if reader
                .unpack_centroid_profile_into(hit.cluster_id, &mut centroid_profile)
                .is_err()
            {
                return true;
            }
            let Some(eval) = evaluate_alignment_cbs(
                residues,
                &comp_bias_scratch,
                &centroid_profile.residues,
                hit,
                full_q_len,
                db_space,
            ) else {
                return true;
            };
            classify_cbs_rejection(&eval).is_none()
        });
    }

    pub(crate) fn search_single_audit_chain_clusters(
        self,
        residues: &[Residue],
        scar_hints: ExactProbeScarHints,
        anchor: ClusterResolutionAnchor,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (
        Vec<pvault_query::reader::TransitiveClusterHit>,
        Option<ExactMemberAnchor>,
        bool,
    ) {
        let search_forced_cid = anchor.search_forced_cid();
        let promote_primary_cid = anchor.promote_primary_cid();
        let probe_variants = Self::build_exact_probe_variants(residues, scar_hints);
        let mut exact_found = self.probe_exact_member_stage1(&probe_variants, candidate_seqs);

        let (mut matched, raw_pass1_only) = self
            .reader()
            .search_audit_homologous_clusters_with_provenance(
                residues,
                search_forced_cid,
                pass_mode,
                candidate_seqs,
            );
        // Check pairwise-distinct `cluster_id`s BEFORE CBS filtering (`INV-LANE7-STAGE1-REUSE-1`)
        // so tandem-repeat clusters never leak into single-hit Pass-1 reuse.
        let mut is_pure_pass1 = raw_pass1_only
            && search_forced_cid.is_none()
            && has_pairwise_distinct_cluster_ids(&matched);
        if exact_found.is_none() {
            exact_found = self.probe_exact_member_stage2(&matched, &probe_variants, candidate_seqs);
        }

        // INV-5: Reject composition-inflated spurious homolog hits before cluster stabilization
        // and Pass-2 uncovered-flank enrichment while unconditionally exempting pinned/exact anchors.
        self.filter_cbs_spurious_cluster_hits(
            residues,
            search_forced_cid,
            promote_primary_cid,
            exact_found.map(|(cid, _)| cid),
            &mut matched,
        );

        if search_forced_cid.is_none() {
            let mut promoted_primary = false;
            if let Some(p_cid) = promote_primary_cid {
                let promote_sid = anchor.promote_primary_seq_id().or_else(|| {
                    exact_found
                        .filter(|(c, _)| *c == p_cid)
                        .map(|(_, a)| a.seq_id)
                });
                if self.maybe_promote_exact_cluster_with_fragment_guard(
                    p_cid,
                    promote_sid,
                    residues,
                    pass_mode,
                    candidate_seqs,
                    &mut matched,
                ) {
                    is_pure_pass1 = false;
                }
                promoted_primary = matched.first().is_some_and(|h| h.cluster_id == p_cid);
            }
            if !promoted_primary {
                if let Some((exact_cid, exact_anchor)) = exact_found {
                    if promote_primary_cid != Some(exact_cid)
                        && self.maybe_promote_exact_cluster_with_fragment_guard(
                            exact_cid,
                            Some(exact_anchor.seq_id),
                            residues,
                            pass_mode,
                            candidate_seqs,
                            &mut matched,
                        )
                    {
                        is_pure_pass1 = false;
                    }
                } else {
                    let before_top = matched.first().map(|h| h.cluster_id);
                    self.stabilize_shallow_cluster_with_near_exact_member(
                        residues,
                        candidate_seqs,
                        &mut matched,
                    );
                    if matched.first().map(|h| h.cluster_id) == before_top
                        && Self::should_probe_1aa_n_scar(scar_hints.n_p1_prime_scar, residues)
                    {
                        self.stabilize_shallow_cluster_with_near_exact_member(
                            &residues[1..],
                            candidate_seqs,
                            &mut matched,
                        );
                    }
                }
            }
        }

        // Total post-promotion scope classification (`INV-SEAM-STAGE1C-BRIDGE-4`):
        // `InPrimaryCluster` iff `matched[0].cluster_id == exact_cid`; otherwise
        // `CrossClusterFragmentGuarded` (covering guard rejections, `exact_hit == None`, and
        // pre-selected primary clusters uniformly).
        let exact_anchor = exact_found.map(|(exact_cid, mut anchor)| {
            anchor.scope = if matched.first().is_some_and(|h| h.cluster_id == exact_cid) {
                ExactAnchorClusterScope::InPrimaryCluster
            } else {
                ExactAnchorClusterScope::CrossClusterFragmentGuarded
            };
            anchor
        });

        if search_forced_cid.is_none()
            && self.enrich_uncovered_domain_segments_pass2(
                residues,
                pass_mode,
                candidate_seqs,
                &mut matched,
            )
        {
            is_pure_pass1 = false;
        }
        matched.truncate(512);
        (matched, exact_anchor, is_pure_pass1)
    }

    /// Bounded, tenant-isolated shallow-cluster near-exact member stabilization
    /// (`INV-PR4-TIEBAND-STAB-2`, `INV-PSSM-TENANT-FILTER-ISOLATION-6`, `RW-14`, `A9 #3`):
    /// when `exact_anchor` is absent and `matched[0]` is a shallow cluster (`member_count < 16`),
    /// checks up to `24` overlapping deeper clusters (`member_count >= 16` and `>= 4x` leader depth)
    /// for a qualifying exact-length near-exact member (`mismatches <= (L / 50).max(1)` for `L >= 25`)
    /// honoring `candidate_seqs` on every candidate including `first_seq_id`.
    ///
    /// When the exact-length pass does not promote a deeper cluster and `residues` carries a
    /// canonical recombinant expression leader (`pelB`, `IgK`, `OmpA`, `gp67`, melittin, yeast
    /// `MFα`), runs a second bounded C-terminal mature-cargo suffix pass (`member_len` in
    /// `post_leader.len()..=post_leader.len() + 50`) under the identical `24` / `256` / `32` caps
    /// so chimeric leader swaps (e.g. `pelB-TEM1` / `IgK-TEM1`) promote the full-length canonical
    /// family cluster over shallow truncated fragment clusters.
    fn stabilize_shallow_cluster_with_near_exact_member(
        self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut [pvault_query::reader::TransitiveClusterHit],
    ) {
        const MIN_NEAR_EXACT_QUERY_LEN: usize = 25;
        const MAX_LEADER_SWAP_NATIVE_PREFIX_AA: usize = 50;

        if self.run_shallow_cluster_near_exact_pass(residues, 0, candidate_seqs, matched) {
            return;
        }
        if let Some(leader_hit) =
            pvault_core::biophysics::detect_canonical_expression_leader_with_core(residues)
        {
            let post_start0 = usize::from(leader_hit.cleavage_end).min(residues.len());
            let post_leader = &residues[post_start0..];
            if post_leader.len() >= MIN_NEAR_EXACT_QUERY_LEN {
                let _ = self.run_shallow_cluster_near_exact_pass(
                    post_leader,
                    MAX_LEADER_SWAP_NATIVE_PREFIX_AA,
                    candidate_seqs,
                    matched,
                );
            }
        }
    }

    fn run_shallow_cluster_near_exact_pass(
        self,
        target_suffix: &[Residue],
        max_n_prefix_aa: usize,
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut [pvault_query::reader::TransitiveClusterHit],
    ) -> bool {
        const MIN_NEAR_EXACT_QUERY_LEN: usize = 25;
        const SHALLOW_LEADER_MAX_MEMBERS: u32 = 16;
        const MAX_DEEPER_CLUSTERS_SCANNED: usize = 24;
        const MAX_NEAR_EXACT_PREDECODE_CANDIDATES: usize = 256;
        const MAX_NEAR_EXACT_DECODE_CAP: usize = 32;

        let q_len = target_suffix.len();
        if q_len < MIN_NEAR_EXACT_QUERY_LEN
            || matched.len() < 2
            || matched[0].member_count >= SHALLOW_LEADER_MAX_MEMBERS
            || candidate_seqs.is_some_and(RoaringBitmap::is_empty)
        {
            return false;
        }
        let max_mismatches = (q_len / 50).max(1);
        let top_span = matched[0].query_span;
        let min_deeper_members =
            SHALLOW_LEADER_MAX_MEMBERS.max(matched[0].member_count.saturating_mul(4));
        let mut scratch: Vec<Residue> = Vec::with_capacity(q_len.saturating_add(max_n_prefix_aa));
        let spec = NearExactMemberSpec {
            target_suffix,
            max_n_prefix_aa,
            max_mismatches,
            candidate_seqs,
            predecode_cap: MAX_NEAR_EXACT_PREDECODE_CANDIDATES,
            decode_cap: MAX_NEAR_EXACT_DECODE_CAP,
        };

        let base_best =
            self.best_near_exact_member_in_cluster(matched[0].cluster_id, &spec, &mut scratch);
        let mut qualifying: Vec<DeeperNearExactCandidate> = Vec::new();
        for (idx, hit) in matched
            .iter()
            .enumerate()
            .take(MAX_DEEPER_CLUSTERS_SCANNED)
            .skip(1)
        {
            if hit.member_count < min_deeper_members
                || !pvault_query::reader::search::spans1_overlap(hit.query_span, top_span, 10)
            {
                continue;
            }
            let Some((exact_matches, best_tier)) =
                self.best_near_exact_member_in_cluster(hit.cluster_id, &spec, &mut scratch)
            else {
                continue;
            };
            let beats_base = match base_best {
                None => true,
                Some((base_ex, base_tier)) => {
                    exact_matches > base_ex
                        || (exact_matches.saturating_mul(200) >= base_ex.saturating_mul(199)
                            && (best_tier < base_tier
                                || hit.member_count > matched[0].member_count))
                }
            };
            if beats_base {
                qualifying.push(DeeperNearExactCandidate {
                    hit_idx: idx,
                    cluster_id: hit.cluster_id,
                    member_count: hit.member_count,
                    exact_matches,
                    best_tier,
                });
            }
        }
        if let Some(winner_idx) = select_deeper_near_exact_winner(&qualifying)
            && winner_idx > 0
        {
            matched[0..=winner_idx].rotate_right(1);
            return true;
        }
        false
    }

    fn best_near_exact_member_in_cluster(
        self,
        cid: ClusterId,
        spec: &NearExactMemberSpec<'_>,
        scratch: &mut Vec<Residue>,
    ) -> Option<(usize, ReferenceAccessionTier)> {
        let NearExactMemberSpec {
            target_suffix,
            max_n_prefix_aa,
            max_mismatches,
            candidate_seqs,
            predecode_cap,
            decode_cap,
        } = *spec;
        let reader = self.reader();
        let view = reader.index_view();
        let meta = view.cluster_meta(cid)?;
        let meta_arena = reader.metadata();
        let q_len = target_suffix.len();
        let max_member_len = q_len.saturating_add(max_n_prefix_aa);
        let min_exact = q_len.saturating_sub(max_mismatches);

        let mut candidates: Vec<(ReferenceAccessionTier, SeqId)> =
            Vec::with_capacity(predecode_cap.min(64));
        // Includes `first_seq_id` (centroid) alongside non-centroid members while enforcing `candidate_seqs`.
        for raw_id in meta.seq_id_range() {
            if let Some(bm) = candidate_seqs
                && !bm.contains(raw_id)
            {
                continue;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if view.seq_entry(sid).is_none_or(|e| {
                let mlen = usize::from(e.seq_len);
                mlen < q_len || mlen > max_member_len
            }) {
                continue;
            }
            let tier =
                ReferenceAccessionTier::classify(meta_arena.get_accession(sid).ok().as_deref());
            candidates.push((tier, sid));
            if candidates.len() >= predecode_cap {
                break;
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable();

        let mut cluster_cache = None;
        let mut best: Option<(usize, ReferenceAccessionTier)> = None;
        for (tier, sid) in candidates.into_iter().take(decode_cap) {
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                .is_err()
                || scratch.len() < q_len
                || scratch.len() > max_member_len
            {
                continue;
            }
            let cmp_slice = &scratch[scratch.len() - q_len..];
            let mut mismatches = 0usize;
            for (&a, &b) in target_suffix.iter().zip(cmp_slice.iter()) {
                if a != b {
                    mismatches += 1;
                    if mismatches > max_mismatches {
                        break;
                    }
                }
            }
            if mismatches > max_mismatches {
                continue;
            }
            let exact = q_len - mismatches;
            if exact >= min_exact
                && best.is_none_or(|(prev_ex, prev_tier)| {
                    exact > prev_ex || (exact == prev_ex && tier < prev_tier)
                })
            {
                best = Some((exact, tier));
                if exact == q_len && tier.is_reviewed_swissprot() {
                    break;
                }
            }
        }
        best
    }

    fn is_pass2_hit_cbs_rejected(
        self,
        seg: &[Residue],
        seg_comp_bias: &[i8],
        sh: &pvault_query::reader::TransitiveClusterHit,
        full_q_len: u16,
        db_space: (u64, u64),
        centroid_profile: &mut CentroidProfile,
    ) -> bool {
        sh.pct_id_aligned < CBS_EXEMPT_HIGH_ID_PCT
            && self
                .reader()
                .unpack_centroid_profile_into(sh.cluster_id, centroid_profile)
                .is_ok()
            && evaluate_alignment_cbs(
                seg,
                seg_comp_bias,
                &centroid_profile.residues,
                sh,
                full_q_len,
                db_space,
            )
            .is_some_and(|eval| classify_cbs_rejection(&eval).is_some())
    }

    fn collect_pass2_segment_hits(
        self,
        seg: (&[Residue], usize, usize),
        db_space: (u64, u64),
        pass1_cover_topologies: &[(ClusterId, structural_model::DomainTopologySpan)],
        seg_hits: Vec<pvault_query::reader::TransitiveClusterHit>,
        scratch: &mut (
            Vec<i8>,
            CentroidProfile,
            Vec<pvault_query::reader::TransitiveClusterHit>,
        ),
    ) {
        let (seg_res, seg_s0, full_len) = seg;
        let (seg_comp_bias, centroid_profile, accepted_pass2) = scratch;
        let full_q_len = u16::try_from(full_len).unwrap_or(u16::MAX);
        compute_local_composition_bias(seg_res, seg_comp_bias);
        let mut seg_kept = 0usize;
        for sh in seg_hits {
            if seg_kept >= PASS2_MAX_HITS_PER_SEGMENT {
                break;
            }
            if self.is_pass2_hit_cbs_rejected(
                seg_res,
                seg_comp_bias,
                &sh,
                full_q_len,
                db_space,
                centroid_profile,
            ) {
                continue;
            }
            let Some(rebased) = rebase_and_gate_pass2_hit(sh, seg_s0, full_len, db_space) else {
                continue;
            };
            let cand_topo = chain_eval::extract_effective_domain_topology(&rebased, full_len);
            if overlaps_pass1_cover_or_accepted(
                &rebased,
                &cand_topo,
                pass1_cover_topologies,
                accepted_pass2,
                full_len,
            ) {
                continue;
            }
            accepted_pass2.push(rebased);
            seg_kept += 1;
        }
    }

    /// Bounded iterative Pass-2 sub-segment cluster search over uncovered `>= 45 aa` globular
    /// flanks left by Pass-1 non-overlapping cover (`INV-W2A-COVER-INTERVALS-1`,
    /// `INV-W2A-PASS2-BOUNDED-2`, `INV-GIANT-PASS2-ZERO-HIT-GUARD-5`, `P0-4`): hard-capped at
    /// `<= 3` secondary flanks (`<= 2` for `2,049..=8,192 aa`, `<= 1` for `> 8,192 aa`), skipping
    /// all secondary searches on giant (`> 2,048 aa`) queries when Pass 1 returned zero
    /// significant hits, and skipping 1D low-complexity/IDR or SP/TM overhangs.
    fn enrich_uncovered_domain_segments_pass2(
        self,
        residues: &[Residue],
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    ) -> bool {
        let flank_policy = AuditPass2FlankPolicy::from_query_len(residues.len());
        if flank_policy.requires_significant_pass1_hit() && !has_significant_pass1_hit(matched) {
            return false;
        }
        let max_secondary_flanks = flank_policy.max_secondary_flanks();
        let Some(Pass1CoverUncoveredPlan {
            cover_indices,
            cover_topologies,
            uncovered_segments: initial_uncovered,
        }) = chain_eval::collect_pass1_cover_indices_and_uncovered(matched, residues.len())
        else {
            return false;
        };
        let topo_spans = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(residues),
        )
        .topology_spans;
        if initial_uncovered.iter().all(|&(s0, e0)| {
            chain_eval::is_flank_idr_or_sp_tm_overhang(residues, s0, e0, &topo_spans)
        }) {
            return false;
        }
        let db_space = self.resolve_audit_db_search_space();
        let pass1_cover_topologies: Vec<(ClusterId, structural_model::DomainTopologySpan)> =
            cover_indices
                .iter()
                .zip(cover_topologies)
                .map(|(&idx, topo)| (matched[idx].cluster_id, topo))
                .collect();
        let mut scratch = (
            Vec::new(),
            CentroidProfile {
                residues: Vec::new(),
                entropy_bins: Vec::new(),
            },
            Vec::new(),
        );
        let mut visited_flanks: Vec<(usize, usize)> = Vec::with_capacity(max_secondary_flanks);
        let mut flanks_searched = 0usize;

        while flanks_searched < max_secondary_flanks {
            let current_uncovered = if flanks_searched == 0 {
                initial_uncovered.clone()
            } else {
                let mut cover_refs: Vec<&pvault_query::reader::TransitiveClusterHit> =
                    cover_indices.iter().map(|&idx| &matched[idx]).collect();
                cover_refs.extend(scratch.2.iter());
                chain_eval::find_uncovered_domain_segments(
                    &cover_refs,
                    residues.len(),
                    45,
                    max_secondary_flanks,
                )
            };
            let Some((seg_s0, seg_e0)) = current_uncovered.into_iter().find(|&(s0, e0)| {
                !visited_flanks.contains(&(s0, e0))
                    && !chain_eval::is_flank_idr_or_sp_tm_overhang(residues, s0, e0, &topo_spans)
            }) else {
                break;
            };
            visited_flanks.push((seg_s0, seg_e0));
            flanks_searched += 1;
            let Some(seg) = residues.get(seg_s0..seg_e0) else {
                continue;
            };
            let seg_pass_mode = flank_policy.effective_segment_pass_mode(seg.len(), pass_mode);
            let seg_hits = self.reader().search_audit_homologous_clusters(
                seg,
                None,
                seg_pass_mode,
                candidate_seqs,
            );
            self.collect_pass2_segment_hits(
                (seg, seg_s0, residues.len()),
                db_space,
                &pass1_cover_topologies,
                seg_hits,
                &mut scratch,
            );
        }
        if !scratch.2.is_empty() {
            merge_pass2_domain_hits(matched, &cover_indices, scratch.2);
            return true;
        }
        false
    }

    /// INV-SEAM-5: preserve multi-copy permutation invariance by only enabling 1-aa `P1'` scar
    /// and N-terminal cloning-scar probing when ALL active copies in the equivalence class share
    /// the identical scar/stripping provenance.
    fn shared_class_scar_hints(
        active_members: &[usize],
        prepared: &[PreparedChainState],
    ) -> ExactProbeScarHints {
        let first_scar = active_members
            .first()
            .and_then(|&m| prepared[m].as_full_protein())
            .map_or(pvault_core::biophysics::NProteaseP1PrimeScar::None, |v| {
                v.n_p1_prime_scar
            });
        let n_p1_prime_scar = if first_scar.is_present()
            && active_members.iter().all(|&m| {
                prepared[m]
                    .as_full_protein()
                    .is_some_and(|v| v.n_p1_prime_scar == first_scar)
            }) {
            first_scar
        } else {
            pvault_core::biophysics::NProteaseP1PrimeScar::None
        };
        let n_term_cassette_stripped = !active_members.is_empty()
            && active_members.iter().all(|&m| {
                prepared[m]
                    .as_full_protein()
                    .is_some_and(|v| v.cassette_strip_kind.stripped_n_term())
            });
        ExactProbeScarHints {
            n_p1_prime_scar,
            n_term_cassette_stripped,
        }
    }

    pub(crate) fn search_audit_chain_clusters_prepared(
        self,
        prepared: &[PreparedChainState],
        resolved_parents: &[Option<ResolvedParentChain>],
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainAuditSearchOutcome> {
        let n = prepared.len();
        let is_monomer = n == 1;
        for state in prepared {
            if !state.is_valid_protein() {
                continue;
            }
            let cargo_chain = state.cargo_chain();
            if cargo_chain.residues.is_empty() {
                anyhow::bail!("Query sequence cannot be empty");
            }
            if cargo_chain.residues.len() > MAX_AUDIT_RESIDUES {
                anyhow::bail!(
                    "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                    cargo_chain.residues.len()
                );
            }
        }

        let cargo_partition =
            SubunitEquivalencePartition::from_prepared_chains(prepared).cargo_core_classes;
        let mut hit_slots: Vec<Vec<pvault_query::reader::TransitiveClusterHit>> =
            vec![Vec::new(); n];
        let mut exact_member_anchors: Vec<Option<ExactMemberAnchor>> = vec![None; n];
        let mut pass1_reuse_provenance: Vec<Stage1Pass1ReuseProvenance> =
            vec![Stage1Pass1ReuseProvenance::Ineligible; n];

        for class in cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&idx| prepared[idx].is_full_protein())
                .collect();
            if active_members.is_empty() {
                continue;
            }
            let is_multi_copy = class.is_multi_copy();
            let class_scar_hints = Self::shared_class_scar_hints(&active_members, prepared);
            // RW-13: search once per exact distinct `cargo_chain.residues` sub-group so 1-aa
            // `Met1`-delta members never drop hits during `rebase_cargo_hits_to_eval_frame`.
            let exact_subgroups = group_indices_by_exact_residues(&active_members, |idx| {
                prepared[idx].cargo_chain().residues.as_slice()
            });
            for (sub_rep_idx, sub_members) in exact_subgroups {
                let rep_cargo = prepared[sub_rep_idx].cargo_chain();
                let anchor = if is_multi_copy {
                    ClusterResolutionAnchor::Unanchored
                } else {
                    self.resolve_chain_anchor(&ChainAnchorInput {
                        idx: sub_rep_idx,
                        is_monomer,
                        chain: rep_cargo,
                        explicit_parent: resolved_parents.get(sub_rep_idx).and_then(Option::as_ref),
                        cluster_pin,
                        seeded_unique_member_sid,
                        candidate_seqs,
                    })
                };
                let (raw_hits, raw_anchor, raw_pure_pass1) = self
                    .search_single_audit_chain_clusters(
                        &rep_cargo.residues,
                        class_scar_hints,
                        anchor,
                        pass_mode,
                        candidate_seqs,
                    );
                for &m in &sub_members {
                    let Some(valid) = prepared[m].as_valid_chain() else {
                        continue;
                    };
                    hit_slots[m] = rebase_cargo_hits_to_eval_frame(
                        &raw_hits,
                        valid.cargo_offset_in_eval,
                        valid.eval_chain.residues.len(),
                    );
                    if raw_pure_pass1
                        && !cluster_pin.is_pinned()
                        && valid.cargo_offset_in_eval == 0
                        && valid.eval_chain.residues.len() == rep_cargo.residues.len()
                    {
                        pass1_reuse_provenance[m] = Stage1Pass1ReuseProvenance::PureFullQueryPass1;
                    }
                    exact_member_anchors[m] = raw_anchor.map(|a| ExactMemberAnchor {
                        seq_id: a.seq_id,
                        match_frame: valid
                            .cassette_strip_kind
                            .compose_exact_match_frame(a.match_frame),
                        scope: a.scope,
                    });
                }
            }
        }

        let mut clusters = ChainClusterHitCsr::with_chain_capacity(n);
        for hits in hit_slots {
            clusters.push_chain_hits(hits);
        }
        Ok(ChainAuditSearchOutcome {
            clusters,
            exact_member_anchors,
            pass1_reuse_provenance,
        })
    }

    fn resolve_explicit_parent_anchor(
        self,
        parent: &ResolvedParentChain,
        chain_residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Option<ClusterResolutionAnchor> {
        if !crate::linkers_orthologs::are_sequences_homologous_blosum62(
            &parent.residues,
            chain_residues,
        ) {
            return None;
        }
        if let ResolvedParentSource::VaultSequence {
            seq_id,
            cluster_id: Some(cid),
            ..
        } = parent.source
        {
            return Some(ClusterResolutionAnchor::ExplicitParentMember {
                cluster_id: cid,
                seq_id: Some(seq_id),
            });
        }
        let variants = [(
            ExactMemberMatchFrame::FullLengthVerbatim,
            parent.residues.clone(),
        )];
        let (cid, anchor) = self.probe_exact_member_stage1(&variants, candidate_seqs)?;
        Some(ClusterResolutionAnchor::ExplicitParentMember {
            cluster_id: cid,
            seq_id: Some(anchor.seq_id),
        })
    }

    fn resolve_chain_anchor(self, inp: &ChainAnchorInput<'_>) -> ClusterResolutionAnchor {
        match inp.cluster_pin.for_chain(inp.idx, inp.is_monomer) {
            ClusterPin::UserExplicit(cid) => return ClusterResolutionAnchor::UserExplicitPin(cid),
            ClusterPin::AutoSeededForSuite(cid) => {
                return ClusterResolutionAnchor::SuiteAutoSeed(cid);
            }
            ClusterPin::None => {}
        }
        if let Some(parent) = inp.explicit_parent
            && let Some(parent_anchor) =
                self.resolve_explicit_parent_anchor(parent, &inp.chain.residues, inp.candidate_seqs)
        {
            return parent_anchor;
        }
        if inp.idx == 0
            && inp.is_monomer
            && let Some(sid) = inp.seeded_unique_member_sid
            && let Some(cid) = self.reader().index_view().cluster_id_for_seq(sid)
        {
            return ClusterResolutionAnchor::UniqueWhereSeed(cid);
        }
        if let Some(sid) =
            lookup_header_accession_seq_id(self.reader().metadata(), &inp.chain.header)
            && self.is_header_sid_homologous_to_construct(sid, &inp.chain.residues, None)
            && let Some(cid) = self.reader().index_view().cluster_id_for_seq(sid)
        {
            return ClusterResolutionAnchor::HomologousHeaderSeed(cid);
        }
        ClusterResolutionAnchor::Unanchored
    }
}

struct ChainAnchorInput<'a> {
    idx: usize,
    is_monomer: bool,
    chain: &'a ParsedFastaChain,
    explicit_parent: Option<&'a ResolvedParentChain>,
    cluster_pin: ClusterPin,
    seeded_unique_member_sid: Option<SeqId>,
    candidate_seqs: Option<&'a RoaringBitmap>,
}

#[cfg(test)]
#[path = "search_seed_tests.rs"]
mod tests;
