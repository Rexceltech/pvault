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
use crate::chain_eval::frames::{PreparedChain, normalize_sequence_for_batch_seeding};
use crate::chain_eval::{self, ChainAuditExecutionMode};
use crate::dto::{ConstructAuditQuery, ConstructAuditReportDto, ResolvedParentChain};
use crate::fasta_input::finalize_empty_audit_report;
use crate::sibling_assembly::{SequenceEquivalencePartition, SubunitEquivalencePartition};
use crate::structural_model;
use crate::{MAX_AUDIT_RESIDUES, TolerantParsedChains};
use pvault_core::biophysics::MIN_MATURE_CORE_LEN;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    ClusterId, ConstructSpan1, ReferenceAccessionTier, Residue, SeqHash64, SeqId,
};
use pvault_query::colabfold::{ParsedFastaChain, lookup_header_accession_seq_id};
use pvault_query::reader::{VaultLookupExt, VaultSearchExt};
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
const FRAGMENT_GUARD_ID_LOSS_PP: u8 = 15;
const FRAGMENT_GUARD_EXACT_MIN_COV: u8 = 80;
const FRAGMENT_GUARD_SYNCMER_INTACT_COV: u8 = 85;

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
/// $S'$ (`Karlin & Altschul 1990`; `Altschul et al. 1997`), preserving `1D-12`
/// $\lambda_{\text{PSSM}}/\lambda_{\text{B62}}$ calibration for Pass-2/Pass-3 PSSM hits while
/// adjusting the edge-corrected search space $m_{\text{eff}}(m_{\text{full}}, n)\cdot
/// N_{\text{db,eff}}(m_{\text{full}}, n)$ to full construct length.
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
    let params = pvault_core::search::KarlinAltschulParams::BLOSUM62_GAPPED;
    let m = f64::from(full_query_len.max(1));
    let n = f64::from(target_len.max(1));
    #[expect(
        clippy::cast_precision_loss,
        reason = "db_total_residues and db_num_seqs are continuous Karlin-Altschul search space sizes matching pvault_core::search::stats"
    )]
    let (n_db, n_seqs_raw) = (
        (db_total_residues as f64).max(n),
        if db_num_seqs == 0 {
            (db_total_residues as f64).max(n) / n.max(1.0)
        } else {
            db_num_seqs as f64
        },
    );
    let max_edge = (m - 1.0).min(n - 1.0).max(0.0);
    let edge_l = ((params.k * m * n).ln() / params.h).clamp(0.0, max_edge);
    let m_eff = (m - edge_l).max(1.0);
    let n_seqs = n_seqs_raw.min(n_db / n.max(1.0)).max(1.0);
    let n_db_eff = (n_db - n_seqs * edge_l).max(1.0);
    (m_eff * n_db_eff * (-f64::from(bit_score)).exp2()).clamp(0.0, 1.0e300)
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

pub(crate) struct ChainAuditSearchOutcome {
    pub(crate) clusters: ChainClusterHitCsr,
    pub(crate) exact_member_anchors: Vec<Option<ExactMemberAnchor>>,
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
    cluster_pin: &mut ClusterPin,
    seeded_from_parent: &mut bool,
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
        if !cluster_pin.is_pinned()
            && let Some(cid) = p0.cluster_id()
        {
            *cluster_pin = ClusterPin::AutoSeededForSuite(cid);
        }
        parsed.issues.clear();
        parsed.chains.push(ParsedFastaChain {
            chain_id: 0,
            header: p0.label.clone(),
            raw_header: p0.label.clone(),
            residues: p0.residues.clone(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        });
        *seeded_from_parent = true;
        return Ok(true);
    }
    if !cluster_pin.is_pinned() && !has_candidate_seqs {
        anyhow::bail!(
            "parent requires a construct sequence/FASTA, construct_seqs batch, scan_mutagenesis_span, or cluster_id/family target"
        );
    }
    Ok(false)
}

/// Returns `true` iff `exact_hit`'s cluster centroid is strictly fragmented or severely degraded
/// relative to `syncmer_top` (`INV-SEAM-STAGE1C-BRIDGE-4`).
///
/// Harmonizes with `RW-14` (`INV-PR4-TIEBAND-STAB-2`): never blocks promoting a deep evolutionary
/// exact-member cluster (`member_count >= 16` and `>= 4x` leader depth) over a shallow
/// (`member_count < 16`) Syncmer leader so WT and 1-aa mutants converge onto the same deep cluster.
#[inline]
#[must_use]
pub(crate) fn is_fragment_or_degraded_centroid_relative_to(
    exact_hit: &pvault_query::reader::TransitiveClusterHit,
    syncmer_top: &pvault_query::reader::TransitiveClusterHit,
) -> bool {
    const SHALLOW_LEADER_MAX_MEMBERS: u32 = 16;
    if syncmer_top.member_count < SHALLOW_LEADER_MAX_MEMBERS
        && exact_hit.member_count
            >= SHALLOW_LEADER_MAX_MEMBERS.max(syncmer_top.member_count.saturating_mul(4))
    {
        return false;
    }
    exact_hit
        .cov_query
        .saturating_add(FRAGMENT_GUARD_COV_LOSS_PP)
        < syncmer_top.cov_query
        || exact_hit
            .pct_id_to_query
            .saturating_add(FRAGMENT_GUARD_ID_LOSS_PP)
            < syncmer_top.pct_id_to_query
        || (exact_hit.cov_query < FRAGMENT_GUARD_EXACT_MIN_COV
            && syncmer_top.cov_query >= FRAGMENT_GUARD_SYNCMER_INTACT_COV)
}

pub(crate) fn group_members_by_exact_cargo(
    active_members: &[usize],
    cargo_chains: &[ParsedFastaChain],
) -> Vec<(usize, Vec<usize>)> {
    let mut exact_subgroups: Vec<(usize, Vec<usize>)> = Vec::new();
    for &m in active_members {
        let seq = cargo_chains[m].residues.as_slice();
        if let Some((_, members)) = exact_subgroups
            .iter_mut()
            .find(|(rep, _)| cargo_chains[*rep].residues.as_slice() == seq)
        {
            members.push(m);
        } else {
            exact_subgroups.push((m, vec![m]));
        }
    }
    exact_subgroups
}

/// Shifts every `cargo_chain`-frame [`pvault_query::reader::TransitiveClusterHit`]'s `query_span`
/// and `query_to_centroid.start_pos` by `+cargo_offset_in_eval` into `eval_chain` coordinates
/// (`INV-W4C-CARGO-NORM-1`).
pub(crate) fn rebase_cargo_hits_to_eval_frame(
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
                let hits = self.reader().search_audit_homologous_clusters(
                    norm_res,
                    None,
                    pass_mode,
                    query.candidate_seqs,
                );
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

    pub(crate) fn seed_or_bail_on_empty_chains(
        self,
        spec: EmptyChainSeedSpec<'_>,
        cluster_pin: &mut ClusterPin,
        seeded_unique_member_sid: &mut Option<SeqId>,
        seeded_from_parent: &mut bool,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<Option<ConstructAuditReportDto>> {
        let query = spec.query;
        if !parsed.chains.is_empty() {
            return Ok(None);
        }
        let has_suite_req = query.batch_construct_seqs.is_some() || query.dms_span.is_some();
        if !spec.raw_is_empty {
            if has_suite_req {
                anyhow::bail!(
                    "construct_seq/fasta_query must contain at least one canonical amino acid"
                );
            }
            return Ok(Some(finalize_empty_audit_report(
                query.policy(),
                std::mem::take(&mut parsed.issues),
            )));
        }

        if !spec.raw_parents.is_empty()
            && seed_empty_chains_from_parent(
                spec.raw_parents,
                has_suite_req,
                query.candidate_seqs.is_some(),
                cluster_pin,
                seeded_from_parent,
                parsed,
            )?
        {
            return Ok(None);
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
            parsed.issues.clear();
            parsed.chains.push(ParsedFastaChain {
                chain_id: 0,
                header: rep.label.clone(),
                raw_header: rep.label.clone(),
                residues: rep.residues.clone(),
                termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            });
            return Ok(None);
        }

        if spec.sampled_batch_candidates.is_empty()
            && let Some(cand_bm) = query.candidate_seqs
            && let Some(done) = self.try_seed_from_candidate_bitmap(
                cand_bm,
                cluster_pin,
                seeded_unique_member_sid,
                parsed,
            )?
            && done
        {
            return Ok(None);
        }

        if let Some(cid) = cluster_pin.cluster_id() {
            let profile = self.reader().unpack_centroid_profile(cid)?;
            if !profile.residues.is_empty() {
                parsed.issues.clear();
                let centroid_hdr = format!("cluster_{}_centroid", cid.get());
                let termini = self.reader().cluster_centroid_termini(cid);
                parsed.chains.push(ParsedFastaChain {
                    chain_id: 0,
                    header: centroid_hdr.clone(),
                    raw_header: centroid_hdr,
                    residues: profile.residues,
                    termini,
                });
                return Ok(None);
            }
        }

        if has_suite_req {
            anyhow::bail!(
                "scan_mutagenesis_span / construct_seqs requires a resolved cluster_id/family or homologous construct sequence"
            );
        }
        Ok(Some(finalize_empty_audit_report(
            query.policy(),
            std::mem::take(&mut parsed.issues),
        )))
    }

    fn try_seed_from_candidate_bitmap(
        self,
        cand_bm: &RoaringBitmap,
        cluster_pin: &mut ClusterPin,
        seeded_unique_member_sid: &mut Option<SeqId>,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<Option<bool>> {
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
            parsed.issues.clear();
            parsed.chains.push(ParsedFastaChain {
                chain_id: 0,
                header: acc,
                raw_header,
                residues,
                termini,
            });
            *seeded_unique_member_sid = Some(sid);
            return Ok(Some(true));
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
            return Ok(Some(false));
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
        Ok(Some(false))
    }

    pub(crate) fn build_exact_probe_variants(
        residues: &[Residue],
        blocked_n_p1_prime_scar: bool,
    ) -> Vec<(ExactMemberMatchFrame, Vec<Residue>)> {
        let mut variants: Vec<(ExactMemberMatchFrame, Vec<Residue>)> = Vec::with_capacity(6);
        variants.push((ExactMemberMatchFrame::FullLengthVerbatim, residues.to_vec()));
        if residues.contains(&Residue::U) {
            let ux: Vec<Residue> = residues
                .iter()
                .map(|&r| if r == Residue::U { Residue::X } else { r })
                .collect();
            variants.push((ExactMemberMatchFrame::FullLengthVerbatim, ux));
        }
        // P0-1: When `search_cargo_bounds()` stripped a blocked N-terminal protease motif (e.g.,
        // `MGSSHHHHHHENLYFQ`) leaving a single `P1' == Pro` scar immediately before initiator `M`,
        // probe skipping that leading `P` scar so exact-member lookup resolves WT cargo (e.g.,
        // `P0A910` OmpA) directly onto its canonical cluster without misclassifying native `PM...`.
        if blocked_n_p1_prime_scar
            && residues.len() > MIN_MATURE_CORE_LEN
            && residues[0] == Residue::P
            && residues[1] == Residue::M
        {
            let scar_stripped = &residues[1..];
            variants.push((
                ExactMemberMatchFrame::NTermCassetteShifted,
                scar_stripped.to_vec(),
            ));
            if scar_stripped.contains(&Residue::U) {
                let ux: Vec<Residue> = scar_stripped
                    .iter()
                    .map(|&r| if r == Residue::U { Residue::X } else { r })
                    .collect();
                variants.push((ExactMemberMatchFrame::NTermCassetteShifted, ux));
            }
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
            variants.push((frame, core_slice.to_vec()));
            if core_slice.contains(&Residue::U) {
                let core_ux: Vec<Residue> = core_slice
                    .iter()
                    .map(|&r| if r == Residue::U { Residue::X } else { r })
                    .collect();
                variants.push((frame, core_ux));
            }
            if bounds.blocked_n_p1_prime_scar
                && core_slice.len() > MIN_MATURE_CORE_LEN
                && core_slice[0] == Residue::P
                && core_slice[1] == Residue::M
            {
                variants.push((
                    ExactMemberMatchFrame::NTermCassetteShifted,
                    core_slice[1..].to_vec(),
                ));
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
        let (Some(p3d), Some(join_idx)) = (self.structure_vault(), self.p3d_join_bitmaps()) else {
            return None;
        };
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let universe = self.universe_mask();
        let mut scratch: Vec<Residue> = Vec::new();
        let mut cluster_cache = None;
        let mut cands: Vec<(ReferenceAccessionTier, SeqId, ClusterId)> =
            Vec::with_capacity(MAX_STAGE1C_UNIQUE_SIDS);

        for (frame, seq) in variants {
            if seq.is_empty() {
                continue;
            }
            cands.clear();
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
                if view
                    .seq_entry(sid)
                    .is_none_or(|e| usize::from(e.seq_len) != seq.len())
                {
                    continue;
                }
                if cands.iter().any(|&(_, prev_sid, _)| prev_sid == sid) {
                    continue;
                }
                let Some(cid) = view.cluster_id_for_seq(sid) else {
                    continue;
                };
                let tier =
                    ReferenceAccessionTier::classify(meta.get_accession(sid).ok().as_deref());
                cands.push((tier, sid, cid));
                if cands.len() >= MAX_STAGE1C_UNIQUE_SIDS {
                    break;
                }
            }
            if cands.is_empty() {
                continue;
            }
            cands.sort_unstable();
            for &(_, sid, cid) in &cands {
                if reader
                    .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                    .is_ok()
                    && scratch.as_slice() == seq.as_slice()
                {
                    return Some((
                        cid,
                        ExactMemberAnchor {
                            seq_id: sid,
                            match_frame: *frame,
                            scope: ExactAnchorClusterScope::InPrimaryCluster,
                        },
                    ));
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
                return Some((
                    cid,
                    ExactMemberAnchor {
                        seq_id: sid,
                        match_frame: *frame,
                        scope: ExactAnchorClusterScope::InPrimaryCluster,
                    },
                ));
            }
        }
        // Stage 1b: Bounded compact-vault zone-pruned member probe (O(1) skip on > 512k vaults)
        for (frame, seq) in variants {
            if let Some((cid, sid)) = self
                .reader()
                .find_exact_member_in_compact_vault(seq, candidate_seqs)
            {
                return Some((
                    cid,
                    ExactMemberAnchor {
                        seq_id: sid,
                        match_frame: *frame,
                        scope: ExactAnchorClusterScope::InPrimaryCluster,
                    },
                ));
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
                return Some((
                    cid,
                    ExactMemberAnchor {
                        seq_id: sid,
                        match_frame: *frame,
                        scope: ExactAnchorClusterScope::InPrimaryCluster,
                    },
                ));
            }
        }
        None
    }

    /// Promotes an unguarded exact-member cluster `exact_cid` to `matched[0]` unless the
    /// Fragment-Centroid Guard rejects promotion (either `exact_hit` failed alignment gating or
    /// its centroid is strictly fragmented/degraded relative to `matched[0]`,
    /// `INV-SEAM-STAGE1C-BRIDGE-4`).
    fn maybe_promote_exact_cluster_with_fragment_guard(
        self,
        exact_cid: ClusterId,
        residues: &[Residue],
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut Vec<pvault_query::reader::TransitiveClusterHit>,
    ) {
        if matched.first().is_some_and(|h| h.cluster_id == exact_cid) {
            return;
        }
        if let Some(pos) = matched.iter().position(|h| h.cluster_id == exact_cid) {
            if !is_fragment_or_degraded_centroid_relative_to(&matched[pos], &matched[0]) {
                let exact_hit = matched.remove(pos);
                matched.insert(0, exact_hit);
            }
            return;
        }
        let Some(exact_hit) = self
            .reader()
            .search_audit_homologous_clusters(residues, Some(exact_cid), pass_mode, candidate_seqs)
            .into_iter()
            .next()
        else {
            return;
        };
        let guarded = matched
            .first()
            .is_some_and(|top| is_fragment_or_degraded_centroid_relative_to(&exact_hit, top));
        if !guarded {
            matched.insert(0, exact_hit);
        }
    }

    pub(crate) fn search_single_audit_chain_clusters(
        self,
        residues: &[Residue],
        blocked_n_p1_prime_scar: bool,
        search_forced_cid: Option<ClusterId>,
        promote_primary_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (
        Vec<pvault_query::reader::TransitiveClusterHit>,
        Option<ExactMemberAnchor>,
    ) {
        let probe_variants = Self::build_exact_probe_variants(residues, blocked_n_p1_prime_scar);
        let mut exact_found = self.probe_exact_member_stage1(&probe_variants, candidate_seqs);

        let mut matched = self.reader().search_audit_homologous_clusters(
            residues,
            search_forced_cid,
            pass_mode,
            candidate_seqs,
        );
        if exact_found.is_none() {
            exact_found = self.probe_exact_member_stage2(&matched, &probe_variants, candidate_seqs);
        }

        if let Some(p_cid) = promote_primary_cid {
            if let Some(pos) = matched.iter().position(|h| h.cluster_id == p_cid) {
                if pos > 0 {
                    let promoted = matched.remove(pos);
                    matched.insert(0, promoted);
                }
            } else if let Some(promoted) = self
                .reader()
                .search_audit_homologous_clusters(residues, Some(p_cid), pass_mode, candidate_seqs)
                .into_iter()
                .next()
            {
                matched.insert(0, promoted);
            }
        } else if search_forced_cid.is_none() {
            if let Some((exact_cid, _)) = exact_found {
                self.maybe_promote_exact_cluster_with_fragment_guard(
                    exact_cid,
                    residues,
                    pass_mode,
                    candidate_seqs,
                    &mut matched,
                );
            } else {
                self.stabilize_shallow_cluster_with_near_exact_member(
                    residues,
                    candidate_seqs,
                    &mut matched,
                );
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

        if search_forced_cid.is_none() {
            self.enrich_uncovered_domain_segments_pass2(
                residues,
                pass_mode,
                candidate_seqs,
                &mut matched,
            );
        }
        matched.truncate(512);
        (matched, exact_anchor)
    }

    /// Bounded, tenant-isolated shallow-cluster near-exact member stabilization
    /// (`INV-PR4-TIEBAND-STAB-2`, `INV-PSSM-TENANT-FILTER-ISOLATION-6`, `RW-14`):
    /// when `exact_anchor` is absent and `matched[0]` is a shallow cluster (`member_count < 16`),
    /// checks up to `24` overlapping deeper clusters (`member_count >= 16` and `>= 4x` leader depth)
    /// for a qualifying exact-length near-exact member (`mismatches <= (L / 50).max(1)` for `L >= 25`)
    /// honoring `candidate_seqs` on every candidate including `first_seq_id`.
    fn stabilize_shallow_cluster_with_near_exact_member(
        self,
        residues: &[Residue],
        candidate_seqs: Option<&RoaringBitmap>,
        matched: &mut [pvault_query::reader::TransitiveClusterHit],
    ) {
        const MIN_NEAR_EXACT_QUERY_LEN: usize = 25;
        const SHALLOW_LEADER_MAX_MEMBERS: u32 = 16;
        const MAX_DEEPER_CLUSTERS_SCANNED: usize = 24;
        const MAX_NEAR_EXACT_PREDECODE_CANDIDATES: usize = 256;
        const MAX_NEAR_EXACT_DECODE_CAP: usize = 32;

        let q_len = residues.len();
        if q_len < MIN_NEAR_EXACT_QUERY_LEN
            || matched.len() < 2
            || matched[0].member_count >= SHALLOW_LEADER_MAX_MEMBERS
            || candidate_seqs.is_some_and(RoaringBitmap::is_empty)
        {
            return;
        }
        let max_mismatches = (q_len / 50).max(1);
        let top_span = matched[0].query_span;
        let min_deeper_members =
            SHALLOW_LEADER_MAX_MEMBERS.max(matched[0].member_count.saturating_mul(4));
        let mut scratch: Vec<Residue> = Vec::with_capacity(q_len);
        let caps = (
            MAX_NEAR_EXACT_PREDECODE_CANDIDATES,
            MAX_NEAR_EXACT_DECODE_CAP,
        );

        let base_best = self.best_near_exact_member_in_cluster(
            matched[0].cluster_id,
            residues,
            max_mismatches,
            candidate_seqs,
            caps,
            &mut scratch,
        );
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
            let Some((exact_matches, best_tier)) = self.best_near_exact_member_in_cluster(
                hit.cluster_id,
                residues,
                max_mismatches,
                candidate_seqs,
                caps,
                &mut scratch,
            ) else {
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
        }
    }

    fn best_near_exact_member_in_cluster(
        self,
        cid: ClusterId,
        residues: &[Residue],
        max_mismatches: usize,
        candidate_seqs: Option<&RoaringBitmap>,
        caps: (usize, usize),
        scratch: &mut Vec<Residue>,
    ) -> Option<(usize, ReferenceAccessionTier)> {
        let (predecode_cap, decode_cap) = caps;
        let reader = self.reader();
        let view = reader.index_view();
        let meta = view.cluster_meta(cid)?;
        let meta_arena = reader.metadata();
        let q_len = residues.len();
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
            if view
                .seq_entry(sid)
                .is_none_or(|e| usize::from(e.seq_len) != q_len)
            {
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
                || scratch.len() != q_len
            {
                continue;
            }
            let mut mismatches = 0usize;
            for (&a, &b) in residues.iter().zip(scratch.iter()) {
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
    ) {
        let flank_policy = AuditPass2FlankPolicy::from_query_len(residues.len());
        if flank_policy.requires_significant_pass1_hit() && !has_significant_pass1_hit(matched) {
            return;
        }
        let max_secondary_flanks = flank_policy.max_secondary_flanks();
        let Some(Pass1CoverUncoveredPlan {
            cover_indices,
            cover_topologies,
            uncovered_segments: initial_uncovered,
        }) = Self::pass1_cover_indices_and_uncovered_segments(matched, residues.len())
        else {
            return;
        };
        let topo_spans = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(residues),
        )
        .topology_spans;
        if initial_uncovered.iter().all(|&(s0, e0)| {
            chain_eval::is_flank_idr_or_sp_tm_overhang(residues, s0, e0, &topo_spans)
        }) {
            return;
        }
        let view = self.reader().index_view();
        let db_num_seqs = (view.num_clusters() as u64).max(1);
        let actual_residues = (view.centroid_arena().len() as u64).saturating_mul(8) / 5;
        let db_space = (actual_residues.max(db_num_seqs), db_num_seqs);

        let pass1_cover_topologies: Vec<(ClusterId, structural_model::DomainTopologySpan)> =
            cover_indices
                .iter()
                .zip(cover_topologies)
                .map(|(&idx, topo)| (matched[idx].cluster_id, topo))
                .collect();
        let mut accepted_pass2: Vec<pvault_query::reader::TransitiveClusterHit> = Vec::new();
        let mut visited_flanks: Vec<(usize, usize)> = Vec::with_capacity(max_secondary_flanks);
        let mut flanks_searched = 0usize;

        while flanks_searched < max_secondary_flanks {
            let current_uncovered = if flanks_searched == 0 {
                initial_uncovered.clone()
            } else {
                let mut cover_refs: Vec<&pvault_query::reader::TransitiveClusterHit> =
                    cover_indices.iter().map(|&idx| &matched[idx]).collect();
                cover_refs.extend(accepted_pass2.iter());
                Self::find_uncovered_domain_segments_from_cover(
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
            let mut seg_kept = 0usize;
            for sh in seg_hits {
                if seg_kept >= PASS2_MAX_HITS_PER_SEGMENT {
                    break;
                }
                let Some(rebased) = rebase_and_gate_pass2_hit(sh, seg_s0, residues.len(), db_space)
                else {
                    continue;
                };
                let cand_topo =
                    chain_eval::extract_effective_domain_topology(&rebased, residues.len());
                if overlaps_pass1_cover_or_accepted(
                    &rebased,
                    &cand_topo,
                    &pass1_cover_topologies,
                    &accepted_pass2,
                    residues.len(),
                ) {
                    continue;
                }
                accepted_pass2.push(rebased);
                seg_kept += 1;
            }
        }
        if !accepted_pass2.is_empty() {
            merge_pass2_domain_hits(matched, &cover_indices, accepted_pass2);
        }
    }

    pub(crate) fn search_audit_chain_clusters_prepared(
        self,
        prepared: &[PreparedChain],
        cargo_chains: &[ParsedFastaChain],
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainAuditSearchOutcome> {
        let n = prepared.len();
        let is_monomer = n == 1;
        for cargo_chain in cargo_chains {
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

        for class in cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&idx| prepared[idx].execution_mode == ChainAuditExecutionMode::FullProtein)
                .collect();
            if active_members.is_empty() {
                continue;
            }
            let is_multi_copy = class.is_multi_copy();
            // INV-SEAM-5: preserve multi-copy permutation invariance by only enabling blocked
            // P1'==Pro scar probing when ALL active copies in the equivalence class carry that scar.
            let all_blocked_scar = active_members
                .iter()
                .all(|&m| prepared[m].blocked_n_p1_prime_scar);
            // RW-13: search once per exact distinct `cargo_chain.residues` sub-group so 1-aa
            // `Met1`-delta members never drop hits during `rebase_cargo_hits_to_eval_frame`.
            let exact_subgroups = group_members_by_exact_cargo(&active_members, cargo_chains);
            for (sub_rep_idx, sub_members) in exact_subgroups {
                let (search_forced_cid, promote_primary_cid) = if is_multi_copy {
                    (None, None)
                } else {
                    self.resolve_chain_search_key(
                        sub_rep_idx,
                        is_monomer,
                        &cargo_chains[sub_rep_idx],
                        cluster_pin,
                        seeded_unique_member_sid,
                    )
                };
                let (raw_hits, raw_anchor) = self.search_single_audit_chain_clusters(
                    &cargo_chains[sub_rep_idx].residues,
                    all_blocked_scar,
                    search_forced_cid,
                    promote_primary_cid,
                    pass_mode,
                    candidate_seqs,
                );
                for &m in &sub_members {
                    let prep = &prepared[m];
                    hit_slots[m] = rebase_cargo_hits_to_eval_frame(
                        &raw_hits,
                        prep.cargo_offset_in_eval,
                        prep.eval_chain.residues.len(),
                    );
                    exact_member_anchors[m] = raw_anchor.map(|a| ExactMemberAnchor {
                        seq_id: a.seq_id,
                        match_frame: prep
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
        })
    }

    fn resolve_chain_search_key(
        self,
        idx: usize,
        is_monomer: bool,
        chain: &ParsedFastaChain,
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
    ) -> (Option<ClusterId>, Option<ClusterId>) {
        let is_unanchored_unique_seed = idx == 0
            && is_monomer
            && !cluster_pin.is_pinned()
            && seeded_unique_member_sid.is_some();
        let pinned_cid = cluster_pin.for_chain(idx, is_monomer).cluster_id();
        let mut header_cid = pinned_cid;
        if header_cid.is_none()
            && !is_unanchored_unique_seed
            && let Some(sid) =
                lookup_header_accession_seq_id(self.reader().metadata(), &chain.header)
            && self.is_header_sid_homologous_to_construct(sid, &chain.residues, None)
        {
            header_cid = self.reader().index_view().cluster_id_for_seq(sid);
        }
        // P0-4: Only suppress Pass-2 uncovered-flank search on a pinned cluster, never when a
        // single-domain FASTA header happened to match one domain of a chimera (`GFP-(GGGGS)3-T4L`).
        // Promote `header_cid` via `promote_primary_cid` instead.
        let search_forced_cid = pinned_cid;
        let promote_primary_cid = if is_unanchored_unique_seed {
            seeded_unique_member_sid
                .and_then(|sid| self.reader().index_view().cluster_id_for_seq(sid))
        } else if pinned_cid.is_none() {
            header_cid
        } else {
            None
        };
        (search_forced_cid, promote_primary_cid)
    }

    pub(crate) fn search_audit_chain_clusters(
        self,
        parsed_chains: &[ParsedFastaChain],
        chain_modes: &[ChainAuditExecutionMode],
        cluster_pin: ClusterPin,
        seeded_unique_member_sid: Option<SeqId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainAuditSearchOutcome> {
        let mut clusters = ChainClusterHitCsr::with_chain_capacity(parsed_chains.len());
        let mut exact_member_anchors: Vec<Option<ExactMemberAnchor>> =
            Vec::with_capacity(parsed_chains.len());
        let partition = SequenceEquivalencePartition::from_parsed_chains(parsed_chains);
        let mut chain_search_keys: Vec<(Option<ClusterId>, Option<ClusterId>)> =
            Vec::with_capacity(parsed_chains.len());
        let is_monomer = parsed_chains.len() == 1;
        for (idx, chain) in parsed_chains.iter().enumerate() {
            if chain.residues.is_empty() {
                anyhow::bail!("Query sequence cannot be empty");
            }
            if chain.residues.len() > MAX_AUDIT_RESIDUES {
                anyhow::bail!(
                    "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                    chain.residues.len()
                );
            }
            let mode = chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein);
            if mode != ChainAuditExecutionMode::FullProtein {
                chain_search_keys.push((None, None));
                clusters.push_chain_hits(Vec::new());
                exact_member_anchors.push(None);
                continue;
            }
            let search_key = self.resolve_chain_search_key(
                idx,
                is_monomer,
                chain,
                cluster_pin,
                seeded_unique_member_sid,
            );
            chain_search_keys.push(search_key);

            let rep_idx = partition.chain_to_rep_idx[idx];
            if rep_idx < idx && chain_search_keys[rep_idx] == search_key {
                clusters.push_chain_hits(clusters.hits_for_chain(rep_idx).to_vec());
                exact_member_anchors.push(exact_member_anchors[rep_idx]);
                continue;
            }

            let (matched, exact_anchor) = self.search_single_audit_chain_clusters(
                &chain.residues,
                false,
                search_key.0,
                search_key.1,
                pass_mode,
                candidate_seqs,
            );
            clusters.push_chain_hits(matched);
            exact_member_anchors.push(exact_anchor);
        }
        Ok(ChainAuditSearchOutcome {
            clusters,
            exact_member_anchors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId, TopologyMode,
    };
    use pvault_query::reader::VaultReader;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    #[test]
    fn stage1c_seqhash_p3djoin_bridge_verifies_bytes_and_enforces_tenant_mask() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let target_seq = concat!(
            "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
            "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKV"
        );
        let centroid_seq = concat!(
            "AHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
            "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKA"
        );
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID STAGE1C_FAM\nCENT_01 {centroid_seq}\nEXACT_M {target_seq}\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse sto");
        let vault_path = tmp.path().join("s1c.pvault");
        writer.finish(&vault_path).expect("finish pv");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap"))
                .expect("open reader"),
        );
        let residues: Vec<Residue> = target_seq.bytes().filter_map(Residue::from_ascii).collect();
        let pi = std::f32::consts::PI;
        let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
        let len_u16 = u16::try_from(residues.len()).expect("len u16");
        let p3d_path = tmp.path().join("s1c.p3d");
        let mut p3d_w = StructureVaultWriter::new();
        p3d_w
            .add_chain(P3dChainInput {
                accession: "2FOU_A".to_owned(),
                secondary_accession: Some("EXACT_M".to_owned()),
                description: "Stage 1c test".to_owned(),
                tax_id: TaxId::new(9606),
                residues: residues.clone(),
                span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
                resolution: ExperimentalResolution::from_angstroms(1.8),
                source: StructureSource::WwPdb,
                col0_quality_q: 20,
                col1_worst_quality_q: 20,
                states_3di: extract_3di_sequence(&atoms),
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .expect("add p3d");
        p3d_w.finish(&p3d_path).expect("finish p3d");
        let p3d = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
                .expect("open p3d"),
        );
        let svc = VaultService::new(reader).with_structure_vault(p3d);
        svc.prewarm_p3d_join_index();

        let expected_sid = svc
            .reader()
            .metadata()
            .lookup_accession("EXACT_M")
            .expect("exact sid");
        let expected_cid = svc
            .reader()
            .index_view()
            .cluster_id_for_seq(expected_sid)
            .expect("exact cid");
        let variants = vec![(ExactMemberMatchFrame::FullLengthVerbatim, residues.clone())];

        // 1. Unfiltered Stage 1c resolves `EXACT_M` directly via SeqHash64 + .p3djoin + byte verify.
        let found = AuditSvc(&svc).probe_exact_member_stage1c_p3d_bridge(&variants, None);
        assert_eq!(
            found,
            Some((
                expected_cid,
                ExactMemberAnchor {
                    seq_id: expected_sid,
                    match_frame: ExactMemberMatchFrame::FullLengthVerbatim,
                    scope: ExactAnchorClusterScope::InPrimaryCluster,
                },
            ))
        );

        // 2. Tenant mask excluding `expected_sid` MUST reject the Stage 1c match.
        let mut excl_bm = RoaringBitmap::new();
        let cent_sid = svc
            .reader()
            .metadata()
            .lookup_accession("CENT_01")
            .expect("cent sid");
        excl_bm.insert(cent_sid.get());
        assert!(
            AuditSvc(&svc)
                .probe_exact_member_stage1c_p3d_bridge(&variants, Some(&excl_bm))
                .is_none(),
            "Stage 1c must strictly honor candidate_seqs tenant isolation"
        );

        // 3. Single-residue mismatch fails byte-exact verification.
        let mut mutated = residues;
        mutated[10] = Residue::W;
        let mut_variants = vec![(ExactMemberMatchFrame::FullLengthVerbatim, mutated)];
        assert!(
            AuditSvc(&svc)
                .probe_exact_member_stage1c_p3d_bridge(&mut_variants, None)
                .is_none()
        );
    }
}
