//! Three-Stage `State3Di` Structural Homology Search & Direct Template Evaluation
//! (`pvault_query::reader::search_3di`).

use core::num::NonZeroU32;
use pvault_3d::metrics::{
    FoldSimilarityClass, LddtInclusionRadius, compute_ca_lddt_normalized,
    compute_kabsch_tm_score_normalized, compute_same_fold_probability,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_core::packed::{packed_5bit_byte_len, unpack_3di_5bit_into, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, Joint3DiAlignment, JointDpScore, JointQueryCompBias,
    JointScoringWeights, KarlinAltschulParams, OwnedJointQueryCompBias, PrefilterScore,
    Query3DiScorer, QueryKmerScorer, Structural3DiRankKey,
    align_joint_1d_3di_with_bias_scratch_targets,
    align_joint_1d_3di_with_scores_and_bias_into_scratch,
    compute_local_pairwise_karlin_altschul_stats, homolog_centroid_len_bounds,
    score_joint_1d_3di_with_bias_scratch_targets, with_tls_aligner_scratch,
};
use pvault_core::simd::prefetch_read_l1;
use pvault_core::types::{
    ByteExtent, ClusterId, ExperimentalResolution, P3dChainId, RawConformationEntry,
    RawP3dChainEntry, Residue, STATE3DI_CHECKPOINT_STRIDE, SeqHash64, SeqId, SoaStructure3dView,
    State3Di, StructureSource, TaxId, decode_modality_scalar_quality,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::format::PinnedIndexView;
use pvault_storage::p3d::format::{
    CrossTableJoinKey, P3dPinnedIndexView, P3dSourceFilter, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, ResolvedP3dChain,
};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::syncmer_index::{
    SYNCMER_SHORTLIST_GATE, State3DiSyncmerQuerySpec, SyncmerBatchQuerySpec, SyncmerClusterIndex,
    query_syncmer_3di_expanded_shortlist, query_syncmer_shortlist_for_spec,
    query_syncmer_shortlist_score_ranked_from_buckets,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Stage-1 expanded Syncmer shortlist ceiling shared between production `search_3di` and
/// offline `cath_s40_state3di` benchmark evaluation.
pub const SHORTLIST_CAP: usize = 2_000;
/// Canonical Foldseek default E-value threshold (`E <= 10.0`; van Kempen et al., 2024).
pub const DEFAULT_3DI_MAX_E_VALUE: f64 = 10.0;
/// Bounded 1-decade twilight E-value ceiling (`E <= 100.0`) for Stage-3 Xu & Zhang (2010)
/// `TM >= 0.50` rescue under [`Structural3DiSignificanceGate::FoldseekDefault`]: admits genuine
/// twilight-E-value remote folds (`E in (10.0, 100.0]`, `TM >= 0.50`) while allowing Stage 2 to
/// reject extreme composition-bias-crushed coiled-coil/collagen/random noise (`E > 100.0`,
/// e.g. `E = 129..407,000` single-helix artifacts) before cold Section-5 I/O.
pub const DEFAULT_3DI_TM_RESCUE_MAX_E_VALUE: f64 = 100.0;
/// Canonical Xu & Zhang (2010) global-fold TM-score rescue threshold (`TM >= 0.50`,
/// `FoldSimilarityClass::SameGlobalFold`) paired with [`DEFAULT_3DI_MAX_E_VALUE`].
pub const DEFAULT_3DI_RESCUE_MIN_TM: f32 = 0.50;
const STAGE3_RERANK_MIN_POOL: usize = 128;
const STAGE3_RERANK_MAX_POOL: usize = 256;

/// Closed significance-gating policy for 3-stage `State3Di` structural homology search
/// (`INV-3DI-RECALL-SIG-GATE-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum Structural3DiSignificanceGate {
    /// Unfiltered retrieval (low-level library/oracle default preserving full ROC curves for
    /// `cath_s40_state3di`, `evalue_decoy_calibration`, and internal library callers).
    #[default]
    Unfiltered,
    /// Canonical Foldseek default significance gate applied across user-facing surfaces
    /// (CLI, REST, MCP) when no explicit `max_e_value` is specified: admits a hit iff
    /// `e_value <= DEFAULT_3DI_MAX_E_VALUE (10.0)` OR
    /// (`e_value <= DEFAULT_3DI_TM_RESCUE_MAX_E_VALUE (100.0)` AND
    /// `tm_score >= DEFAULT_3DI_RESCUE_MIN_TM (0.50)`).
    /// When 3D query atoms are present, Stage 2 prefilters at `100.0` before Stage-3 Kabsch
    /// superposition; when 3D query atoms are absent (`sequence_1d_fallback`), `tm_score` is
    /// `None` and Stage 2 enforces `e_value <= 10.0` directly before Stage 3.
    FoldseekDefault,
    /// Explicit caller-specified strict Karlin–Altschul E-value ceiling (`e_value <= ev`),
    /// enforced in Stage 2 before Stage 3 cold Section-5 I/O with no TM-score rescue override.
    ExplicitMaxEValue(f64),
}

impl Structural3DiSignificanceGate {
    /// Resolves an optional user-supplied `max_e_value` (CLI `--max-eval`, REST `max_e_value`)
    /// into the canonical user-surface significance gate (`None => FoldseekDefault`,
    /// `Some(ev) => ExplicitMaxEValue(ev)`).
    #[inline]
    #[must_use]
    pub const fn from_user_max_e_value(max_e_value: Option<f64>) -> Self {
        match max_e_value {
            Some(ev) => Self::ExplicitMaxEValue(ev),
            None => Self::FoldseekDefault,
        }
    }

    /// Returns `true` when this gate rejects non-positive DP scores / imposes a significance filter.
    #[inline]
    #[must_use]
    pub const fn has_cutoff(self) -> bool {
        !matches!(self, Self::Unfiltered)
    }

    /// Returns the Stage-2 Karlin–Altschul E-value prefilter cap given whether 3D query atoms
    /// are available for Stage-3 Kabsch superposition (`INV-3DI-RECALL-SIG-GATE-2`).
    #[inline]
    #[must_use]
    pub const fn stage2_max_e_value(self, has_3d_atoms: bool) -> Option<f64> {
        match self {
            Self::Unfiltered => None,
            Self::FoldseekDefault => {
                if has_3d_atoms {
                    Some(DEFAULT_3DI_TM_RESCUE_MAX_E_VALUE)
                } else {
                    Some(DEFAULT_3DI_MAX_E_VALUE)
                }
            }
            Self::ExplicitMaxEValue(ev) => Some(ev),
        }
    }

    /// Returns `true` iff a Stage-3 structural hit satisfies this significance gate.
    #[inline]
    #[must_use]
    pub fn accepts_stage3_hit(self, e_value: f64, tm_score: Option<f32>) -> bool {
        match self {
            Self::Unfiltered => true,
            Self::FoldseekDefault => {
                e_value.is_finite()
                    && (e_value <= DEFAULT_3DI_MAX_E_VALUE
                        || (e_value <= DEFAULT_3DI_TM_RESCUE_MAX_E_VALUE
                            && tm_score.is_some_and(|tm| {
                                tm.is_finite() && tm >= DEFAULT_3DI_RESCUE_MIN_TM
                            })))
            }
            Self::ExplicitMaxEValue(max_ev) => e_value.is_finite() && e_value <= max_ev,
        }
    }

    /// Validates that any explicit E-value ceiling is finite and non-negative.
    pub fn validate(self) -> anyhow::Result<()> {
        if let Self::ExplicitMaxEValue(ev) = self {
            anyhow::ensure!(
                ev.is_finite() && ev >= 0.0,
                "max_e_value must be finite and >= 0.0, got {ev}"
            );
        }
        Ok(())
    }
}

/// Cohesive parameter specification for 3-stage `State3Di` structural homology search
/// (`INV-3DI-CHAIN-FILTER-PARITY-1`, `INV-3DI-RECALL-SIG-GATE-2`).
#[derive(Clone, Debug, PartialEq)]
pub struct Structural3DiSearchParams {
    /// Minimum 1D amino-acid alignment sequence identity (`0..=100`, default `0` so `< 20%` 1D remote folds survive).
    pub min_pct_id: u8,
    /// Minimum `State3Di` structural alphabet identity (`0..=100`, default `0`).
    pub min_pct_id_3di: u8,
    /// Minimum query alignment coverage percentage (`0..=100`, default `0`).
    pub min_cov: u8,
    /// Two-stage Karlin–Altschul E-value / TM-score significance gate (`Unfiltered` on low-level
    /// library/oracle callers; `FoldseekDefault` or `ExplicitMaxEValue` on user-facing surfaces).
    pub significance_gate: Structural3DiSignificanceGate,
    /// Collapse redundant chains sharing the same `(canonical_protein_key, is_experimental)` pair,
    /// preserving at most 1 best experimental PDB and 1 best predicted model per protein.
    pub dedup_by_protein: bool,
    /// Maximum ranked structural hits returned (`>= 1`).
    pub limit: NonZeroU32,
}

impl Structural3DiSearchParams {
    /// Constructs a low-level unfiltered structural search parameter set with `min_pct_id_3di`
    /// and `limit` (`min_pct_id = 0`, `min_cov = 0`, `significance_gate = Unfiltered`,
    /// `dedup_by_protein = false`).
    #[inline]
    #[must_use]
    pub const fn from_min_3di_and_limit(min_pct_id_3di: u8, limit: NonZeroU32) -> Self {
        Self {
            min_pct_id: 0,
            min_pct_id_3di,
            min_cov: 0,
            significance_gate: Structural3DiSignificanceGate::Unfiltered,
            dedup_by_protein: false,
            limit,
        }
    }

    /// Validates numeric ranges on all 6 structural search parameters.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.min_pct_id <= 100,
            "min_pct_id must be in 0..=100, got {}",
            self.min_pct_id
        );
        anyhow::ensure!(
            self.min_pct_id_3di <= 100,
            "min_pct_id_3di must be in 0..=100, got {}",
            self.min_pct_id_3di
        );
        anyhow::ensure!(
            self.min_cov <= 100,
            "min_cov must be in 0..=100, got {}",
            self.min_cov
        );
        self.significance_gate.validate()
    }
}

/// Optional chain-space pre-filter and `.p3djoin` canonical stem resolver for [`StructureVaultSearchExt::search_3di_homologs_with_params`].
#[derive(Copy, Clone, Default)]
pub struct P3dSearchFilterCtx<'a> {
    pub source_filter: P3dSourceFilter,
    pub candidate_chains: Option<&'a RoaringBitmap>,
    pub p3djoin_stem_resolver: Option<&'a (dyn Fn(P3dChainId) -> Option<String> + Sync)>,
}

fn try_extract_canonical_uniprot_ac(
    raw: &str,
    uniprot_ref: Option<&pvault_storage::metadata::UniProtReferenceTable>,
) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(after_af) = trimmed
        .strip_prefix("AF-")
        .or_else(|| trimmed.strip_prefix("af-"))
        && let Some(ac_tok) = after_af.split('-').next()
    {
        let upper = ac_tok.to_ascii_uppercase();
        if pvault_storage::pdom::is_canonical_uniprot_accession(&upper) {
            return Some(upper);
        }
    }
    let stem = pvault_storage::pdom::extract_uniprot_protein_stem(trimmed);
    let upper_stem = stem.to_ascii_uppercase();
    if pvault_storage::pdom::is_canonical_uniprot_accession(&upper_stem) {
        return Some(upper_stem);
    }
    if let Some(rt) = uniprot_ref
        && let Some(rec) = rt.lookup_by_token(&upper_stem)
        && !rec.primary_acc.as_str().is_empty()
    {
        return Some(rec.primary_acc.as_str().to_ascii_uppercase());
    }
    None
}

/// Computes the canonical cross-modality protein deduplication key for a `.p3d` chain (`INV-3DI-CHAIN-FILTER-PARITY-1`):
/// 1. 6- or 10-char canonical `UniProt` primary accession resolved from `primary_accession`, `secondary_accession`,
///    or `.p3djoin` joined accession (via `AF-<AC>-F*`, `sp|<AC>|...`, `<AC>_<SPECIES>`, or `UniProtReferenceTable`).
/// 2. `.p3djoin` joined protein stem or non-empty `secondary_accession` stem (`<ENTRY>_<SPECIES>`).
/// 3. Content-addressed `#seqhash:<hex>` from `seq_hash64` when `secondary_accession` is `None` so distinct
///    unmapped PDB chains never collide while identical homodimer chains deduplicate cleanly.
#[must_use]
pub fn resolve_canonical_3di_protein_key_from_parts(
    primary_accession: &str,
    secondary_accession: Option<&str>,
    joined_accession: Option<&str>,
    seq_hash64: u64,
    uniprot_ref: Option<&pvault_storage::metadata::UniProtReferenceTable>,
) -> String {
    if let Some(ac) = try_extract_canonical_uniprot_ac(primary_accession, uniprot_ref) {
        return ac;
    }
    if let Some(sec) = secondary_accession
        && let Some(ac) = try_extract_canonical_uniprot_ac(sec, uniprot_ref)
    {
        return ac;
    }
    if let Some(joined) = joined_accession
        && let Some(ac) = try_extract_canonical_uniprot_ac(joined, uniprot_ref)
    {
        return ac;
    }
    if let Some(joined) = joined_accession.map(str::trim).filter(|s| !s.is_empty()) {
        let stem = pvault_storage::pdom::extract_uniprot_protein_stem(joined);
        if !stem.is_empty() {
            return stem.to_ascii_uppercase();
        }
    }
    if let Some(sec) = secondary_accession.map(str::trim).filter(|s| !s.is_empty()) {
        let stem = pvault_storage::pdom::extract_uniprot_protein_stem(sec);
        if !stem.is_empty() {
            return stem.to_ascii_uppercase();
        }
    }
    format!("#seqhash:{seq_hash64:016x}")
}

pub(super) struct P3dSourceFilteredClusterIndex<'a> {
    pub(super) chains: &'a [RawP3dChainEntry],
    pub(super) soa: SoaStructure3dView<'a>,
    pub(super) source_filter: P3dSourceFilter,
    pub(super) candidate_chains: Option<&'a RoaringBitmap>,
}

impl SyncmerClusterIndex for P3dSourceFilteredClusterIndex<'_> {
    #[inline]
    fn num_clusters(&self) -> usize {
        self.chains.len()
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        let raw = cid.get();
        if self.candidate_chains.is_some_and(|bm| !bm.contains(raw)) {
            return None;
        }
        let idx = raw as usize;
        if !self.source_filter.accepts(self.soa.source(idx)) {
            return None;
        }
        self.chains.get(idx).map(|c| c.span_len)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        let raw = cid.get();
        raw..raw.saturating_add(1)
    }
}

struct PreparedStructuralQuery<'a> {
    query_aa: Cow<'a, [Residue]>,
    query_3di: Cow<'a, [State3Di]>,
    query_frame: Option<&'a AnchoredTorsionFrame>,
    use_1d: bool,
    has_real_query_3di: bool,
    w_1d: i32,
    w_3di: i32,
    query_bias: OwnedJointQueryCompBias,
}

/// Explicit fail-closed 3D rigid-body superposition outcome shared across `search_3di` and
/// `pssm_p1d_templates` (`INV-SCI-EXTERNAL-ORACLE-1(c)`): guarantees `tm_score`, `tm_score_query`,
/// and `fold_similarity_class` are populated strictly from genuine Kabsch superposition over `>= 3`
/// aligned $C_\alpha$ pairs and cleanly abstain (`None`) when 3D coordinates are absent.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum SuperpositionOutcome {
    Superposed {
        tm_score: f32,
        tm_score_query: f32,
        superposed_rmsd: f32,
        lddt: f32,
        fold_class: FoldSimilarityClass,
    },
    UnverifiedNo3d,
    CorruptOrMissingTargetFrame,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct SuperpositionDtoFields {
    pub(super) tm_score: Option<f32>,
    pub(super) tm_score_query: Option<f32>,
    pub(super) superposed_rmsd_angstroms: Option<f32>,
    pub(super) lddt: Option<f32>,
    pub(super) fold_similarity_class: Option<FoldSimilarityClass>,
    pub(super) fold_probability: Option<f32>,
}

impl SuperpositionOutcome {
    #[inline]
    pub(super) fn to_dto_fields(self) -> SuperpositionDtoFields {
        match self {
            Self::Superposed {
                tm_score,
                tm_score_query,
                superposed_rmsd,
                lddt,
                fold_class,
            } => SuperpositionDtoFields {
                tm_score: Some(tm_score),
                tm_score_query: Some(tm_score_query),
                superposed_rmsd_angstroms: Some(superposed_rmsd),
                lddt: Some(lddt),
                fold_similarity_class: Some(fold_class),
                fold_probability: Some(compute_same_fold_probability(tm_score)),
            },
            Self::UnverifiedNo3d | Self::CorruptOrMissingTargetFrame => SuperpositionDtoFields {
                tm_score: None,
                tm_score_query: None,
                superposed_rmsd_angstroms: None,
                lddt: None,
                fold_similarity_class: None,
                fold_probability: None,
            },
        }
    }
}

/// Evaluates Zhang & Skolnick (2004) fixed-alignment Kabsch TM-score and Mariani et al. (2013)
/// $C_\alpha$-lDDT for `cid` against `query_atoms` over `aligned_pairs`, returning an explicit
/// [`SuperpositionOutcome`] with zero synthetic TM-score fallback.
pub(super) fn evaluate_aligned_pair_superposition<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    cid: P3dChainId,
    query_atoms: Option<Query3dAtomsView<'_>>,
    aligned_pairs: &[(u16, u16)],
    paired_q: &mut Vec<BackboneResidueAtoms>,
    paired_t: &mut Vec<BackboneResidueAtoms>,
    dense_pairs: &mut Vec<(u16, u16)>,
) -> SuperpositionOutcome {
    let Some(q_atoms_view) = query_atoms else {
        return SuperpositionOutcome::UnverifiedNo3d;
    };
    if aligned_pairs.len() < 3 {
        return SuperpositionOutcome::UnverifiedNo3d;
    }
    let Ok((t_frame, _, _)) = p3d.load_state0_frame(cid) else {
        return SuperpositionOutcome::CorruptOrMissingTargetFrame;
    };
    let Ok(t_res) = p3d.unpack_chain_residues(cid) else {
        return SuperpositionOutcome::CorruptOrMissingTargetFrame;
    };
    if t_res.len() != t_frame.len() {
        return SuperpositionOutcome::CorruptOrMissingTargetFrame;
    }
    let Ok(t_atoms) = t_frame.reconstruct_full(&t_res) else {
        return SuperpositionOutcome::CorruptOrMissingTargetFrame;
    };
    paired_q.clear();
    paired_t.clear();
    dense_pairs.clear();
    paired_q.reserve(aligned_pairs.len());
    paired_t.reserve(aligned_pairs.len());
    dense_pairs.reserve(aligned_pairs.len());
    for &(qp, tp) in aligned_pairs {
        if let (Some((dense_qp, qa)), Some(&ta)) = (
            q_atoms_view.lookup_query_pos(qp),
            t_atoms.get(usize::from(tp)),
        ) {
            paired_q.push(qa);
            paired_t.push(ta);
            dense_pairs.push((dense_qp, tp));
        }
    }
    if paired_q.len() < 3 {
        return SuperpositionOutcome::UnverifiedNo3d;
    }
    let tm_res = compute_kabsch_tm_score_normalized(paired_q, paired_t, t_atoms.len());
    let q_full_len = q_atoms_view.full_query_len();
    let tm_score_query = if q_full_len == t_atoms.len() {
        tm_res.tm_score
    } else {
        compute_kabsch_tm_score_normalized(paired_q, paired_t, q_full_len).tm_score
    };
    let lddt_res = compute_ca_lddt_normalized(
        q_atoms_view.dense_slice(),
        &t_atoms,
        dense_pairs,
        LddtInclusionRadius::default(),
    );
    SuperpositionOutcome::Superposed {
        tm_score: tm_res.tm_score,
        tm_score_query,
        superposed_rmsd: tm_res.superposed_rmsd,
        lddt: lddt_res.global_lddt,
        fold_class: tm_res.fold_class,
    }
}

pub(super) struct ChainDtoProvenance {
    pub(super) mean_plddt: Option<u8>,
    pub(super) mean_b_factor: Option<f32>,
    pub(super) resolution_angstroms: Option<f32>,
    pub(super) source_label: String,
    pub(super) license_label: String,
}

#[inline]
pub(super) fn resolve_chain_dto_provenance(
    soa: &SoaStructure3dView<'_>,
    c_idx: usize,
    conf: Option<&RawConformationEntry>,
) -> ChainDtoProvenance {
    let src = soa
        .source(c_idx)
        .or_else(|| conf.and_then(RawConformationEntry::source));
    let src_for_quality = src.unwrap_or(StructureSource::AfdbSwissProt);
    let raw_q = conf.map_or_else(|| soa.mean_plddt_q(c_idx), |c| c.mean_quality_q);
    let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(src_for_quality, raw_q);
    let resolution_angstroms = soa.resolution(c_idx).map(ExperimentalResolution::angstroms);
    let lic = soa
        .license_kind(c_idx)
        .or_else(|| conf.and_then(RawConformationEntry::license_kind))
        .or_else(|| src.map(StructureSource::default_license_kind));
    ChainDtoProvenance {
        mean_plddt,
        mean_b_factor,
        resolution_angstroms,
        source_label: src.map_or("unknown", StructureSource::as_str).to_owned(),
        license_label: lic
            .map_or("unknown", pvault_core::types::LicenseKind::default_spdx_id)
            .to_owned(),
    }
}

fn unpack_candidate_into_scratch(
    view: &P3dPinnedIndexView<'_>,
    p1d_view: &PinnedIndexView<'_>,
    c_idx: usize,
    use_1d: bool,
    scratch: &mut AlignerScratch,
) -> Option<()> {
    let entry = view.chains().get(c_idx)?;
    let len = entry.span_len as usize;
    let off = view.state3di_offset(c_idx)?;
    let byte_len = packed_5bit_byte_len(len);
    let s3di_slice = view.state3di_data().get(off..off + byte_len)?;
    if !unpack_3di_5bit_into(s3di_slice, len, &mut scratch.target_3di) {
        return None;
    }
    if use_1d {
        let aa_slice = p1d_view.centroid_aa_arena().get(off..off + byte_len)?;
        if !unpack_residues_5bit_into(aa_slice, len, &mut scratch.target_aa) {
            return None;
        }
    } else {
        scratch.target_aa.clear();
    }
    Some(())
}

struct Stage1ScorerCtx<'a> {
    view: &'a P3dPinnedIndexView<'a>,
    p1d_view: &'a PinnedIndexView<'a>,
    prep: &'a PreparedStructuralQuery<'a>,
    source_filter: P3dSourceFilter,
    candidate_chains: Option<&'a RoaringBitmap>,
    scorer_3di: Option<&'a Query3DiScorer>,
    scorer_1d: Option<&'a QueryKmerScorer>,
    min_len: u16,
    max_len: u16,
    shortlist_cap: usize,
    state3di_data: &'a [u8],
    aa_arena: &'a [u8],
}

#[derive(Copy, Clone, Default)]
struct Stage1PrefilterOverrides {
    max_len_override: Option<u16>,
    shortlist_cap_override: Option<usize>,
}

impl Stage1ScorerCtx<'_> {
    #[inline]
    fn accepts_chain(&self, soa: &SoaStructure3dView<'_>, c_idx: usize, len: u16) -> bool {
        if len < self.min_len || len > self.max_len {
            return false;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "chain ordinal c_idx fits in u32"
        )]
        let raw_id = c_idx as u32;
        if self.candidate_chains.is_some_and(|bm| !bm.contains(raw_id)) {
            return false;
        }
        self.source_filter.accepts(soa.source(c_idx))
    }

    #[inline]
    fn score_chain(&self, c_idx: usize, len: u16, cur_off: usize, bypass_3di: bool) -> Option<u64> {
        let byte_len = packed_5bit_byte_len(len as usize);
        let s3di_slice = self.state3di_data.get(cur_off..cur_off + byte_len)?;
        let combined = if let Some(s3) = self.scorer_3di {
            if self.prep.use_1d
                && let Some(aa_slice) = self.aa_arena.get(cur_off..cur_off + byte_len)
            {
                s3.score_packed_joint(s3di_slice, aa_slice, len)
            } else {
                s3.score_packed_3di(s3di_slice, len)
            }
        } else if let Some(s1d) = self.scorer_1d {
            self.aa_arena
                .get(cur_off..cur_off + byte_len)
                .map_or_else(PrefilterScore::default, |aa_slice| {
                    s1d.score_packed_centroid(aa_slice, len)
                })
        } else {
            PrefilterScore::default()
        };
        if combined.best_diagonal_hits >= 1
            || combined.exact_3mer_hits >= 2
            || len <= 6
            || bypass_3di
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "chain ordinal c_idx fits in u32"
            )]
            Some(combined.pack_desc_u64(c_idx as u32))
        } else {
            None
        }
    }
}

/// Three-stage structural homology search & direct template evaluation extension trait
/// for [`StructureVaultReader<S>`].
pub trait StructureVaultSearchExt {
    /// Three-stage structural homology search over `.p3d` Section 3 (`State3DiArena`) and Section 5 (`ConformationArena`):
    /// - **Stage 1:** Parallel zero-I/O `Query3DiScorer` (+ `QueryKmerScorer`) scan across all chains in `State3DiArena`.
    /// - **Stage 2:** Parallel joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ affine-gap DP on top 256 candidates.
    /// - **Stage 3:** Analytical Kabsch `TM-score` and superposition-free $C_\alpha$ `lDDT` ranking on the top `limit` hits.
    fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;

    /// Three-stage structural homology search over `.p3d` Section 3 (`State3DiArena`) and Section 5 (`ConformationArena`)
    /// with an explicit [`P3dSourceFilter`] (`INV-CF-EXP-TEMPLATES-3`).
    fn search_3di_homologs_with_filter(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
        source_filter: P3dSourceFilter,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;

    /// Three-stage structural homology search with full [`Structural3DiSearchParams`] and optional
    /// pre-evaluated `.p3d` chain candidate bitmap (`INV-3DI-CHAIN-FILTER-PARITY-1`).
    fn search_3di_homologs_with_params(
        &self,
        input: P3dStructuralQueryInput<'_>,
        params: &Structural3DiSearchParams,
        filter_ctx: P3dSearchFilterCtx<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;

    /// Queries the companion `.p3d.p1d` 1D amino acid `SyncmerIndex` (if present) for the top
    /// `max_candidates` chains matching `query_residues` and `source_filter`.
    #[must_use]
    fn query_1d_syncmer_candidates(
        &self,
        query_residues: &[Residue],
        source_filter: P3dSourceFilter,
        max_candidates: usize,
    ) -> Vec<P3dChainId>;

    /// Bounded `.p3d.p1d` subsequence Syncmer candidate shortlist (`INV-W6-SUBSEQ-P1D-BOUNDED-1`).
    ///
    /// Uses `shortlist_gate == max_candidates <= 64` with non-inverted `centroid_len_bounds` and
    /// falls back to a bounded linear scan over `0..total_clusters` on small vaults
    /// (`total_clusters <= shortlist_gate`) where `query_syncmer_shortlist_for_spec` returns `None`.
    #[must_use]
    fn query_1d_syncmer_subsequence_candidates(
        &self,
        spec: &SubsequenceP1dSearchSpec<'_>,
    ) -> Vec<P3dChainId>;

    /// Evaluates a list of directly resolved `.p3d` candidate `P3dChainId`s against `query_residues`
    /// and an optional seed `query_3di` profile without scanning the full `State3DiArena` (`INV-CF-TEMPLATE-RERANK-4`).
    #[must_use]
    fn evaluate_direct_template_candidates_with_3di(
        &self,
        query_residues: &[Residue],
        query_3di: Option<&[State3Di]>,
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto>;
}

/// Cohesive stack parameter specification for bounded `.p3d.p1d` subsequence Syncmer shortlisting
/// (`P0-1`, `INV-W6-SUBSEQ-P1D-BOUNDED-1`), widening `max_len` above `2 * query_len` so severed
/// globular fragments (e.g., 93-aa TEM-1) discover their full-length experimental PDB templates
/// (`263-aa 1XPB_A`) without touching on-disk formats or hot-path queries.
#[derive(Copy, Clone, Debug)]
pub struct SubsequenceP1dSearchSpec<'a> {
    pub query_residues: &'a [Residue],
    pub source_filter: P3dSourceFilter,
    pub min_len: u16,
    pub max_len: u16,
    pub max_candidates: usize,
}

impl<'a> SubsequenceP1dSearchSpec<'a> {
    /// Builds a non-inverted subsequence search specification (`min_len <= default_max <= max_len`)
    /// across all `16..=MAX_AUDIT_RESIDUES` while capping short-fragment target lengths at `2048 aa`
    /// (`INV-W6-SUBSEQ-P1D-BOUNDED-1`).
    #[inline]
    #[must_use]
    pub fn for_query(
        query_residues: &'a [Residue],
        source_filter: P3dSourceFilter,
        max_candidates: usize,
    ) -> Self {
        let q_len = query_residues.len();
        let (default_min, default_max) = homolog_centroid_len_bounds(q_len);
        let widened_max = u16::try_from(q_len.saturating_mul(6).clamp(512, 2_048)).unwrap_or(2_048);
        Self {
            query_residues,
            source_filter,
            min_len: default_min,
            max_len: widened_max.max(default_max),
            max_candidates: max_candidates.min(64),
        }
    }
}

/// Pre-compacted 3D backbone atoms projected from a homologous `.p3d` seed chain into `Construct`
/// query coordinates (`INV-3DI-SEED-KABSCH-VERIFY-1`).
///
/// Unmodeled (`None`) query positions are excluded strictly from `dense_atoms` so
/// `compute_ca_lddt_normalized` never injects zero-coordinate placeholders into `< 15 Å` reference
/// distance calculations (`INV-LDDT-FULL-QUERY-DENOMINATOR`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompactedProjectedAtoms {
    pub(crate) dense_atoms: Vec<BackboneResidueAtoms>,
    pub(crate) query_to_dense: Vec<Option<u16>>,
}

/// Borrowed view over query 3D backbone atoms supporting both dense full-query coordinates and
/// frame-projected compacted seed coordinates.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Query3dAtomsView<'a> {
    Dense(&'a [BackboneResidueAtoms]),
    Compacted(&'a CompactedProjectedAtoms),
}

impl<'a> Query3dAtomsView<'a> {
    #[inline]
    pub(super) fn dense_slice(self) -> &'a [BackboneResidueAtoms] {
        match self {
            Self::Dense(s) => s,
            Self::Compacted(c) => &c.dense_atoms,
        }
    }

    /// Full query sequence length $L_{\text{query}}$ used for canonical Zhang & Skolnick (2004)
    /// query-normalized TM-score (`INV-G7-TM-SCORE-QUERY-FIDELITY`), never substituting partial
    /// seed length `dense_atoms.len()` under `Compacted`.
    #[inline]
    pub(super) fn full_query_len(self) -> usize {
        match self {
            Self::Dense(s) => s.len(),
            Self::Compacted(c) => c.query_to_dense.len(),
        }
    }

    #[inline]
    pub(super) fn lookup_query_pos(self, qp: u16) -> Option<(u16, BackboneResidueAtoms)> {
        match self {
            Self::Dense(s) => s.get(usize::from(qp)).copied().map(|a| (qp, a)),
            Self::Compacted(c) => {
                let dense_qp = (*c.query_to_dense.get(usize::from(qp))?)?;
                c.dense_atoms
                    .get(usize::from(dense_qp))
                    .copied()
                    .map(|a| (dense_qp, a))
            }
        }
    }
}

struct Stage2AlignRequest<'a> {
    view: &'a P3dPinnedIndexView<'a>,
    p1d_view: &'a PinnedIndexView<'a>,
    prep: &'a PreparedStructuralQuery<'a>,
    params: &'a Structural3DiSearchParams,
    filter_ctx: P3dSearchFilterCtx<'a>,
    has_3d_atoms: bool,
    cap_override: Option<usize>,
}

/// Cohesive Stage-0/1/2 `State3Di` retrieval spec for `RM-161` shallow-MSA augmentation
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
pub(crate) struct Stage2MsaAugSpec<'a> {
    pub(crate) query_aa: &'a [Residue],
    pub(crate) query_3di: &'a [State3Di],
    pub(crate) min_query_cov_pct: u8,
    pub(crate) max_e_value: f64,
    pub(crate) max_len_override: Option<u16>,
    pub(crate) stage2_cap: usize,
}

/// Runs Stage-0/1 Syncmer+k-mer prefiltering and Stage-2 joint `1D + 3Di` DP traceback
/// (`w_1d = 1, w_3di = 2`, `dedup_by_protein = true`) against `p3d` without Stage-3 DTO assembly.
pub(crate) fn collect_stage2_3di_candidates_for_msa_aug<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    spec: &Stage2MsaAugSpec<'_>,
) -> Vec<(usize, Joint3DiAlignment)> {
    if spec.query_aa.is_empty()
        || spec.query_aa.len() != spec.query_3di.len()
        || spec.stage2_cap == 0
    {
        return Vec::new();
    }
    let view = p3d.index_view();
    if view.chains().is_empty() {
        return Vec::new();
    }
    let query_bias = OwnedJointQueryCompBias::compute(
        spec.query_aa,
        spec.query_3di,
        1,
        2,
        CompositionBiasMode::LocalSlidingWindow20,
    );
    let prep = PreparedStructuralQuery {
        query_aa: Cow::Borrowed(spec.query_aa),
        query_3di: Cow::Borrowed(spec.query_3di),
        query_frame: None,
        use_1d: true,
        has_real_query_3di: true,
        w_1d: 1,
        w_3di: 2,
        query_bias,
    };
    let limit = NonZeroU32::new(u32::try_from(spec.stage2_cap).unwrap_or(u32::MAX))
        .unwrap_or(NonZeroU32::MIN);
    let params = Structural3DiSearchParams {
        min_pct_id: 0,
        min_pct_id_3di: 0,
        min_cov: spec.min_query_cov_pct,
        significance_gate: Structural3DiSignificanceGate::ExplicitMaxEValue(spec.max_e_value),
        dedup_by_protein: true,
        limit,
    };
    let filter_ctx = P3dSearchFilterCtx::default();
    let p1d_view = p3d.companion_p1d().index_view();
    let shortlist_cap = spec.stage2_cap.saturating_mul(4).clamp(128, 512);
    let candidates = p3d.stage1_prefilter_3di_candidates(
        &view,
        &p1d_view,
        &prep,
        filter_ctx,
        Stage1PrefilterOverrides {
            max_len_override: spec.max_len_override,
            shortlist_cap_override: Some(shortlist_cap),
        },
    );
    if candidates.is_empty() {
        return Vec::new();
    }
    p3d.stage2_align_shortlisted_candidates(
        &Stage2AlignRequest {
            view: &view,
            p1d_view: &p1d_view,
            prep: &prep,
            params: &params,
            filter_ctx,
            has_3d_atoms: false,
            cap_override: Some(spec.stage2_cap),
        },
        candidates,
    )
}

trait StructureVaultSearchInternal {
    fn prepare_structural_query<'a>(
        &self,
        input: P3dStructuralQueryInput<'a>,
        seed_policy: crate::service::TemplateSeedPolicy,
        resolved_holder: &'a mut Option<ResolvedP3dChain>,
    ) -> anyhow::Result<Option<PreparedStructuralQuery<'a>>>;

    fn try_stage0_syncmer_3di_prefilter(
        ctx: &Stage1ScorerCtx<'_>,
        bypass_3di: bool,
    ) -> Option<Vec<usize>>;

    fn stage1_prefilter_3di_candidates(
        &self,
        view: &P3dPinnedIndexView<'_>,
        p1d_view: &PinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        filter_ctx: P3dSearchFilterCtx<'_>,
        overrides: Stage1PrefilterOverrides,
    ) -> Vec<usize>;

    fn resolve_chain_protein_key(
        &self,
        view: &P3dPinnedIndexView<'_>,
        c_idx: usize,
        p3djoin_stem_resolver: Option<&(dyn Fn(P3dChainId) -> Option<String> + Sync)>,
        uniprot_ref: Option<&pvault_storage::metadata::UniProtReferenceTable>,
    ) -> String;

    fn stage2_align_shortlisted_candidates(
        &self,
        req: &Stage2AlignRequest<'_>,
        candidates: Vec<usize>,
    ) -> Vec<(usize, Joint3DiAlignment)>;

    fn trace_stage2_ranked_candidates(
        &self,
        ctx: &Stage2TraceCtx<'_>,
        scored_candidates: Vec<(usize, JointDpScore, f32, f64)>,
    ) -> Vec<(usize, Joint3DiAlignment)>;

    fn evaluate_candidate_superposition(
        &self,
        cid: P3dChainId,
        query_atoms: Option<Query3dAtomsView<'_>>,
        aln: &Joint3DiAlignment,
        paired_q: &mut Vec<BackboneResidueAtoms>,
        paired_t: &mut Vec<BackboneResidueAtoms>,
        dense_pairs: &mut Vec<(u16, u16)>,
    ) -> SuperpositionOutcome;

    fn resolve_chain_header_and_tax(&self, chain_ord: u32) -> (String, String, Option<u32>);

    fn stage3_rank_and_assemble_hits(
        &self,
        view: &P3dPinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        projected_atoms: Option<&CompactedProjectedAtoms>,
        stage2_hits: Vec<(usize, Joint3DiAlignment)>,
        params: &Structural3DiSearchParams,
        filter_ctx: P3dSearchFilterCtx<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;
}

fn stage1_scan_sparse_bitmap(
    ctx: &Stage1ScorerCtx<'_>,
    bm: &RoaringBitmap,
    bypass_3di: bool,
) -> Vec<usize> {
    let chains = ctx.view.chains();
    let soa = ctx.view.soa_3d();
    let mut sel = pvault_core::sort::TopKU64Selector::with_capacity(ctx.shortlist_cap);
    for raw_id in bm {
        let c_idx = raw_id as usize;
        let Some(entry) = chains.get(c_idx) else {
            continue;
        };
        let len = entry.span_len;
        if !ctx.accepts_chain(&soa, c_idx, len) {
            continue;
        }
        let Some(cur_off) = ctx.view.state3di_offset(c_idx) else {
            continue;
        };
        if let Some(key) = ctx.score_chain(c_idx, len, cur_off, bypass_3di) {
            sel.push_raw_u64(key);
        }
    }
    sel.into_id_sorted_usize_vec()
}

fn stage1_scan_parallel_chunks(ctx: &Stage1ScorerCtx<'_>, bypass_3di: bool) -> Vec<usize> {
    let chains = ctx.view.chains();
    let soa = ctx.view.soa_3d();
    let state3di_cps = ctx.view.state3di_checkpoints();
    let merged_sel = chains
        .par_chunks(STATE3DI_CHECKPOINT_STRIDE)
        .enumerate()
        .fold(
            || pvault_core::sort::TopKU64Selector::with_capacity(ctx.shortlist_cap),
            |mut sel, (cp_idx, chunk)| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "64-bit checkpoint offset maps into 64-bit host slice index"
                )]
                let mut byte_off = state3di_cps.get(cp_idx).copied().unwrap_or(0) as usize;
                let base_c_idx = cp_idx * STATE3DI_CHECKPOINT_STRIDE;

                for (local_idx, entry) in chunk.iter().enumerate() {
                    let c_idx = base_c_idx + local_idx;
                    let len = entry.span_len;
                    let byte_len = packed_5bit_byte_len(len as usize);
                    let cur_off = byte_off;
                    byte_off += byte_len;

                    if !ctx.accepts_chain(&soa, c_idx, len) {
                        continue;
                    }
                    if let Some(pf_3di) = ctx.state3di_data.get(cur_off + 256..) {
                        prefetch_read_l1(pf_3di);
                    }
                    if (ctx.scorer_1d.is_some() || ctx.prep.use_1d)
                        && let Some(pf_aa) = ctx.aa_arena.get(cur_off + 256..)
                    {
                        prefetch_read_l1(pf_aa);
                    }
                    if let Some(key) = ctx.score_chain(c_idx, len, cur_off, bypass_3di) {
                        sel.push_raw_u64(key);
                    }
                }
                sel
            },
        )
        .reduce(
            || pvault_core::sort::TopKU64Selector::with_capacity(ctx.shortlist_cap),
            pvault_core::sort::TopKU64Selector::merge,
        );

    merged_sel.into_id_sorted_usize_vec()
}

impl<S: VaultStorage> StructureVaultSearchInternal for StructureVaultReader<S> {
    fn prepare_structural_query<'a>(
        &self,
        input: P3dStructuralQueryInput<'a>,
        seed_policy: crate::service::TemplateSeedPolicy,
        resolved_holder: &'a mut Option<ResolvedP3dChain>,
    ) -> anyhow::Result<Option<PreparedStructuralQuery<'a>>> {
        let (query_aa, query_3di, query_frame, has_real_query_3di) = match input {
            P3dStructuralQueryInput::ByChainSelector(sel) => {
                let resolved = self.resolve_and_load_chain_by_p3d_selector(sel)?;
                let r = resolved_holder.insert(resolved);
                (
                    Cow::Borrowed(r.residues.as_slice()),
                    Cow::Borrowed(r.states_3di.as_slice()),
                    Some(&r.ensemble.state0),
                    true,
                )
            }
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues,
                states_3di,
                query_frame,
            } => (
                Cow::Borrowed(residues),
                Cow::Borrowed(states_3di),
                query_frame,
                true,
            ),
            P3dStructuralQueryInput::BySequenceOnly { residues } => {
                if residues.is_empty() {
                    return Ok(None);
                }
                // `CA-1` (`INV-1`): under `SequenceOnlyBlind`, suppress `BySeqHash` exact-chain
                // promotion so query-side wwPDB crystal 3Di/3D coordinates can never leak into a
                // blind 1D-FASTA template search.
                let exact_resolved = if seed_policy
                    == crate::service::TemplateSeedPolicy::SequenceOnlyBlind
                {
                    None
                } else {
                    let seq_hash = SeqHash64::compute(residues);
                    let matched_cids = self.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash));
                    matched_cids.into_iter().find_map(|cid| {
                        let loaded = self.load_chain(cid).ok()?;
                        (loaded.residues.as_slice() == residues
                            && loaded.states_3di.len() == residues.len())
                        .then_some(loaded)
                    })
                };
                if let Some(resolved) = exact_resolved {
                    let r = resolved_holder.insert(resolved);
                    (
                        Cow::Borrowed(r.residues.as_slice()),
                        Cow::Borrowed(r.states_3di.as_slice()),
                        Some(&r.ensemble.state0),
                        true,
                    )
                } else {
                    (
                        Cow::Borrowed(residues),
                        Cow::Owned(vec![State3Di::Unknown; residues.len()]),
                        None,
                        false,
                    )
                }
            }
        };

        if query_3di.is_empty() {
            return Ok(None);
        }

        let use_1d = !query_aa.is_empty();
        let (w_1d, w_3di) = match (use_1d, has_real_query_3di) {
            (true, true) => (1i32, 2i32),
            (true, false) => (2i32, 0i32),
            (false, _) => (0i32, 2i32),
        };

        let query_bias = OwnedJointQueryCompBias::compute(
            &query_aa,
            &query_3di,
            w_1d,
            w_3di,
            CompositionBiasMode::LocalSlidingWindow20,
        );

        Ok(Some(PreparedStructuralQuery {
            query_aa,
            query_3di,
            query_frame,
            use_1d,
            has_real_query_3di,
            w_1d,
            w_3di,
            query_bias,
        }))
    }

    fn try_stage0_syncmer_3di_prefilter(
        ctx: &Stage1ScorerCtx<'_>,
        bypass_3di: bool,
    ) -> Option<Vec<usize>> {
        let chains = ctx.view.chains();
        let soa = ctx.view.soa_3d();
        let cluster_idx = P3dSourceFilteredClusterIndex {
            chains,
            soa,
            source_filter: ctx.source_filter,
            candidate_chains: ctx.candidate_chains,
        };
        let mut shortlist = Vec::new();
        if ctx.prep.has_real_query_3di
            && !bypass_3di
            && let Some(syncmer_view) = ctx.view.syncmer_3di_index()
        {
            let mut spec = State3DiSyncmerQuerySpec::new(&ctx.prep.query_3di);
            spec.centroid_len_bounds = Some((ctx.min_len, ctx.max_len));
            if let Some(hits_3di) = query_syncmer_3di_expanded_shortlist(
                syncmer_view,
                &spec,
                &cluster_idx,
                ctx.candidate_chains,
            ) {
                shortlist.extend(hits_3di);
            }
        }
        if ctx.prep.use_1d
            && let Some(p1d_syncmer) = ctx.p1d_view.syncmer_index()
        {
            let mut query_1d_buckets = Vec::with_capacity(ctx.prep.query_aa.len());
            pvault_core::search::syncmer::extract_open_syncmers_residues(
                &ctx.prep.query_aa,
                &mut query_1d_buckets,
            );
            let spec_1d = SyncmerBatchQuerySpec {
                buckets: &query_1d_buckets,
                query_len: ctx.prep.query_aa.len(),
                centroid_len_bounds: Some((ctx.min_len, ctx.max_len)),
                excluded_clusters: None,
                shortlist_gate: SYNCMER_SHORTLIST_GATE,
            };
            if let Some(shortlist_1d) = query_syncmer_shortlist_for_spec(
                p1d_syncmer,
                &spec_1d,
                &cluster_idx,
                ctx.candidate_chains,
            ) {
                shortlist.extend(shortlist_1d);
                shortlist.sort_unstable();
                shortlist.dedup();
            }
        }
        if shortlist.is_empty() {
            return None;
        }
        let merged_sel = shortlist
            .par_chunks(64)
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(ctx.shortlist_cap),
                |mut sel, chunk| {
                    for &c_idx in chunk {
                        let Some(entry) = chains.get(c_idx) else {
                            continue;
                        };
                        let len = entry.span_len;
                        if !ctx.accepts_chain(&soa, c_idx, len) {
                            continue;
                        }
                        let Some(cur_off) = ctx.view.state3di_offset(c_idx) else {
                            continue;
                        };
                        if let Some(key) = ctx.score_chain(c_idx, len, cur_off, bypass_3di) {
                            sel.push_raw_u64(key);
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(ctx.shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            );
        let out = merged_sel.into_id_sorted_usize_vec();
        (!out.is_empty()).then_some(out)
    }

    fn stage1_prefilter_3di_candidates(
        &self,
        view: &P3dPinnedIndexView<'_>,
        p1d_view: &PinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        filter_ctx: P3dSearchFilterCtx<'_>,
        overrides: Stage1PrefilterOverrides,
    ) -> Vec<usize> {
        let shortlist_cap = overrides
            .shortlist_cap_override
            .unwrap_or(SHORTLIST_CAP)
            .clamp(1, SHORTLIST_CAP);
        let chains = view.chains();
        let soa = view.soa_3d();
        if let Some(bm) = filter_ctx.candidate_chains {
            if bm.is_empty() {
                return Vec::new();
            }
            if bm.len() <= shortlist_cap as u64 {
                return bm
                    .iter()
                    .map(|raw_id| raw_id as usize)
                    .filter(|&idx| {
                        chains.get(idx).is_some_and(|e| e.span_len > 0)
                            && filter_ctx.source_filter.accepts(soa.source(idx))
                    })
                    .collect();
            }
        }
        if chains.len() <= shortlist_cap {
            return chains
                .iter()
                .enumerate()
                .filter(|&(idx, e)| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "chain ordinal idx <= SHORTLIST_CAP fits in u32"
                    )]
                    let raw_id = idx as u32;
                    e.span_len > 0
                        && filter_ctx
                            .candidate_chains
                            .is_none_or(|bm| bm.contains(raw_id))
                        && filter_ctx.source_filter.accepts(soa.source(idx))
                })
                .map(|(idx, _)| idx)
                .collect();
        }
        let query_len = prep.query_3di.len();
        let scorer_3di = prep.has_real_query_3di.then(|| {
            if prep.use_1d {
                Query3DiScorer::new_joint(&prep.query_3di, &prep.query_aa)
            } else {
                Query3DiScorer::new(&prep.query_3di)
            }
        });
        let (min_len, default_max_len) = homolog_centroid_len_bounds(query_len);
        let max_len = overrides
            .max_len_override
            .map_or(default_max_len, |m| m.max(min_len));
        let scorer_3di_is_short_bypass = scorer_3di
            .as_ref()
            .is_some_and(|s| matches!(s, Query3DiScorer::ShortBypass { .. }));
        let bypass_3di = query_len <= 6 || scorer_3di_is_short_bypass;
        let scorer_1d = ((!prep.has_real_query_3di || scorer_3di_is_short_bypass) && prep.use_1d)
            .then(|| QueryKmerScorer::new(&prep.query_aa));
        let active_scorer_3di = scorer_3di
            .as_ref()
            .filter(|s| !matches!(s, Query3DiScorer::ShortBypass { .. }));

        let ctx = Stage1ScorerCtx {
            view,
            p1d_view,
            prep,
            source_filter: filter_ctx.source_filter,
            candidate_chains: filter_ctx.candidate_chains,
            scorer_3di: active_scorer_3di,
            scorer_1d: scorer_1d.as_ref(),
            min_len,
            max_len,
            shortlist_cap,
            state3di_data: view.state3di_data(),
            aa_arena: p1d_view.centroid_aa_arena(),
        };

        if ((prep.has_real_query_3di && !bypass_3di) || prep.use_1d)
            && let Some(out) = Self::try_stage0_syncmer_3di_prefilter(&ctx, bypass_3di)
        {
            return out;
        }

        if let Some(bm) = filter_ctx.candidate_chains
            && bm.len().saturating_mul(8) < chains.len() as u64
        {
            return stage1_scan_sparse_bitmap(&ctx, bm, bypass_3di);
        }

        stage1_scan_parallel_chunks(&ctx, bypass_3di)
    }

    fn resolve_chain_protein_key(
        &self,
        view: &P3dPinnedIndexView<'_>,
        c_idx: usize,
        p3djoin_stem_resolver: Option<&(dyn Fn(P3dChainId) -> Option<String> + Sync)>,
        uniprot_ref: Option<&pvault_storage::metadata::UniProtReferenceTable>,
    ) -> String {
        #[expect(clippy::cast_possible_truncation, reason = "chain ordinal fits in u32")]
        let chain_ord = c_idx as u32;
        let primary_acc = SeqId::new(chain_ord)
            .and_then(|sid| self.metadata().get_accession(sid).ok())
            .unwrap_or_default();
        let secondary_acc =
            P3dChainId::new(chain_ord).and_then(|cid| self.secondary_accession(cid));
        let joined_acc =
            P3dChainId::new(chain_ord).and_then(|cid| p3djoin_stem_resolver.and_then(|f| f(cid)));
        let seq_hash64 = view.chains().get(c_idx).map_or(0, |e| e.seq_hash64);
        resolve_canonical_3di_protein_key_from_parts(
            &primary_acc,
            secondary_acc,
            joined_acc.as_deref(),
            seq_hash64,
            uniprot_ref,
        )
    }

    fn stage2_align_shortlisted_candidates(
        &self,
        req: &Stage2AlignRequest<'_>,
        candidates: Vec<usize>,
    ) -> Vec<(usize, Joint3DiAlignment)> {
        let view = req.view;
        let p1d_view = req.p1d_view;
        let prep = req.prep;
        let params = req.params;
        let filter_ctx = req.filter_ctx;
        let cap_override = req.cap_override;
        let has_positive_cutoff = params.min_pct_id > 0
            || params.min_pct_id_3di > 0
            || params.min_cov > 0
            || params.significance_gate.has_cutoff();
        let stage2_max_ev = params
            .significance_gate
            .stage2_max_e_value(req.has_3d_atoms);
        let chains = view.chains();
        let query_len_u16 = u16::try_from(prep.query_3di.len()).unwrap_or(u16::MAX);
        let db_num_seqs = view.header().num_chains.max(1);
        let ka_params = KarlinAltschulParams::for_joint_weights(prep.w_1d, prep.w_3di);
        let ka_ctx = Stage2KaCtx {
            query_len: query_len_u16,
            db_num_seqs,
            params: ka_params,
        };
        let query_bias = prep.query_bias.as_view();
        let weights = JointScoringWeights::from_weights(prep.w_1d, prep.w_3di);

        let mut scored_candidates: Vec<(usize, JointDpScore, f32, f64)> = candidates
            .into_par_iter()
            .filter_map(|c_idx| {
                let target_len = chains.get(c_idx)?.span_len;
                with_tls_aligner_scratch(|scratch| {
                    unpack_candidate_into_scratch(view, p1d_view, c_idx, prep.use_1d, scratch)?;
                    let dp_score = score_joint_1d_3di_with_bias_scratch_targets(
                        &prep.query_aa,
                        &prep.query_3di,
                        weights,
                        query_bias,
                        scratch,
                    )?;
                    if dp_score.0 <= 0 && has_positive_cutoff {
                        return None;
                    }
                    let ka = ka_ctx.compute_stats(dp_score.0, target_len);
                    if stage2_max_ev
                        .is_some_and(|max_ev| !ka.e_value.is_finite() || ka.e_value > max_ev)
                    {
                        return None;
                    }
                    Some((c_idx, dp_score, ka.bit_score, ka.e_value))
                })
            })
            .collect();

        scored_candidates.sort_unstable_by(|a, b| {
            a.3.total_cmp(&b.3)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        let trace_ctx = Stage2TraceCtx {
            view,
            p1d_view,
            prep,
            params,
            filter_ctx,
            ka_ctx,
            stage2_max_ev,
            cap: cap_override.unwrap_or_else(|| compute_stage2_trace_cap(params, req.has_3d_atoms)),
            has_positive_cutoff,
        };
        self.trace_stage2_ranked_candidates(&trace_ctx, scored_candidates)
    }

    fn trace_stage2_ranked_candidates(
        &self,
        ctx: &Stage2TraceCtx<'_>,
        scored_candidates: Vec<(usize, JointDpScore, f32, f64)>,
    ) -> Vec<(usize, Joint3DiAlignment)> {
        let chains = ctx.view.chains();
        let soa = ctx.view.soa_3d();
        let uniprot_ref = ctx
            .params
            .dedup_by_protein
            .then(pvault_storage::metadata::global_uniprot_reference)
            .flatten();
        let mut seen_stage2_modality: HashSet<(String, bool)> = HashSet::new();

        let mut stage2_hits: Vec<(usize, Joint3DiAlignment)> =
            Vec::with_capacity(ctx.cap.min(scored_candidates.len()));
        with_tls_aligner_scratch(|trace_scratch| {
            for (c_idx, _dp_score, _bit_score, _e_value) in scored_candidates {
                if stage2_hits.len() >= ctx.cap {
                    break;
                }
                let Some(entry) = chains.get(c_idx) else {
                    continue;
                };
                // Pre-check monotonic protein+modality dedup BEFORE 5-bit unpack and 2D DP
                // traceback (`seen_stage2_modality` only grows on cutoff-passing hits, so any
                // already-seen `(pkey, is_exp)` would unconditionally be discarded after DP).
                let dedup_key = if ctx.params.dedup_by_protein {
                    let pkey = self.resolve_chain_protein_key(
                        ctx.view,
                        c_idx,
                        ctx.filter_ctx.p3djoin_stem_resolver,
                        uniprot_ref.as_deref(),
                    );
                    let is_exp = soa
                        .source(c_idx)
                        .is_some_and(StructureSource::is_experimental);
                    let key = (pkey, is_exp);
                    if seen_stage2_modality.contains(&key) {
                        continue;
                    }
                    Some(key)
                } else {
                    None
                };
                if unpack_candidate_into_scratch(
                    ctx.view,
                    ctx.p1d_view,
                    c_idx,
                    ctx.prep.use_1d,
                    trace_scratch,
                )
                .is_none()
                {
                    continue;
                }
                let aln = align_joint_1d_3di_with_bias_scratch_targets(
                    &ctx.prep.query_aa,
                    &ctx.prep.query_3di,
                    JointScoringWeights::from_weights(ctx.prep.w_1d, ctx.prep.w_3di),
                    ctx.prep.query_bias.as_view(),
                    trace_scratch,
                );
                if !stage2_passes_cutoffs(
                    &aln,
                    ctx.prep.has_real_query_3di,
                    ctx.has_positive_cutoff,
                    ctx.params,
                    ctx.stage2_max_ev,
                    entry.span_len,
                    ctx.ka_ctx,
                ) {
                    continue;
                }
                if let Some(key) = dedup_key {
                    seen_stage2_modality.insert(key);
                }
                stage2_hits.push((c_idx, aln));
            }
        });
        stage2_hits
    }

    fn evaluate_candidate_superposition(
        &self,
        cid: P3dChainId,
        query_atoms: Option<Query3dAtomsView<'_>>,
        aln: &Joint3DiAlignment,
        paired_q: &mut Vec<BackboneResidueAtoms>,
        paired_t: &mut Vec<BackboneResidueAtoms>,
        dense_pairs: &mut Vec<(u16, u16)>,
    ) -> SuperpositionOutcome {
        evaluate_aligned_pair_superposition(
            self,
            cid,
            query_atoms,
            &aln.aligned_pairs,
            paired_q,
            paired_t,
            dense_pairs,
        )
    }

    fn resolve_chain_header_and_tax(&self, chain_ord: u32) -> (String, String, Option<u32>) {
        resolve_chain_header_and_tax(self, chain_ord)
    }

    fn stage3_rank_and_assemble_hits(
        &self,
        view: &P3dPinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        projected_atoms: Option<&CompactedProjectedAtoms>,
        stage2_hits: Vec<(usize, Joint3DiAlignment)>,
        params: &Structural3DiSearchParams,
        filter_ctx: P3dSearchFilterCtx<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let chains = view.chains();
        let confs = view.confs();
        let soa = view.soa_3d();
        let dense_atoms: Option<Vec<BackboneResidueAtoms>> = prep.query_frame.and_then(|qf| {
            (prep.query_aa.len() == qf.len())
                .then(|| qf.reconstruct_full(&prep.query_aa).ok())
                .flatten()
        });
        let query_atoms_view: Option<Query3dAtomsView<'_>> = dense_atoms
            .as_deref()
            .map(Query3dAtomsView::Dense)
            .or_else(|| projected_atoms.map(Query3dAtomsView::Compacted));
        if query_atoms_view.is_some() && !stage2_hits.is_empty() {
            let mut prefetch_extents: Vec<ByteExtent> = stage2_hits
                .iter()
                .filter(|(_, aln)| aln.aligned_pairs.len() >= 3)
                .filter_map(|&(c_idx, _)| {
                    confs
                        .get(chains[c_idx].first_conf_id as usize)
                        .and_then(RawConformationEntry::frame_extent)
                })
                .collect();
            prefetch_extents.sort_unstable_by_key(|ext| ext.offset);
            let _ = self.storage().fetch_extents(&prefetch_extents);
        }

        let query_len_u16 = u16::try_from(prep.query_3di.len()).unwrap_or(u16::MAX);
        let db_num_seqs = view.header().num_chains.max(1);
        let ka_params = KarlinAltschulParams::for_joint_weights(prep.w_1d, prep.w_3di);
        let ka_ctx = Stage2KaCtx {
            query_len: query_len_u16,
            db_num_seqs,
            params: ka_params,
        };

        let mut results: Vec<P3dStructuralSearchHitDto> = stage2_hits
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(paired_q, paired_t, dense_pairs),
                 (c_idx, aln)|
                 -> anyhow::Result<Option<P3dStructuralSearchHitDto>> {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "chain ordinal fits in u32"
                    )]
                    let chain_ord = c_idx as u32;
                    let Some(cid) = P3dChainId::new(chain_ord) else {
                        return Ok(None);
                    };
                    let entry = &chains[c_idx];
                    let ka = ka_ctx.compute_stats(aln.score, entry.span_len);
                    let prov = resolve_chain_dto_provenance(
                        &soa,
                        c_idx,
                        confs.get(entry.first_conf_id as usize),
                    );
                    let sup = self.evaluate_candidate_superposition(
                        cid,
                        query_atoms_view,
                        &aln,
                        paired_q,
                        paired_t,
                        dense_pairs,
                    );
                    let hdr = self.resolve_chain_header_and_tax(chain_ord);
                    let sec = self.secondary_accession(cid).map(str::to_owned);
                    Ok(build_stage3_hit_dto(Stage3HitParts {
                        chain_id: chain_ord,
                        span_len: entry.span_len,
                        hdr,
                        secondary_accession: sec,
                        prov,
                        ka: (ka.bit_score, ka.e_value),
                        aln,
                        sup,
                    }))
                },
            )
            .collect::<anyhow::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        sort_and_dedup_stage3_hits(self, view, &mut results, params, filter_ctx);
        Ok(results)
    }
}

struct Stage2TraceCtx<'a> {
    view: &'a P3dPinnedIndexView<'a>,
    p1d_view: &'a PinnedIndexView<'a>,
    prep: &'a PreparedStructuralQuery<'a>,
    params: &'a Structural3DiSearchParams,
    filter_ctx: P3dSearchFilterCtx<'a>,
    ka_ctx: Stage2KaCtx,
    stage2_max_ev: Option<f64>,
    cap: usize,
    has_positive_cutoff: bool,
}

#[inline]
fn compute_stage2_trace_cap(params: &Structural3DiSearchParams, has_query_frame: bool) -> usize {
    let limit_usize = params.limit.get() as usize;
    if has_query_frame {
        if limit_usize > STAGE3_RERANK_MAX_POOL {
            limit_usize
        } else {
            limit_usize
                .saturating_mul(4)
                .clamp(STAGE3_RERANK_MIN_POOL, STAGE3_RERANK_MAX_POOL)
        }
    } else if params.dedup_by_protein {
        limit_usize.saturating_mul(2).clamp(1, 64)
    } else {
        limit_usize.clamp(1, 128)
    }
}

/// Karlin–Altschul search-space context for Stage-2/3 structural homology E-values
/// (`INV-3DI-EVD-REAL-DECOY-CALIB-3`, `INV-3DI-DB-SEARCH-SPACE-4`).
///
/// Retains Foldseek-style pairwise target-length search space `m_eff * n_eff * N_seqs`
/// (`van Kempen et al., 2024`, Methods Par24): empirical `CalibrationFit` ablation (`570`
/// queries / `3.7M` different-fold pairs) showed Altschul (2001) database-wide `N_db_eff`
/// degrades both Stage-2 superfamily ROC1 (`-0.020`) and Class 1/2/3 decoy tail calibration
/// by removing target-length penalization on long unrelated domains.
#[derive(Copy, Clone)]
struct Stage2KaCtx {
    query_len: u16,
    db_num_seqs: u64,
    params: KarlinAltschulParams,
}

impl Stage2KaCtx {
    #[inline]
    fn compute_stats(
        self,
        raw_score: i32,
        target_len: u16,
    ) -> pvault_core::search::KarlinAltschulStats {
        compute_local_pairwise_karlin_altschul_stats(
            raw_score,
            self.query_len,
            target_len,
            self.db_num_seqs,
            self.params,
        )
    }
}

#[inline]
fn stage2_passes_cutoffs(
    aln: &Joint3DiAlignment,
    has_real_query_3di: bool,
    has_positive_cutoff: bool,
    params: &Structural3DiSearchParams,
    stage2_max_ev: Option<f64>,
    span_len: u16,
    ka_ctx: Stage2KaCtx,
) -> bool {
    if aln.alignment.is_none() || (aln.score <= 0 && has_positive_cutoff) {
        return false;
    }
    if aln.pct_id_1d < params.min_pct_id || aln.cov_query < params.min_cov {
        return false;
    }
    if has_real_query_3di {
        if aln.pct_id_3di < params.min_pct_id_3di {
            return false;
        }
    } else if aln.pct_id_1d < params.min_pct_id_3di {
        return false;
    }
    if let Some(max_ev) = stage2_max_ev {
        let ka = ka_ctx.compute_stats(aln.score, span_len);
        if !ka.e_value.is_finite() || ka.e_value > max_ev {
            return false;
        }
    }
    true
}

struct Stage3HitParts {
    chain_id: u32,
    span_len: u16,
    hdr: (String, String, Option<u32>),
    secondary_accession: Option<String>,
    prov: ChainDtoProvenance,
    ka: (f32, f64),
    aln: Joint3DiAlignment,
    sup: SuperpositionOutcome,
}

fn build_stage3_hit_dto(parts: Stage3HitParts) -> Option<P3dStructuralSearchHitDto> {
    let (accession, description, tax_id) = parts.hdr;
    let (bit_score, e_value) = parts.ka;
    let sup = parts.sup.to_dto_fields();
    let aln = parts.aln;
    let lca = aln.alignment?;
    let prov = parts.prov;
    Some(P3dStructuralSearchHitDto {
        chain_id: parts.chain_id,
        accession,
        secondary_accession: parts.secondary_accession,
        description,
        tax_id,
        span_len: parts.span_len,
        mean_plddt: prov.mean_plddt,
        mean_b_factor: prov.mean_b_factor,
        resolution_angstroms: prov.resolution_angstroms,
        source: prov.source_label,
        license: prov.license_label,
        alignment_score: aln.score,
        bit_score,
        e_value,
        pct_id_1d: aln.pct_id_1d,
        pct_id_3di: aln.pct_id_3di,
        cov_query: aln.cov_query,
        cov_target: aln.cov_target,
        query_span: lca.query_span,
        target_span: lca.target_span,
        aln_len: lca.aln_len.get(),
        matches_1d: lca.matches_1d,
        mismatches_1d: lca.mismatches_1d,
        gap_opens: lca.gap_opens,
        cigar: lca.cigar,
        tm_score: sup.tm_score,
        tm_score_query: sup.tm_score_query,
        superposed_rmsd_angstroms: sup.superposed_rmsd_angstroms,
        lddt: sup.lddt,
        fold_similarity_class: sup.fold_similarity_class,
        fold_probability: sup.fold_probability,
    })
}

fn sort_and_dedup_stage3_hits<S: VaultStorage>(
    reader: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    results: &mut Vec<P3dStructuralSearchHitDto>,
    params: &Structural3DiSearchParams,
    filter_ctx: P3dSearchFilterCtx<'_>,
) {
    // Apply Stage-3 significance gate BEFORE sorting, modality dedup, and limit truncation
    // (`INV-3DI-RECALL-SIG-GATE-2`).
    results.retain(|h| {
        params
            .significance_gate
            .accepts_stage3_hit(h.e_value, h.tm_score)
    });
    results.sort_unstable_by(|a, b| {
        let ka = Structural3DiRankKey::from_optional_metrics(
            a.bit_score,
            a.e_value,
            a.tm_score,
            a.lddt,
            a.alignment_score,
            a.chain_id,
        );
        let kb = Structural3DiRankKey::from_optional_metrics(
            b.bit_score,
            b.e_value,
            b.tm_score,
            b.lddt,
            b.alignment_score,
            b.chain_id,
        );
        ka.cmp_best_first(kb)
    });
    if params.dedup_by_protein {
        let soa = view.soa_3d();
        let uniprot_ref = pvault_storage::metadata::global_uniprot_reference();
        let mut seen_protein_modalities: HashSet<(String, bool)> =
            HashSet::with_capacity(results.len());
        results.retain(|h| {
            let c_idx = h.chain_id as usize;
            let pkey = reader.resolve_chain_protein_key(
                view,
                c_idx,
                filter_ctx.p3djoin_stem_resolver,
                uniprot_ref.as_deref(),
            );
            let is_exp = soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental);
            seen_protein_modalities.insert((pkey, is_exp))
        });
    }
    results.truncate(params.limit.get() as usize);
}

impl<S: VaultStorage> StructureVaultSearchExt for StructureVaultReader<S> {
    fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        self.search_3di_homologs_with_filter(
            input,
            min_pct_id_3di,
            limit,
            P3dSourceFilter::AllSources,
        )
    }

    fn search_3di_homologs_with_filter(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
        source_filter: P3dSourceFilter,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let params = Structural3DiSearchParams::from_min_3di_and_limit(min_pct_id_3di, limit);
        self.search_3di_homologs_with_params(
            input,
            &params,
            P3dSearchFilterCtx {
                source_filter,
                ..P3dSearchFilterCtx::default()
            },
        )
    }

    fn search_3di_homologs_with_params(
        &self,
        input: P3dStructuralQueryInput<'_>,
        params: &Structural3DiSearchParams,
        filter_ctx: P3dSearchFilterCtx<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        params.validate()?;
        if filter_ctx
            .candidate_chains
            .is_some_and(RoaringBitmap::is_empty)
        {
            return Ok(Vec::new());
        }
        let view = self.index_view();
        if view.chains().is_empty() {
            return Ok(Vec::new());
        }

        let mut resolved_chain_holder: Option<ResolvedP3dChain> = None;
        let Some(prep) = self.prepare_structural_query(
            input,
            crate::service::TemplateSeedPolicy::AllowProjected3DiSeed,
            &mut resolved_chain_holder,
        )?
        else {
            return Ok(Vec::new());
        };

        let p1d_view = self.companion_p1d().index_view();
        let candidates = self.stage1_prefilter_3di_candidates(
            &view,
            &p1d_view,
            &prep,
            filter_ctx,
            Stage1PrefilterOverrides::default(),
        );
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let stage2_hits = self.stage2_align_shortlisted_candidates(
            &Stage2AlignRequest {
                view: &view,
                p1d_view: &p1d_view,
                prep: &prep,
                params,
                filter_ctx,
                has_3d_atoms: prep.query_frame.is_some(),
                cap_override: None,
            },
            candidates,
        );
        self.stage3_rank_and_assemble_hits(&view, &prep, None, stage2_hits, params, filter_ctx)
    }

    fn query_1d_syncmer_candidates(
        &self,
        query_residues: &[Residue],
        source_filter: P3dSourceFilter,
        max_candidates: usize,
    ) -> Vec<P3dChainId> {
        if query_residues.is_empty() || max_candidates == 0 {
            return Vec::new();
        }
        let view = self.index_view();
        let chains = view.chains();
        let soa = view.soa_3d();
        let p1d_view = self.companion_p1d().index_view();
        let Some(p1d_syncmer) = p1d_view.syncmer_index() else {
            return Vec::new();
        };
        let cluster_idx = P3dSourceFilteredClusterIndex {
            chains,
            soa,
            source_filter,
            candidate_chains: None,
        };
        let mut query_1d_buckets = Vec::with_capacity(query_residues.len());
        pvault_core::search::syncmer::extract_open_syncmers_residues(
            query_residues,
            &mut query_1d_buckets,
        );
        let gate = max_candidates.min(SYNCMER_SHORTLIST_GATE);
        let Some(shortlist) = query_syncmer_shortlist_score_ranked_from_buckets(
            p1d_syncmer,
            &query_1d_buckets,
            query_residues.len(),
            &cluster_idx,
            gate,
        ) else {
            return Vec::new();
        };
        shortlist
            .into_iter()
            .filter_map(|c_idx| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "chain ordinal c_idx fits in u32"
                )]
                P3dChainId::new(c_idx as u32)
            })
            .take(max_candidates)
            .collect()
    }

    fn query_1d_syncmer_subsequence_candidates(
        &self,
        spec: &SubsequenceP1dSearchSpec<'_>,
    ) -> Vec<P3dChainId> {
        let q_len = spec.query_residues.len();
        if q_len < pvault_core::search::SYNCMER_BYPASS_QUERY_LEN
            || spec.max_candidates == 0
            || spec.min_len > spec.max_len
        {
            return Vec::new();
        }
        let view = self.index_view();
        let chains = view.chains();
        let soa = view.soa_3d();
        let p1d_view = self.companion_p1d().index_view();
        let Some(p1d_syncmer) = p1d_view.syncmer_index() else {
            return Vec::new();
        };
        let cluster_idx = P3dSourceFilteredClusterIndex {
            chains,
            soa,
            source_filter: spec.source_filter,
            candidate_chains: None,
        };
        let gate = spec.max_candidates.min(64).min(SYNCMER_SHORTLIST_GATE);
        let mut query_1d_buckets = Vec::with_capacity(q_len);
        pvault_core::search::syncmer::extract_open_syncmers_residues(
            spec.query_residues,
            &mut query_1d_buckets,
        );
        let batch_spec = SyncmerBatchQuerySpec {
            buckets: &query_1d_buckets,
            query_len: q_len,
            centroid_len_bounds: Some((spec.min_len, spec.max_len)),
            excluded_clusters: None,
            shortlist_gate: gate,
        };
        if let Some(shortlist) =
            query_syncmer_shortlist_for_spec(p1d_syncmer, &batch_spec, &cluster_idx, None)
        {
            return shortlist
                .into_iter()
                .filter_map(|c_idx| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "chain ordinal c_idx fits in u32"
                    )]
                    P3dChainId::new(c_idx as u32)
                })
                .collect();
        }
        // Small-vault bypass recovery (`INV-W6-SUBSEQ-P1D-BOUNDED-1`): when
        // `total_clusters <= gate`, `query_syncmer_shortlist_for_spec` returns `None`; fall back
        // to a bounded linear scan over `0..total_clusters` honoring `(source_filter, min..=max)`.
        let total_clusters = cluster_idx.num_clusters();
        if total_clusters > gate {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(total_clusters);
        for c_idx in 0..total_clusters {
            if let Ok(raw) = u32::try_from(c_idx)
                && let Some(cl_id) = ClusterId::new(raw)
                && let Some(len) = cluster_idx.cluster_centroid_len(cl_id)
                && len >= spec.min_len
                && len <= spec.max_len
                && let Some(cid) = P3dChainId::new(raw)
            {
                out.push(cid);
            }
        }
        out
    }

    fn evaluate_direct_template_candidates_with_3di(
        &self,
        query_residues: &[Residue],
        query_3di: Option<&[State3Di]>,
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto> {
        self.evaluate_direct_template_candidates_with_3di_and_atoms(
            query_residues,
            query_3di,
            None,
            candidate_cids,
        )
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Query and target lengths fit cleanly in f64 mantissa"
)]
fn min_direct_candidate_bit_score(aln_len: u32, cov_query: u8, span_len: u16, is_3di: bool) -> f64 {
    let aln_u = u64::from(aln_len.max(1));
    let cov_u = u64::from(cov_query.max(1));
    let q_est = aln_u.saturating_mul(100).div_ceil(cov_u).max(aln_u);
    let t_len = u64::from(span_len.max(1));
    let area_log2 = ((q_est as f64) * (t_len as f64)).log2();
    if is_3di {
        // Under real-decoy calibrated 3Di/Joint EVD (`lambda = 0.037, K = 0.010`), pre-filter
        // direct candidates at pairwise E <= 0.50 (+1.0 bit, floored at 14.0 bits) ahead of exact
        // Stage-3 Kabsch 3D superposition so genuine short/mid-identity PDB templates survive.
        (area_log2 + 1.0_f64).max(14.0)
    } else {
        (area_log2 + 13.287_712_379_549_45_f64).max(25.0)
    }
}

#[inline]
pub(super) fn resolve_chain_header_and_tax<S: VaultStorage>(
    reader: &StructureVaultReader<S>,
    chain_ord: u32,
) -> (String, String, Option<u32>) {
    if let Some(seq_id) = SeqId::new(chain_ord) {
        let (acc, desc) = reader
            .metadata()
            .get_header(seq_id)
            .unwrap_or_else(|_| (format!("chain_{chain_ord}"), String::new()));
        let tid = reader.metadata().seq_tax_id(seq_id).map(TaxId::get);
        (acc, desc, tid)
    } else {
        (format!("chain_{chain_ord}"), String::new(), None)
    }
}

/// Cohesive specification for crate-internal projected-atom structural homology fallback search.
pub(crate) struct ProjectedStructuralSearchSpec<'a> {
    pub input: P3dStructuralQueryInput<'a>,
    pub projected_atoms: Option<&'a CompactedProjectedAtoms>,
    pub min_pct_id_3di: u8,
    pub limit: NonZeroU32,
    pub source_filter: P3dSourceFilter,
    pub dedup_by_protein: bool,
    pub seed_policy: crate::service::TemplateSeedPolicy,
}

/// Crate-internal extension trait exposing Kabsch/lDDT-verified 3D template evaluation using
/// pre-compacted frame-projected query seed atoms (`INV-3DI-SEED-KABSCH-VERIFY-1`) and always-on
/// MSA-PSSM Pass-2 remote template discovery on `.p3d.p1d` (`INV-TEMPLATE-PSSM-P1D-PASS2`).
pub(crate) trait StructureVaultProjectedSearchExt {
    fn search_3di_homologs_with_projected_atoms(
        &self,
        spec: &ProjectedStructuralSearchSpec<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;

    #[must_use]
    fn evaluate_direct_template_candidates_with_3di_and_atoms(
        &self,
        query_residues: &[Residue],
        query_3di: Option<&[State3Di]>,
        projected_atoms: Option<&CompactedProjectedAtoms>,
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto>;

    #[must_use]
    fn search_pssm_p1d_template_candidates(
        &self,
        spec: &super::pssm_p1d_templates::PssmP1dTemplateSearchSpec<'_>,
    ) -> Vec<super::pssm_p1d_templates::PssmP1dDiscoveredCandidate>;

    #[must_use]
    fn materialize_pssm_template_hits(
        &self,
        candidates: &[super::pssm_p1d_templates::PssmP1dDiscoveredCandidate],
        projected_atoms: Option<&CompactedProjectedAtoms>,
    ) -> Vec<P3dStructuralSearchHitDto>;
}

impl<S: VaultStorage> StructureVaultProjectedSearchExt for StructureVaultReader<S> {
    /// Three-stage structural homology search reusing pre-compacted frame-projected query 3D
    /// backbone atoms for Kabsch `TM-score` + `lDDT` verification (`INV-3DI-SEED-KABSCH-VERIFY-1`).
    fn search_3di_homologs_with_projected_atoms(
        &self,
        spec: &ProjectedStructuralSearchSpec<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let mut params =
            Structural3DiSearchParams::from_min_3di_and_limit(spec.min_pct_id_3di, spec.limit);
        params.dedup_by_protein = spec.dedup_by_protein;
        params.validate()?;
        let filter_ctx = P3dSearchFilterCtx {
            source_filter: spec.source_filter,
            ..P3dSearchFilterCtx::default()
        };
        let view = self.index_view();
        if view.chains().is_empty() {
            return Ok(Vec::new());
        }
        let mut resolved_chain_holder: Option<ResolvedP3dChain> = None;
        let Some(prep) = self.prepare_structural_query(
            spec.input,
            spec.seed_policy,
            &mut resolved_chain_holder,
        )?
        else {
            return Ok(Vec::new());
        };
        let projected_atoms = spec.projected_atoms;
        let p1d_view = self.companion_p1d().index_view();
        let candidates = self.stage1_prefilter_3di_candidates(
            &view,
            &p1d_view,
            &prep,
            filter_ctx,
            Stage1PrefilterOverrides::default(),
        );
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let stage2_hits = self.stage2_align_shortlisted_candidates(
            &Stage2AlignRequest {
                view: &view,
                p1d_view: &p1d_view,
                prep: &prep,
                params: &params,
                filter_ctx,
                has_3d_atoms: prep.query_frame.is_some() || projected_atoms.is_some(),
                cap_override: None,
            },
            candidates,
        );
        self.stage3_rank_and_assemble_hits(
            &view,
            &prep,
            projected_atoms,
            stage2_hits,
            &params,
            filter_ctx,
        )
    }

    /// 2-phase prefetched parallel direct template evaluator:
    /// - Phase 1: Rayon-parallel 1D+3Di alignment with bit-score pre-filtering (zero Section 5 I/O on failing candidates).
    /// - Phase 2: Offset-sorted batched `fetch_extents` + parallel Kabsch `TM-score`/`lDDT` superposition when `projected_atoms` is `Some`.
    fn evaluate_direct_template_candidates_with_3di_and_atoms(
        &self,
        query_residues: &[Residue],
        query_3di: Option<&[State3Di]>,
        projected_atoms: Option<&CompactedProjectedAtoms>,
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto> {
        if query_residues.is_empty() || candidate_cids.is_empty() {
            return Vec::new();
        }
        let view = self.index_view();
        let surviving = align_and_prefilter_direct_candidates(
            self,
            &view,
            query_residues,
            query_3di,
            candidate_cids,
        );
        if surviving.is_empty() {
            return Vec::new();
        }
        prefetch_and_superpose_direct_candidates(
            self,
            &view,
            projected_atoms.map(Query3dAtomsView::Compacted),
            surviving,
        )
    }

    fn search_pssm_p1d_template_candidates(
        &self,
        spec: &super::pssm_p1d_templates::PssmP1dTemplateSearchSpec<'_>,
    ) -> Vec<super::pssm_p1d_templates::PssmP1dDiscoveredCandidate> {
        super::pssm_p1d_templates::search_pssm_p1d_template_candidates_impl(self, spec)
    }

    fn materialize_pssm_template_hits(
        &self,
        candidates: &[super::pssm_p1d_templates::PssmP1dDiscoveredCandidate],
        projected_atoms: Option<&CompactedProjectedAtoms>,
    ) -> Vec<P3dStructuralSearchHitDto> {
        super::pssm_p1d_templates::materialize_pssm_template_hits_impl(
            self,
            candidates,
            projected_atoms,
        )
    }
}

/// Equivalence grouping mode for lossless deduplication of direct template candidates prior to
/// `align_joint_1d_3di_into_scratch` (`INV-L6-3DI-DEDUP-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum DirectDedupMode {
    /// `!has_real_3di && !target_aa.is_empty()` (`w_1d = 2, w_3di = 0`): DP and
    /// `finalize_joint_alignment` depend strictly on `(span_len, target_3di_len, target_aa)`.
    SequenceOnly1D = 0,
    /// `has_real_3di` (`w_1d = 1, w_3di = 2`) or empty `target_aa` (`w_1d = 0, w_3di = 2`):
    /// DP and `finalize_joint_alignment` depend on exact `(span_len, target_aa, target_3di)`.
    Joint1DAnd3Di = 1,
}

struct DirectCandidateGroup {
    mode: DirectDedupMode,
    span_len: u16,
    target_aa: Vec<Residue>,
    target_3di: Vec<State3Di>,
    w_1d: i32,
    w_3di: i32,
    members: Vec<(usize, P3dChainId)>,
}

#[inline]
fn fnv1a_direct_candidate_key(
    target_aa: &[Residue],
    target_3di: &[State3Di],
    mode: DirectDedupMode,
) -> u64 {
    let mut h = pvault_core::hash::Fnv1a64::new();
    for &r in target_aa {
        h.update_byte(r.as_u8());
    }
    h.update_byte(mode as u8);
    if mode == DirectDedupMode::Joint1DAnd3Di {
        for &s in target_3di {
            h.update_byte(s as u8);
        }
    } else {
        h.update_word(u64::try_from(target_3di.len()).unwrap_or(u64::MAX));
    }
    h.finish()
}

/// Unpacks candidate 3Di + optional 1D residues using hoisted views (`INV-L6-3DI-DEDUP-3`),
/// preserving bit-for-bit parity with `p3d.unpack_chain_3di` + `p3d.unpack_chain_residues`.
fn unpack_direct_candidate_from_views(
    view: &P3dPinnedIndexView<'_>,
    packed_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    cid: P3dChainId,
    scratch_3di: &mut Vec<State3Di>,
    scratch_aa: &mut Vec<Residue>,
) -> Option<u16> {
    let entry = view.chains().get(cid.get() as usize)?;
    let (s3di_slice, s3di_len) = view.chain_3di_packed(cid).ok()?;
    if s3di_len == 0 || !unpack_3di_5bit_into(s3di_slice, s3di_len, scratch_3di) {
        return None;
    }
    if scratch_3di.iter().all(|&s| s == State3Di::Unknown) {
        return None;
    }
    scratch_aa.clear();
    if let Some(table) = packed_table
        && let Ok((aa_slice, aa_len)) = table.chain_residues_packed(cid)
        && aa_len > 0
        && !unpack_residues_5bit_into(aa_slice, usize::from(aa_len), scratch_aa)
    {
        scratch_aa.clear();
    }
    Some(entry.span_len)
}

fn group_direct_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    has_real_3di: bool,
    candidate_cids: &[P3dChainId],
) -> Vec<DirectCandidateGroup> {
    let packed_table = p3d.packed_residue_table();
    let mut groups: Vec<DirectCandidateGroup> = Vec::with_capacity(candidate_cids.len().min(64));
    let mut buckets: HashMap<(DirectDedupMode, u16, u64), Vec<usize>> =
        HashMap::with_capacity(candidate_cids.len().min(64));
    let mut scratch_3di: Vec<State3Di> = Vec::new();
    let mut scratch_aa: Vec<Residue> = Vec::new();

    for (input_pos, &cid) in candidate_cids.iter().enumerate() {
        let Some(span_len) = unpack_direct_candidate_from_views(
            view,
            packed_table.as_ref(),
            cid,
            &mut scratch_3di,
            &mut scratch_aa,
        ) else {
            continue;
        };
        let (w_1d, w_3di, mode) = match (!scratch_aa.is_empty(), has_real_3di) {
            (true, true) => (1i32, 2i32, DirectDedupMode::Joint1DAnd3Di),
            (true, false) => (2i32, 0i32, DirectDedupMode::SequenceOnly1D),
            (false, _) => (0i32, 2i32, DirectDedupMode::Joint1DAnd3Di),
        };
        let hash = fnv1a_direct_candidate_key(&scratch_aa, &scratch_3di, mode);
        let bucket = buckets.entry((mode, span_len, hash)).or_default();
        if let Some(&g_idx) = bucket.iter().find(|&&g_idx| {
            let g = &groups[g_idx];
            g.mode == mode
                && g.span_len == span_len
                && g.target_3di.len() == scratch_3di.len()
                && g.target_aa.as_slice() == scratch_aa.as_slice()
                && (mode == DirectDedupMode::SequenceOnly1D
                    || g.target_3di.as_slice() == scratch_3di.as_slice())
        }) {
            groups[g_idx].members.push((input_pos, cid));
        } else {
            let g_idx = groups.len();
            bucket.push(g_idx);
            groups.push(DirectCandidateGroup {
                mode,
                span_len,
                target_aa: scratch_aa.clone(),
                target_3di: scratch_3di.clone(),
                w_1d,
                w_3di,
                members: vec![(input_pos, cid)],
            });
        }
    }
    groups
}

struct SurvivingDirectGroup {
    members: Vec<(usize, P3dChainId)>,
    aln: Joint3DiAlignment,
    ka: pvault_core::search::KarlinAltschulStats,
}

struct PositionedDirectHit {
    input_pos: usize,
    cid: P3dChainId,
    aln: Joint3DiAlignment,
    ka: pvault_core::search::KarlinAltschulStats,
}

fn align_and_prefilter_direct_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    query_residues: &[Residue],
    query_3di: Option<&[State3Di]>,
    candidate_cids: &[P3dChainId],
) -> Vec<(
    P3dChainId,
    Joint3DiAlignment,
    pvault_core::search::KarlinAltschulStats,
)> {
    let db_num_seqs = view.header().num_chains.max(1);
    let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
    let has_real_3di = query_3di.is_some_and(|s| s.len() == query_residues.len());
    let fallback_3di;
    let active_query_3di: &[State3Di] = if let Some(s3di) = query_3di
        && s3di.len() == query_residues.len()
    {
        s3di
    } else {
        fallback_3di = vec![State3Di::Unknown; query_residues.len()];
        &fallback_3di
    };
    let owned_bias = OwnedJointQueryCompBias::compute(
        query_residues,
        active_query_3di,
        1,
        2,
        CompositionBiasMode::LocalSlidingWindow20,
    );
    let full_bias = owned_bias.as_view();

    let groups = group_direct_candidates(p3d, view, has_real_3di, candidate_cids);
    let surviving_groups: Vec<SurvivingDirectGroup> = groups
        .into_par_iter()
        .filter_map(|group| {
            let weights = JointScoringWeights::from_weights(group.w_1d, group.w_3di);
            let group_bias = JointQueryCompBias {
                bias_1d: if group.w_1d > 0 {
                    full_bias.bias_1d
                } else {
                    &[]
                },
                bias_3di: if group.w_3di > 0 {
                    full_bias.bias_3di
                } else {
                    &[]
                },
            };
            let aln = with_tls_aligner_scratch(|scratch| {
                align_joint_1d_3di_with_scores_and_bias_into_scratch(
                    query_residues,
                    active_query_3di,
                    &group.target_aa,
                    &group.target_3di,
                    weights,
                    group_bias,
                    scratch,
                )
            });
            let lca = aln.alignment.as_ref()?;
            let ka_params = KarlinAltschulParams::for_joint_weights(group.w_1d, group.w_3di);
            let ka = Stage2KaCtx {
                query_len: query_len_u16,
                db_num_seqs,
                params: ka_params,
            }
            .compute_stats(aln.score, group.span_len);
            if !ka.bit_score.is_finite()
                || f64::from(ka.bit_score)
                    < min_direct_candidate_bit_score(
                        lca.aln_len.get(),
                        aln.cov_query,
                        group.span_len,
                        group.w_3di > 0,
                    )
            {
                return None;
            }
            Some(SurvivingDirectGroup {
                members: group.members,
                aln,
                ka,
            })
        })
        .collect();

    let total_hits: usize = surviving_groups.iter().map(|g| g.members.len()).sum();
    let mut positioned: Vec<PositionedDirectHit> = Vec::with_capacity(total_hits);
    for group in surviving_groups {
        if let Some((&(last_pos, last_cid), prefix)) = group.members.split_last() {
            for &(input_pos, cid) in prefix {
                positioned.push(PositionedDirectHit {
                    input_pos,
                    cid,
                    aln: group.aln.clone(),
                    ka: group.ka,
                });
            }
            positioned.push(PositionedDirectHit {
                input_pos: last_pos,
                cid: last_cid,
                aln: group.aln,
                ka: group.ka,
            });
        }
    }
    positioned.sort_unstable_by_key(|h| h.input_pos);
    positioned
        .into_iter()
        .map(|h| (h.cid, h.aln, h.ka))
        .collect()
}

fn prefetch_and_superpose_direct_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    query_atoms_view: Option<Query3dAtomsView<'_>>,
    surviving: Vec<(
        P3dChainId,
        Joint3DiAlignment,
        pvault_core::search::KarlinAltschulStats,
    )>,
) -> Vec<P3dStructuralSearchHitDto> {
    let soa = view.soa_3d();
    let chains = view.chains();
    let confs = view.confs();
    if query_atoms_view.is_some() {
        let mut prefetch_extents: Vec<ByteExtent> = surviving
            .iter()
            .filter(|(_, aln, _)| aln.aligned_pairs.len() >= 3)
            .filter_map(|(cid, _, _)| {
                chains
                    .get(cid.get() as usize)
                    .and_then(|e| confs.get(e.first_conf_id as usize))
                    .and_then(RawConformationEntry::frame_extent)
            })
            .collect();
        prefetch_extents.sort_unstable_by_key(|ext| ext.offset);
        let _ = p3d.storage().fetch_extents(&prefetch_extents);
    }

    surviving
        .into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(paired_q, paired_t, dense_pairs), (cid, aln, ka)| {
                let chain_ord = cid.get();
                let c_idx = chain_ord as usize;
                let entry = chains.get(c_idx)?;
                let prov = resolve_chain_dto_provenance(
                    &soa,
                    c_idx,
                    confs.get(entry.first_conf_id as usize),
                );
                let sup = p3d.evaluate_candidate_superposition(
                    cid,
                    query_atoms_view,
                    &aln,
                    paired_q,
                    paired_t,
                    dense_pairs,
                );
                let hdr = p3d.resolve_chain_header_and_tax(chain_ord);
                let sec = p3d.secondary_accession(cid).map(str::to_owned);
                build_stage3_hit_dto(Stage3HitParts {
                    chain_id: chain_ord,
                    span_len: entry.span_len,
                    hdr,
                    secondary_accession: sec,
                    prov,
                    ka: (ka.bit_score, ka.e_value),
                    aln,
                    sup,
                })
            },
        )
        .flatten()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;

    #[test]
    fn no_atom_sequence_only_3di_search_abstains_from_tm_score_and_fold_class() -> anyhow::Result<()>
    {
        let chain_seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let chain_res: Vec<Residue> = chain_seq_str
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); chain_res.len()];
        let atoms = synthesize_ideal_backbone(&chain_res, &angles);
        let frame0 = AnchoredTorsionFrame::from_cartesian(&chain_res, &atoms, None)?;
        let states_3di = extract_3di_sequence(&atoms);

        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("no_atom_tm.p3d");
        let mut writer = StructureVaultWriter::new();
        writer.add_chain(P3dChainInput {
            accession: "P99001".to_owned(),
            secondary_accession: None,
            description: "Synthetic test chain".to_owned(),
            tax_id: TaxId::new(9606),
            residues: chain_res.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(chain_res.len())?)
                .ok_or_else(|| anyhow::anyhow!("invalid span"))?,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 88,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        writer.finish(&p3d_path)?;

        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let mut query_res = chain_res.clone();
        query_res[10] = Residue::A;
        query_res[25] = Residue::A;

        let params = Structural3DiSearchParams {
            min_pct_id: 50,
            min_pct_id_3di: 0,
            min_cov: 50,
            significance_gate: Structural3DiSignificanceGate::Unfiltered,
            dedup_by_protein: false,
            limit: NonZeroU32::new(5).ok_or_else(|| anyhow::anyhow!("nonzero"))?,
        };
        let hits_1d = p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &query_res,
            },
            &params,
            P3dSearchFilterCtx::default(),
        )?;
        assert_eq!(hits_1d.len(), 1);
        assert!(hits_1d[0].pct_id_1d >= 90);
        assert_eq!(
            hits_1d[0].tm_score, None,
            "No-atom BySequenceOnly must abstain from fabricating tm_score"
        );
        assert_eq!(hits_1d[0].superposed_rmsd_angstroms, None);
        assert_eq!(hits_1d[0].lddt, None);
        assert_eq!(
            hits_1d[0].fold_similarity_class, None,
            "No-atom BySequenceOnly must abstain from fabricating fold_similarity_class"
        );
        assert_eq!(
            hits_1d[0].fold_probability, None,
            "No-atom BySequenceOnly must abstain from fabricating fold_probability"
        );

        // No-atom `BySequenceAnd3Di` also abstains cleanly from TM-score, fold_similarity_class & fold_probability.
        let mismatched_3di = vec![State3Di::Unknown; chain_res.len()];
        let hits_no_atoms = p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues: &chain_res,
                states_3di: &mismatched_3di,
                query_frame: None,
            },
            &params,
            P3dSearchFilterCtx::default(),
        )?;
        assert_eq!(hits_no_atoms.len(), 1);
        let hit = &hits_no_atoms[0];
        assert_eq!(hit.pct_id_3di, 0);
        assert_eq!(hit.pct_id_1d, 100);
        assert_eq!(hit.tm_score, None);
        assert_eq!(hit.superposed_rmsd_angstroms, None);
        assert_eq!(hit.lddt, None);
        assert_eq!(hit.fold_similarity_class, None);
        assert_eq!(hit.fold_probability, None);
        Ok(())
    }

    fn make_stage3_test_chain(
        accession: &str,
        description: &str,
        residues: Vec<Residue>,
        states_3di: Vec<State3Di>,
        state0_frame: AnchoredTorsionFrame,
    ) -> anyhow::Result<P3dChainInput> {
        let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?)
            .ok_or_else(|| anyhow::anyhow!("invalid span"))?;
        Ok(P3dChainInput {
            accession: accession.to_owned(),
            secondary_accession: None,
            description: description.to_owned(),
            tax_id: TaxId::new(9606),
            residues,
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
    }

    #[test]
    fn stage3_composite_rerank_promotes_true_3d_fold_over_non_superposing_decoy()
    -> anyhow::Result<()> {
        let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let chain_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let n = chain_res.len();
        let hairpin_angles: Vec<_> = (0..n)
            .map(|i| {
                if (26..32).contains(&i) {
                    (-120.0 * PI / 180.0, 130.0 * PI / 180.0, PI)
                } else {
                    (-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI)
                }
            })
            .collect();
        let query_atoms = synthesize_ideal_backbone(&chain_res, &hairpin_angles);
        let query_frame = AnchoredTorsionFrame::from_cartesian(&chain_res, &query_atoms, None)?;
        let query_3di = extract_3di_sequence(&query_atoms);

        let strand_angles = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); n];
        let decoy_atoms = synthesize_ideal_backbone(&chain_res, &strand_angles);
        let decoy_frame = AnchoredTorsionFrame::from_cartesian(&chain_res, &decoy_atoms, None)?;

        let mut homolog_res = chain_res.clone();
        for pos in (0..n).step_by(3) {
            homolog_res[pos] = Residue::A;
        }
        let homolog_frame = AnchoredTorsionFrame::from_cartesian(&homolog_res, &query_atoms, None)?;

        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("stage3_rerank.p3d");
        let mut writer = StructureVaultWriter::new();
        writer.add_chain(make_stage3_test_chain(
            "DECOY_HIGH_DP",
            "Extended strand decoy with high 1D+3Di DP",
            chain_res.clone(),
            query_3di.clone(),
            decoy_frame,
        )?)?;
        writer.add_chain(make_stage3_test_chain(
            "TRUE_3D_FOLD",
            "True 3D hairpin homolog with diverged 1D sequence",
            homolog_res,
            query_3di.clone(),
            homolog_frame,
        )?)?;
        writer.finish(&p3d_path)?;

        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let params = Structural3DiSearchParams {
            min_pct_id: 0,
            min_pct_id_3di: 0,
            min_cov: 0,
            significance_gate: Structural3DiSignificanceGate::Unfiltered,
            dedup_by_protein: false,
            limit: NonZeroU32::new(2).ok_or_else(|| anyhow::anyhow!("nonzero"))?,
        };
        let hits = p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues: &chain_res,
                states_3di: &query_3di,
                query_frame: Some(&query_frame),
            },
            &params,
            P3dSearchFilterCtx::default(),
        )?;
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].accession, "TRUE_3D_FOLD",
            "Stage-3 Foldseek structural bit score must rank TRUE_3D_FOLD above DECOY_HIGH_DP: {hits:#?}"
        );
        assert!(
            hits[0].alignment_score < hits[1].alignment_score,
            "fixture must verify TRUE_3D_FOLD had lower raw DP score than DECOY_HIGH_DP"
        );
        assert!(
            hits[0].tm_score.is_some_and(|tm| tm > 0.9) && hits[0].lddt.unwrap_or(0.0) > 0.9,
            "TRUE_3D_FOLD must superpose with high TM-score and lDDT"
        );
        assert_eq!(
            hits[0].fold_similarity_class,
            Some(FoldSimilarityClass::SameGlobalFold)
        );
        assert!(
            hits[1].tm_score.is_some_and(|tm| tm < 0.5),
            "extended strand decoy must score low TM-score"
        );
        assert_hits_match_pairwise_ka(
            &hits,
            u16::try_from(n)?,
            p3d.index_view().header().num_chains.max(1),
        );
        Ok(())
    }

    fn assert_hits_match_pairwise_ka(
        hits: &[P3dStructuralSearchHitDto],
        seq_len: u16,
        db_num_seqs: u64,
    ) {
        let ka_ctx = Stage2KaCtx {
            query_len: seq_len,
            db_num_seqs,
            params: KarlinAltschulParams::JOINT_3DI_1D_GAPPED,
        };
        for hit in hits {
            let expected = ka_ctx.compute_stats(hit.alignment_score, hit.span_len);
            assert!(
                (hit.e_value - expected.e_value).abs() <= expected.e_value.abs() * 1e-12 + 1e-300,
                "reported e_value ({}) must match pairwise KA db_num_seqs={} ({})",
                hit.e_value,
                db_num_seqs,
                expected.e_value
            );
            assert!(
                (hit.bit_score - expected.bit_score).abs() <= 1e-5,
                "reported bit_score ({}) must match pairwise KA ({})",
                hit.bit_score,
                expected.bit_score
            );
        }
    }

    #[test]
    fn stage2_ka_ctx_scales_monotonically_with_target_len_and_db_num_seqs() {
        let ctx_1x = Stage2KaCtx {
            query_len: 120,
            db_num_seqs: 1_000,
            params: KarlinAltschulParams::JOINT_3DI_1D_GAPPED,
        };
        let short_target = ctx_1x.compute_stats(480, 100);
        let long_target = ctx_1x.compute_stats(480, 1_000);
        assert!(
            long_target.e_value > short_target.e_value,
            "Foldseek pairwise KA must penalize longer unrelated targets: {} <= {}",
            long_target.e_value,
            short_target.e_value
        );
        assert!((short_target.bit_score - long_target.bit_score).abs() <= 1e-6);

        let ctx_10x = Stage2KaCtx {
            query_len: 120,
            db_num_seqs: 10_000,
            params: KarlinAltschulParams::JOINT_3DI_1D_GAPPED,
        };
        let scaled = ctx_10x.compute_stats(480, 150);
        let base = ctx_1x.compute_stats(480, 150);
        assert!(
            ((scaled.e_value / base.e_value) - 10.0).abs() < 1e-9,
            "pairwise KA must scale linearly with db_num_seqs"
        );
    }

    #[test]
    fn direct_candidate_dedup_preserves_exact_order_and_mode_parity() -> anyhow::Result<()> {
        let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let seq_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let n = seq_res.len();
        let helix_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); n];
        let strand_angles = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); n];
        let helix_atoms = synthesize_ideal_backbone(&seq_res, &helix_angles);
        let strand_atoms = synthesize_ideal_backbone(&seq_res, &strand_angles);
        let helix_frame = AnchoredTorsionFrame::from_cartesian(&seq_res, &helix_atoms, None)?;
        let strand_frame = AnchoredTorsionFrame::from_cartesian(&seq_res, &strand_atoms, None)?;
        let helix_3di = extract_3di_sequence(&helix_atoms);
        let mut perturbed_3di = helix_3di.clone();
        for s in perturbed_3di.iter_mut().step_by(5) {
            *s = if *s == State3Di::S0 {
                State3Di::S10
            } else {
                State3Di::S0
            };
        }
        assert_ne!(
            helix_3di, perturbed_3di,
            "fixture requires distinct 3Di states for identical AA sequences"
        );
        let all_unknown_3di = vec![State3Di::Unknown; n];

        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("dedup_direct.p3d");
        let mut writer = StructureVaultWriter::new();
        writer.add_chain(make_stage3_test_chain(
            "1DUP_A",
            "1DUP_A",
            seq_res.clone(),
            helix_3di.clone(),
            helix_frame.clone(),
        )?)?;
        writer.add_chain(make_stage3_test_chain(
            "1DUP_B",
            "1DUP_B",
            seq_res.clone(),
            perturbed_3di,
            strand_frame,
        )?)?;
        writer.add_chain(make_stage3_test_chain(
            "1DUP_C",
            "1DUP_C",
            seq_res.clone(),
            helix_3di.clone(),
            helix_frame.clone(),
        )?)?;
        writer.add_chain(make_stage3_test_chain(
            "1UNK_A",
            "1UNK_A",
            seq_res.clone(),
            all_unknown_3di,
            helix_frame,
        )?)?;
        writer.finish(&p3d_path)?;

        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let view = p3d.index_view();
        let c0 = P3dChainId::new(0).ok_or_else(|| anyhow::anyhow!("cid 0"))?;
        let c1 = P3dChainId::new(1).ok_or_else(|| anyhow::anyhow!("cid 1"))?;
        let c2 = P3dChainId::new(2).ok_or_else(|| anyhow::anyhow!("cid 2"))?;
        let c3 = P3dChainId::new(3).ok_or_else(|| anyhow::anyhow!("cid 3"))?;
        // Include duplicate cid and all-Unknown chain in arbitrary order.
        let cids = [c2, c3, c1, c0, c2];

        // Mode 1 (`query_3di == None`): c0, c1, c2 collapse into a single SequenceOnly1D group;
        // c3 (all-Unknown) is dropped; output preserves exact input order `[c2, c1, c0, c2]`.
        let groups_1d = group_direct_candidates(&p3d, &view, false, &cids);
        assert_eq!(groups_1d.len(), 1);
        let hits_1d = align_and_prefilter_direct_candidates(&p3d, &view, &seq_res, None, &cids);
        let hit_cids_1d: Vec<P3dChainId> = hits_1d.iter().map(|(cid, _, _)| *cid).collect();
        assert_eq!(hit_cids_1d, vec![c2, c1, c0, c2]);
        for (_, aln, ka) in &hits_1d[1..] {
            assert_eq!(aln.score, hits_1d[0].1.score);
            assert_eq!(aln.pct_id_1d, hits_1d[0].1.pct_id_1d);
            assert_eq!(aln.pct_id_3di, hits_1d[0].1.pct_id_3di);
            assert_eq!(ka.bit_score.to_bits(), hits_1d[0].2.bit_score.to_bits());
        }

        // Mode 2 (`query_3di == Some(helix_3di)`): c0 & c2 merge, while c1 (strand 3Di) stays separate!
        let groups_joint = group_direct_candidates(&p3d, &view, true, &cids);
        assert_eq!(groups_joint.len(), 2);
        let hits_joint =
            align_and_prefilter_direct_candidates(&p3d, &view, &seq_res, Some(&helix_3di), &cids);
        let hit_cids_joint: Vec<P3dChainId> = hits_joint.iter().map(|(cid, _, _)| *cid).collect();
        assert_eq!(hit_cids_joint, vec![c2, c1, c0, c2]);
        assert_eq!(hits_joint[0].1.score, hits_joint[2].1.score);
        assert_eq!(hits_joint[0].1.score, hits_joint[3].1.score);
        assert!(
            hits_joint[0].1.score > hits_joint[1].1.score,
            "helix-vs-helix joint 1D+3Di score ({}) must exceed helix-vs-strand ({})",
            hits_joint[0].1.score,
            hits_joint[1].1.score
        );
        Ok(())
    }

    #[test]
    fn fnv1a_direct_candidate_key_preserves_legacy_whole_word_and_joint_vectors() {
        let aa: Vec<Residue> = b"ACDEFGH"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let s3di = vec![
            State3Di::S0,
            State3Di::S5,
            State3Di::S11,
            State3Di::S14,
            State3Di::S19,
        ];
        let manual = |mode: DirectDedupMode| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &r in &aa {
                h ^= u64::from(r.as_u8());
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h ^= u64::from(mode as u8);
            h = h.wrapping_mul(0x0100_0000_01b3);
            if mode == DirectDedupMode::Joint1DAnd3Di {
                for &s in &s3di {
                    h ^= u64::from(s as u8);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            } else {
                h ^= s3di.len() as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        assert_eq!(
            fnv1a_direct_candidate_key(&aa, &s3di, DirectDedupMode::Joint1DAnd3Di),
            manual(DirectDedupMode::Joint1DAnd3Di)
        );
        assert_eq!(
            fnv1a_direct_candidate_key(&aa, &s3di, DirectDedupMode::SequenceOnly1D),
            manual(DirectDedupMode::SequenceOnly1D)
        );
    }

    fn synth_helix_frame_and_3di(
        seq: &[Residue],
    ) -> anyhow::Result<(AnchoredTorsionFrame, Vec<State3Di>)> {
        let angles = vec![(-57.0_f32.to_radians(), -47.0_f32.to_radians(), PI); seq.len()];
        let atoms = synthesize_ideal_backbone(seq, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None)?;
        let states = extract_3di_sequence(&atoms);
        Ok((frame, states))
    }

    #[test]
    fn stage2_dedup_precheck_admits_fallback_chain_when_first_fails_cutoff_and_skips_after_pass()
    -> anyhow::Result<()> {
        let query_seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let n = query_seq.len();
        let (helix_frame, helix_3di) = synth_helix_frame_and_3di(&query_seq)?;

        // Short fragment (16 aa < 50% query coverage of 50 aa) of the SAME protein `P04637`,
        // followed by two full-length 50-aa chains of `P04637`.
        let short_seq = query_seq[..16].to_vec();
        let (short_frame, short_3di) = synth_helix_frame_and_3di(&short_seq)?;

        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("stage2_dedup_precheck.p3d");
        let mut writer = StructureVaultWriter::new();
        writer.add_chain(make_stage3_test_chain(
            "1AAA_A",
            "P04637",
            short_seq,
            short_3di,
            short_frame,
        )?)?;
        for acc in ["1BBB_A", "1CCC_A"] {
            writer.add_chain(make_stage3_test_chain(
                acc,
                "P04637",
                query_seq.clone(),
                helix_3di.clone(),
                helix_frame.clone(),
            )?)?;
        }
        writer.finish(&p3d_path)?;

        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let view = p3d.index_view();
        let p1d_view = p3d.companion_p1d().index_view();
        let query_bias = OwnedJointQueryCompBias::compute(
            &query_seq,
            &helix_3di,
            1,
            2,
            CompositionBiasMode::LocalSlidingWindow20,
        );
        let prep = PreparedStructuralQuery {
            query_aa: Cow::Borrowed(&query_seq),
            query_3di: Cow::Borrowed(&helix_3di),
            query_frame: None,
            use_1d: true,
            has_real_query_3di: true,
            w_1d: 1,
            w_3di: 2,
            query_bias,
        };
        let params = Structural3DiSearchParams {
            min_pct_id: 0,
            min_pct_id_3di: 0,
            min_cov: 80,
            significance_gate: Structural3DiSignificanceGate::Unfiltered,
            dedup_by_protein: true,
            limit: NonZeroU32::new(10).expect("non-zero"),
        };
        let trace_ctx = Stage2TraceCtx {
            view: &view,
            p1d_view: &p1d_view,
            prep: &prep,
            params: &params,
            filter_ctx: P3dSearchFilterCtx::default(),
            ka_ctx: Stage2KaCtx {
                query_len: u16::try_from(n)?,
                db_num_seqs: 3,
                params: KarlinAltschulParams::for_joint_weights(1, 2),
            },
            stage2_max_ev: None,
            cap: 10,
            has_positive_cutoff: true,
        };
        // Feed chain 0 (short, fails 80% cov cutoff) BEFORE chain 1 (passes) and chain 2 (duplicate).
        let scored = vec![
            (0usize, JointDpScore(100), 50.0, 1e-6),
            (1usize, JointDpScore(90), 45.0, 1e-5),
            (2usize, JointDpScore(80), 40.0, 1e-4),
        ];
        let traced = p3d.trace_stage2_ranked_candidates(&trace_ctx, scored);
        let traced_ids: Vec<usize> = traced.iter().map(|(idx, _)| *idx).collect();
        assert_eq!(
            traced_ids,
            vec![1],
            "chain 0 failure must not poison dedup for chain 1, and chain 2 must be skipped"
        );
        Ok(())
    }

    #[test]
    fn lane_g_tm_score_query_compacted_multidomain_and_abstention() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("tmq.p3d");
        let n_target = 40usize;
        let target_seq = vec![Residue::A; n_target];
        let target_atoms =
            synthesize_ideal_backbone(&target_seq, &[(-1.0, -0.8, core::f32::consts::PI); 40]);
        let target_frame = AnchoredTorsionFrame::from_cartesian(&target_seq, &target_atoms, None)?;
        let target_3di = vec![State3Di::from_u8(17).expect("state"); n_target];

        let mut pw = StructureVaultWriter::new();
        pw.add_chain(P3dChainInput {
            accession: "1DOM_A".to_owned(),
            secondary_accession: None,
            description: "single domain 40aa".to_owned(),
            tax_id: None,
            residues: target_seq.clone(),
            span: CanonicalSpan0::from_raw(0, 40).expect("span"),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 95,
            col1_worst_quality_q: 95,
            states_3di: target_3di,
            state0_frame: target_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        pw.finish(&p3d_path)?;
        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let cid = P3dChainId::new(0).expect("cid");
        let pairs: Vec<(u16, u16)> = (0..40u16).map(|i| (i, i)).collect();
        let (mut pq, mut pt, mut dp) = (Vec::new(), Vec::new(), Vec::new());

        // 1. Equal length (L_query = 40 == L_target = 40): tm_score_query == tm_score (~1.0).
        let out_eq = evaluate_aligned_pair_superposition(
            &p3d,
            cid,
            Some(Query3dAtomsView::Dense(&target_atoms)),
            &pairs,
            &mut pq,
            &mut pt,
            &mut dp,
        );
        let f_eq = out_eq.to_dto_fields();
        assert!(f_eq.tm_score.is_some_and(|v| v > 0.99));
        assert_eq!(f_eq.tm_score, f_eq.tm_score_query);

        // 2. Multi-domain Dense query (L_query = 160 > L_target = 40): tm_score ~ 1.0, tm_score_query ~ 0.25.
        let mut long_atoms = target_atoms.clone();
        long_atoms.extend_from_slice(&target_atoms);
        long_atoms.extend_from_slice(&target_atoms);
        long_atoms.extend_from_slice(&target_atoms);
        let out_dense_multi = evaluate_aligned_pair_superposition(
            &p3d,
            cid,
            Some(Query3dAtomsView::Dense(&long_atoms)),
            &pairs,
            &mut pq,
            &mut pt,
            &mut dp,
        );
        let f_multi = out_dense_multi.to_dto_fields();
        assert!(f_multi.tm_score.is_some_and(|v| v > 0.99));
        assert!(
            f_multi.tm_score_query.is_some_and(|v| v > 0.20 && v < 0.30),
            "160aa query matching 40aa target must normalize tm_score_query by 160 (got {:?})",
            f_multi.tm_score_query
        );

        // 3. CompactedProjectedAtoms (dense_atoms.len() == 40 == L_target, but query_to_dense.len() == 160):
        //    MUST normalize tm_score_query by full query length 160, NOT dense_atoms.len() == 40!
        let mut q2d = vec![None; 160];
        for (i, slot) in q2d.iter_mut().enumerate().take(40) {
            *slot = Some(u16::try_from(i).expect("u16"));
        }
        let compacted = CompactedProjectedAtoms {
            dense_atoms: target_atoms.clone(),
            query_to_dense: q2d,
        };
        let out_comp = evaluate_aligned_pair_superposition(
            &p3d,
            cid,
            Some(Query3dAtomsView::Compacted(&compacted)),
            &pairs,
            &mut pq,
            &mut pt,
            &mut dp,
        );
        let f_comp = out_comp.to_dto_fields();
        assert_eq!(
            f_comp.tm_score_query, f_multi.tm_score_query,
            "CompactedProjectedAtoms must normalize tm_score_query strictly by query_to_dense.len() (160), not dense_atoms.len() (40)"
        );

        // 4. Absent 3D query coordinates: strict abstention (tm_score == None && tm_score_query == None).
        let out_none =
            evaluate_aligned_pair_superposition(&p3d, cid, None, &pairs, &mut pq, &mut pt, &mut dp);
        let f_none = out_none.to_dto_fields();
        assert_eq!(f_none.tm_score, None);
        assert_eq!(f_none.tm_score_query, None);
        assert_eq!(f_none.fold_probability, None);
        Ok(())
    }

    #[test]
    fn stage3_dedup_by_protein_preserves_best_experimental_pdb_alongside_afdb() -> anyhow::Result<()>
    {
        let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let chain_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let (frame, states_3di) = synth_helix_frame_and_3di(&chain_res)?;
        let mut pdb2_res = chain_res.clone();
        pdb2_res[5] = Residue::A;
        pdb2_res[15] = Residue::A;
        let (pdb2_frame, pdb2_3di) = synth_helix_frame_and_3di(&pdb2_res)?;

        let dir = tempfile::tempdir()?;
        let p3d_path = dir.path().join("stage3_modality_dedup.p3d");
        let mut writer = StructureVaultWriter::new();
        let mk = |acc: &str,
                  sec: Option<&str>,
                  src: StructureSource,
                  res: Vec<Residue>,
                  s3di: Vec<State3Di>,
                  fr: AnchoredTorsionFrame|
         -> anyhow::Result<P3dChainInput> {
            let mut ch = make_stage3_test_chain(acc, acc, res, s3di, fr)?;
            ch.secondary_accession = sec.map(str::to_owned);
            ch.source = src;
            Ok(ch)
        };
        // Same canonical protein `Q8IXY8`: 1 AFDB self-hit + 2 experimental PDB chains.
        writer.add_chain(mk(
            "AF-Q8IXY8-F1",
            Some("Q8IXY8"),
            StructureSource::AfdbSwissProt,
            chain_res.clone(),
            states_3di.clone(),
            frame.clone(),
        )?)?;
        writer.add_chain(mk(
            "8J07_S",
            Some("Q8IXY8"),
            StructureSource::WwPdb,
            chain_res.clone(),
            states_3di.clone(),
            frame.clone(),
        )?)?;
        writer.add_chain(mk(
            "8J07_T",
            Some("Q8IXY8"),
            StructureSource::WwPdb,
            pdb2_res,
            pdb2_3di,
            pdb2_frame,
        )?)?;
        writer.finish(&p3d_path)?;

        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let params = Structural3DiSearchParams {
            min_pct_id: 0,
            min_pct_id_3di: 0,
            min_cov: 0,
            significance_gate: Structural3DiSignificanceGate::FoldseekDefault,
            dedup_by_protein: true,
            limit: NonZeroU32::new(10).expect("nonzero"),
        };
        let hits = p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues: &chain_res,
                states_3di: &states_3di,
                query_frame: Some(&frame),
            },
            &params,
            P3dSearchFilterCtx::default(),
        )?;
        let accs: Vec<&str> = hits.iter().map(|h| h.accession.as_str()).collect();
        assert_eq!(
            hits.len(),
            2,
            "dedup_by_protein must preserve 1 AFDB + 1 best experimental PDB while collapsing duplicate PDB chains; got {accs:?}"
        );
        assert!(accs.contains(&"AF-Q8IXY8-F1"));
        assert!(accs.contains(&"8J07_S"));
        assert!(!accs.contains(&"8J07_T"));
        for h in &hits {
            let tm = h.tm_score.expect("superposed tm_score");
            assert_eq!(
                h.fold_probability,
                Some(compute_same_fold_probability(tm)),
                "fold_probability must match compute_same_fold_probability(tm_score)"
            );
        }
        Ok(())
    }

    #[test]
    fn significance_gate_foldseek_default_rescue_explicit_override_and_validation() {
        let def = Structural3DiSignificanceGate::FoldseekDefault;
        assert!(def.has_cutoff());
        assert_eq!(
            def.stage2_max_e_value(true),
            Some(DEFAULT_3DI_TM_RESCUE_MAX_E_VALUE)
        );
        assert_eq!(def.stage2_max_e_value(false), Some(DEFAULT_3DI_MAX_E_VALUE));
        // E <= 10.0 passes regardless of TM-score.
        assert!(def.accepts_stage3_hit(5.07, Some(0.563)));
        assert!(def.accepts_stage3_hit(10.0, Some(0.20)));
        assert!(def.accepts_stage3_hit(10.0, None));
        // E > 10.0 with TM < 0.50 or None is dropped.
        assert!(!def.accepts_stage3_hit(129.0, Some(0.43)));
        assert!(!def.accepts_stage3_hit(354_103.0, Some(0.10)));
        assert!(!def.accepts_stage3_hit(10.01, None));
        assert!(!def.accepts_stage3_hit(f64::NAN, None));
        assert!(!def.accepts_stage3_hit(f64::INFINITY, Some(0.49)));
        // E in (10.0, 100.0] with TM >= 0.50 (SameGlobalFold) is rescued!
        assert!(def.accepts_stage3_hit(25.0, Some(0.50)));
        assert!(def.accepts_stage3_hit(85.0, Some(0.62)));
        assert!(def.accepts_stage3_hit(100.0, Some(0.55)));
        assert!(!def.accepts_stage3_hit(25.0, Some(f32::NAN)));
        // Extreme E > 100.0 coiled-coil/collagen single-helix artifacts (e.g. E=245,000, TM=0.58)
        // are rejected even if a short helix superposes at TM >= 0.50!
        assert!(!def.accepts_stage3_hit(100.01, Some(0.58)));
        assert!(!def.accepts_stage3_hit(245_000.0, Some(0.583)));
        assert!(!def.accepts_stage3_hit(f64::NAN, Some(0.80)));

        // ExplicitMaxEValue enforces strict E-value cap with NO TM-score rescue override.
        let strict = Structural3DiSignificanceGate::from_user_max_e_value(Some(1e-3));
        assert_eq!(strict.stage2_max_e_value(true), Some(1e-3));
        assert_eq!(strict.stage2_max_e_value(false), Some(1e-3));
        assert!(strict.accepts_stage3_hit(1e-4, Some(0.20)));
        assert!(!strict.accepts_stage3_hit(0.5, Some(0.95)));
        assert!(!strict.accepts_stage3_hit(f64::NAN, Some(0.99)));

        // Unfiltered accepts everything.
        let unfilt = Structural3DiSignificanceGate::Unfiltered;
        assert!(!unfilt.has_cutoff());
        assert_eq!(unfilt.stage2_max_e_value(true), None);
        assert_eq!(unfilt.stage2_max_e_value(false), None);
        assert!(unfilt.accepts_stage3_hit(1e9, None));

        // Validation rejects NaN, Inf, and negative explicit cutoffs.
        assert!(
            Structural3DiSignificanceGate::ExplicitMaxEValue(0.0)
                .validate()
                .is_ok()
        );
        assert!(
            Structural3DiSignificanceGate::ExplicitMaxEValue(-1.0)
                .validate()
                .is_err()
        );
        assert!(
            Structural3DiSignificanceGate::ExplicitMaxEValue(f64::NAN)
                .validate()
                .is_err()
        );
        assert!(
            Structural3DiSignificanceGate::ExplicitMaxEValue(f64::INFINITY)
                .validate()
                .is_err()
        );
    }
}
