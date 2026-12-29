//! Structural Template Resolution, Quaternary Complex Boosting & `.cif` Emission (`pvault_query::service::colabfold::templates`).

use super::super::VaultService;
use super::template_resolver::{
    PdbTemplateId, SeqHashProbePolicy, UniqueSeqCandidateBuffer, UniqueSeqKey,
    extend_buf_with_seq_hash_candidates, render_multichain_mmcif_with_metadata,
};
use super::{
    ChainStructuralHitCsr, ChainTemplateArtifacts, MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN,
    MAX_COLABFOLD_M8_HITS_PER_CHAIN, MAX_DIRECT_MEMBER_TEMPLATE_PROBES, RenderedCifEntry,
    TemplateSeedPolicy,
};
use crate::colabfold::{
    ColabFoldChainPlan, ColabFoldTemplateMode, ParsedFastaChain, SynthesizedMsaBundle,
};
use crate::reader::StructureVaultSearchExt;
use crate::reader::pssm_p1d_templates::{
    MAX_PSSM_MODE1_FALLBACK_E_VALUE, PssmP1dDiscoveredCandidate, PssmP1dSearchConfig,
    PssmP1dTemplateSearchSpec,
};
use crate::reader::search::TransitiveClusterHit;
use crate::reader::search_3di::{
    CompactedProjectedAtoms, ProjectedStructuralSearchSpec, StructureVaultProjectedSearchExt,
    SubsequenceP1dSearchSpec, resolve_canonical_3di_protein_key_from_parts,
};
use core::fmt::Write as _;
use pvault_3d::export::{ExportTempFactorTrack, MmcifChainSliceSpec};
use pvault_3d::metrics::{FoldSimilarityClass, compute_kabsch_tm_score_normalized};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_core::types::{
    ConstructSpan1, ExperimentalResolution, ModelAtomSpan1, P3dChainId, Residue, SeqHash64,
    StructureReleaseDate, StructureSource, decode_modality_scalar_quality,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dSourceFilter, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, StructureVaultReader,
};
use rayon::prelude::*;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::sync::Arc;

/// Visit outcome returned by `.p3djoin` cluster-chain callbacks.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum P3dJoinChainVisit {
    Skip,
    Added,
    ReachedLimit,
}

/// Primary direct `.p3d` candidate buffer budget (distinct `(seq_hash64, span_len)` slots)
/// before evaluating Kabsch-verified 1D+3Di alignments (`INV-TEMPLATE-P3DJOIN-CLUSTER-PROBE-3`).
const MAX_DIRECT_TEMPLATE_CANDIDATES: usize = 160;
/// Minimum distinct candidate proteins from direct + PSSM discovery below which the bounded
/// full-vault `3Di` structural fallback (`search_3di_homologs_with_projected_atoms`) activates
/// (`INV-CF-TPL300-BOUNDED-FALLBACK-4`). Decoupled from [`MAX_COLABFOLD_M8_HITS_PER_CHAIN`] (`300`)
/// so well-covered queries incur `0 ms` extra 3Di scan overhead.
pub(super) const TEMPLATE_3DI_FALLBACK_MIN_DISTINCT_PROTEINS: usize = 50;
/// Bounded candidate limit passed to `search_3di_homologs_with_projected_atoms` when the 3Di
/// fallback activates (`INV-CF-TPL300-BOUNDED-FALLBACK-4`).
pub(super) const TEMPLATE_3DI_FALLBACK_LIMIT: u32 = 64;
/// Maximum matched `.pvault` clusters probed via `.p3djoin` v10 `clusters_with_3d` / `cluster_pdb_entries`.
const MAX_P3DJOIN_CLUSTER_PROBES: usize = 512;
/// Maximum matched `.pvault` clusters harvested via `.p3djoin` v10 into Stage-1 PSSM Local SW
/// template evaluation (`O(1)` `RoaringBitmap` check per cluster, `< 0.3 ms` total).
const MAX_PSSM_P3DJOIN_CLUSTER_HARVEST: usize = 4_096;
/// Maximum distinct `.p3djoin` experimental PDB chains harvested into Stage-1 PSSM Local SW.
const MAX_PSSM_P3DJOIN_HARVEST_CIDS: usize = 2_048;
/// Maximum distinct chains pulled from a single matched `.pvault` cluster via `.p3djoin`.
const MAX_P3DJOIN_CHAINS_PER_CLUSTER: usize = 2;
/// Bounded scan cap per cluster on legacy `seq_to_chain` fallback when `cluster_pdb_index` is absent
/// or `source_filter == AllSources`.
const MAX_SEQ_TO_CHAIN_SCAN_PER_CLUSTER: usize = 64;

/// Homology-gated (`>= 50%` 1D identity, `>= 70%` query coverage) `3Di` + 3D structural seed projected
/// from `ModelAtom` into `Construct` coordinates via [`pvault_core::types::FrameProjection`]
/// (`INV-3DI-SEED-PROJECTION-1`, `INV-3DI-SEED-KABSCH-VERIFY-1`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ProjectedQuery3DiSeed {
    states_3di: Vec<pvault_core::types::State3Di>,
    projected_atoms: Option<CompactedProjectedAtoms>,
}

enum SeedProjection {
    Identity(usize),
    Frame(
        pvault_core::types::FrameProjection<
            pvault_core::types::ModelAtom,
            pvault_core::types::Construct,
        >,
    ),
}

impl SeedProjection {
    #[inline]
    fn project_back_0based_index(&self, q_idx: usize) -> Option<usize> {
        match self {
            Self::Identity(len) => (q_idx < *len).then_some(q_idx),
            Self::Frame(proj) => proj
                .project_back_raw_0based(q_idx)
                .map(pvault_core::types::Pos0::as_usize),
        }
    }
}

struct WinningProjectedSeed {
    key: ProjectedSeedRankKey,
    cid: P3dChainId,
    seed_aa: Vec<Residue>,
    states_3di: Vec<pvault_core::types::State3Di>,
    proj: SeedProjection,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ProjectedSeedRankKey {
    matches_1d: usize,
    aligned_pairs: usize,
    is_experimental: bool,
    inv_chain_id: core::cmp::Reverse<u32>,
}

fn count_residue_multiset(seq: &[Residue]) -> [u32; 32] {
    let mut counts = [0u32; 32];
    for &r in seq {
        if let Some(slot) = counts.get_mut(r.as_usize()) {
            *slot += 1;
        }
    }
    counts
}

fn residue_multiset_upper_matches(seq: &[Residue], query_counts: &[u32; 32]) -> usize {
    let mut rem = *query_counts;
    let mut upper = 0usize;
    for &r in seq {
        if let Some(slot) = rem.get_mut(r.as_usize())
            && *slot > 0
        {
            *slot -= 1;
            upper += 1;
        }
    }
    upper
}

impl ProjectedQuery3DiSeed {
    #[inline]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[pvault_core::types::State3Di] {
        &self.states_3di
    }

    #[inline]
    #[must_use]
    pub(crate) fn projected_atoms(&self) -> Option<&CompactedProjectedAtoms> {
        self.projected_atoms.as_ref()
    }

    fn collect_ordered_seed_candidates(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_len: usize,
        min_aligned: usize,
        candidate_cids: impl IntoIterator<Item = P3dChainId>,
    ) -> Vec<(bool, bool, P3dChainId, usize)> {
        let p3d_view = p3d.index_view();
        let chains = p3d_view.chains();
        let soa = p3d_view.soa_3d();
        let mut seen = HashSet::new();
        let mut ordered_cids: Vec<(bool, bool, P3dChainId, usize)> = Vec::new();
        for cid in candidate_cids {
            if !seen.insert(cid) {
                continue;
            }
            let c_idx = cid.get() as usize;
            let Some(entry) = chains.get(c_idx) else {
                continue;
            };
            let span_len = entry.span_len as usize;
            if span_len < min_aligned {
                continue;
            }
            let is_experimental = soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental);
            ordered_cids.push((span_len == q_len, is_experimental, cid, span_len));
        }
        // Evaluate exact-length experimental candidates with lowest `cid` first so exact
        // `BySeqHash` matches hit `SeedProjection::Identity` and immediately prune the rest.
        ordered_cids.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.get().cmp(&b.2.get()))
        });
        ordered_cids
    }

    pub(crate) fn select_best(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        candidate_cids: impl IntoIterator<Item = P3dChainId>,
    ) -> Option<Self> {
        let q_len = query_residues.len();
        if q_len == 0 {
            return None;
        }
        let min_aligned = (q_len * 70).div_ceil(100);
        let query_counts = count_residue_multiset(query_residues);
        let ordered_cids =
            Self::collect_ordered_seed_candidates(p3d, q_len, min_aligned, candidate_cids);

        let mut best: Option<WinningProjectedSeed> = None;
        let mut deferred_non_exact: Vec<(ProjectedSeedRankKey, P3dChainId, bool, Vec<Residue>)> =
            Vec::new();

        for (_, is_experimental, cid, span_len) in ordered_cids {
            let max_pairs = span_len.min(q_len);
            let max_key = ProjectedSeedRankKey {
                matches_1d: max_pairs,
                aligned_pairs: max_pairs,
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            };
            if best.as_ref().is_some_and(|w| w.key >= max_key) {
                continue;
            }
            let Ok(seed_aa) = p3d.unpack_chain_residues(cid) else {
                continue;
            };
            if seed_aa.len() < min_aligned {
                continue;
            }
            if seed_aa.as_slice() == query_residues {
                if let Some(cand) =
                    Self::evaluate_exact_seed_candidate(p3d, cid, is_experimental, seed_aa, q_len)
                    && best.as_ref().is_none_or(|w| cand.key > w.key)
                {
                    best = Some(cand);
                }
                continue;
            }
            let upper_matches = residue_multiset_upper_matches(&seed_aa, &query_counts);
            let comp_key = ProjectedSeedRankKey {
                matches_1d: upper_matches,
                aligned_pairs: seed_aa.len().min(q_len),
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            };
            if upper_matches * 100 < min_aligned * 50
                || best.as_ref().is_some_and(|w| w.key >= comp_key)
            {
                continue;
            }
            deferred_non_exact.push((comp_key, cid, is_experimental, seed_aa));
        }

        deferred_non_exact.sort_unstable_by_key(|a| core::cmp::Reverse(a.0));
        for (comp_key, cid, is_experimental, seed_aa) in deferred_non_exact {
            if best.as_ref().is_some_and(|w| w.key >= comp_key) {
                continue;
            }
            if let Some(cand) =
                Self::evaluate_seed_candidate(p3d, cid, is_experimental, seed_aa, query_residues)
                && best.as_ref().is_none_or(|w| cand.key > w.key)
            {
                best = Some(cand);
            }
        }
        best.map(|winner| {
            let projected_atoms = Self::project_seed_atoms_once(
                p3d,
                winner.cid,
                &winner.seed_aa,
                &winner.proj,
                q_len,
            );
            Self {
                states_3di: winner.states_3di,
                projected_atoms,
            }
        })
    }

    fn evaluate_exact_seed_candidate(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        cid: P3dChainId,
        is_experimental: bool,
        seed_aa: Vec<Residue>,
        q_len: usize,
    ) -> Option<WinningProjectedSeed> {
        let seed_3di = p3d.unpack_chain_3di(cid).ok()?;
        if seed_3di.len() != q_len {
            return None;
        }
        Some(WinningProjectedSeed {
            key: ProjectedSeedRankKey {
                matches_1d: q_len,
                aligned_pairs: q_len,
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            },
            cid,
            seed_aa,
            states_3di: seed_3di,
            proj: SeedProjection::Identity(q_len),
        })
    }

    fn evaluate_seed_candidate(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        cid: P3dChainId,
        is_experimental: bool,
        seed_aa: Vec<Residue>,
        query_residues: &[Residue],
    ) -> Option<WinningProjectedSeed> {
        let proj = pvault_core::types::FrameProjection::<
            pvault_core::types::ModelAtom,
            pvault_core::types::Construct,
        >::build(&seed_aa, query_residues);
        let aligned_pairs = proj.aligned_pair_count();
        if aligned_pairs == 0 || (aligned_pairs * 100) / query_residues.len() < 70 {
            return None;
        }
        let mut matches_1d = 0usize;
        for (q_idx, &q_aa) in query_residues.iter().enumerate() {
            if let Some(atom_pos) = proj.project_back_raw_0based(q_idx)
                && seed_aa[atom_pos.as_usize()] == q_aa
            {
                matches_1d += 1;
            }
        }
        if (matches_1d * 100) / aligned_pairs < 50 {
            return None;
        }
        let seed_3di = p3d.unpack_chain_3di(cid).ok()?;
        if seed_3di.len() != seed_aa.len() {
            return None;
        }
        let projected: Vec<pvault_core::types::State3Di> = (0..query_residues.len())
            .map(|q_idx| {
                proj.project_back_raw_0based(q_idx)
                    .map_or(pvault_core::types::State3Di::Unknown, |ap| {
                        seed_3di[ap.as_usize()]
                    })
            })
            .collect();
        Some(WinningProjectedSeed {
            key: ProjectedSeedRankKey {
                matches_1d,
                aligned_pairs,
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            },
            cid,
            seed_aa,
            states_3di: projected,
            proj: SeedProjection::Frame(proj),
        })
    }

    fn project_seed_atoms_once(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        cid: P3dChainId,
        seed_aa: &[Residue],
        proj: &SeedProjection,
        query_len: usize,
    ) -> Option<CompactedProjectedAtoms> {
        let (frame, _, _) = p3d.load_state0_frame(cid).ok()?;
        if frame.len() != seed_aa.len() {
            return None;
        }
        let seed_atoms = frame.reconstruct_full(seed_aa).ok()?;
        if seed_atoms.len() != seed_aa.len() {
            return None;
        }
        let mut dense_atoms = Vec::with_capacity(query_len);
        let mut query_to_dense = Vec::with_capacity(query_len);
        for q_idx in 0..query_len {
            if let Some(atom_idx) = proj.project_back_0based_index(q_idx)
                && let Some(&atom) = seed_atoms.get(atom_idx)
                && let Ok(dense_idx) = u16::try_from(dense_atoms.len())
            {
                dense_atoms.push(atom);
                query_to_dense.push(Some(dense_idx));
            } else {
                query_to_dense.push(None);
            }
        }
        (dense_atoms.len() >= 3).then_some(CompactedProjectedAtoms {
            dense_atoms,
            query_to_dense,
        })
    }
}

/// Domain seed for fallback `search_3di_homologs` template resolution.
pub(super) enum ColabFoldTemplateSearchSeed {
    /// Homology-gated, frame-projected `State3Di` + 3D backbone profile guaranteed `len() == query_residues.len()`.
    StructuralProfile(ProjectedQuery3DiSeed),
    /// No homologous `.p3d` chain passed the `>= 50%` 1D identity / `>= 70%` coverage gate; fallback uses `BySequenceOnly`.
    SequenceOnly,
}

/// Closed 2-variant evaluation strategy dispatching between Mode 1 (Kabsch/lDDT-verified
/// projected 3Di seed) and Mode 2 (`SequenceOnly` calibrated PSSM + BLOSUM62 hits).
enum TemplateEvaluationStrategy<'a> {
    WithProjectedSeed {
        states_3di: &'a [pvault_core::types::State3Di],
        projected_atoms: Option<&'a CompactedProjectedAtoms>,
    },
    SequenceOnly,
}

impl ColabFoldTemplateSearchSeed {
    #[inline]
    fn as_query_input<'a>(&'a self, residues: &'a [Residue]) -> P3dStructuralQueryInput<'a> {
        match self {
            Self::StructuralProfile(seed) => P3dStructuralQueryInput::BySequenceAnd3Di {
                residues,
                states_3di: seed.as_slice(),
                query_frame: None,
            },
            Self::SequenceOnly => P3dStructuralQueryInput::BySequenceOnly { residues },
        }
    }

    #[inline]
    fn projected_atoms(&self) -> Option<&CompactedProjectedAtoms> {
        match self {
            Self::StructuralProfile(seed) => seed.projected_atoms(),
            Self::SequenceOnly => None,
        }
    }

    #[inline]
    fn evaluation_strategy(&self) -> TemplateEvaluationStrategy<'_> {
        match self {
            Self::StructuralProfile(seed) => TemplateEvaluationStrategy::WithProjectedSeed {
                states_3di: seed.as_slice(),
                projected_atoms: seed.projected_atoms(),
            },
            Self::SequenceOnly => TemplateEvaluationStrategy::SequenceOnly,
        }
    }
}

/// Diversity and deduplication policy for final `ColabFold` template ranking (`INV-TEMPLATE-PSSM-P1D-PASS2`).
#[derive(Copy, Clone, Debug)]
pub(super) struct TemplateDedupPolicy {
    pub(super) template_limit: usize,
    pub(super) per_protein_cap: usize,
    pub(super) near_self_primary_cap: usize,
}

impl TemplateDedupPolicy {
    #[inline]
    pub(super) const fn for_colabfold_chain(template_limit: usize, is_multimer: bool) -> Self {
        Self {
            template_limit,
            per_protein_cap: if is_multimer { 4 } else { 1 },
            near_self_primary_cap: if is_multimer { template_limit } else { 2 },
        }
    }

    #[inline]
    const fn uncapped_protein_diversity(template_limit: usize) -> Self {
        Self {
            template_limit,
            per_protein_cap: template_limit,
            near_self_primary_cap: template_limit,
        }
    }
}

fn canonical_hit_protein_key(
    chains: &[pvault_core::types::RawP3dChainEntry],
    hit: &P3dStructuralSearchHitDto,
) -> String {
    let seq_hash64 = chains
        .get(hit.chain_id as usize)
        .map_or(u64::from(hit.chain_id), |e| e.seq_hash64);
    resolve_canonical_3di_protein_key_from_parts(
        &hit.accession,
        hit.secondary_accession.as_deref(),
        None,
        seq_hash64,
        None,
    )
}

#[derive(Copy, Clone)]
struct DirectP3dSeedSpec<'a> {
    q_id: &'a str,
    query_residues: &'a [Residue],
    source_filter: P3dSourceFilter,
    max_direct_candidates: usize,
}

fn seed_direct_p3d_candidate_buf<'a>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    p3d_view: &'a pvault_storage::p3d::P3dPinnedIndexView<'a>,
    soa: &'a pvault_core::types::SoaStructure3dView<'a>,
    spec: DirectP3dSeedSpec<'_>,
) -> (UniqueSeqCandidateBuffer<'a>, u16, u16) {
    let mut buf = UniqueSeqCandidateBuffer::new(
        p3d_view.chains(),
        Some(soa),
        spec.source_filter,
        spec.max_direct_candidates,
    );
    let query_len_u16 = u16::try_from(spec.query_residues.len()).unwrap_or(u16::MAX);
    let min_template_len = (query_len_u16 / 5).max(1);
    extend_buf_with_seq_hash_candidates(
        p3d,
        spec.query_residues,
        SeqHashProbePolicy::raw_and_sp_mature(None),
        &mut buf,
    );
    let q_min_len = if spec.q_id.contains('/') {
        query_len_u16
    } else {
        min_template_len
    };
    extend_verified_header_accession_candidates(
        p3d,
        spec.query_residues,
        spec.max_direct_candidates,
        p3d.resolve_matching_chain_ids_for_accession(spec.q_id, q_min_len),
        &mut buf,
    );
    (buf, query_len_u16, min_template_len)
}

const EXACT_3MER_BUCKET_COUNT: usize = 8_000;
const INTRUSIVE_EMPTY_HEAD: u32 = u32::MAX;

/// Flat 1D CSR + intrusive 8,000-bucket exact 3-mer inverted index for linear-time monomer
/// PDB70 (`>= 75%` ID) redundancy screening up to `MAX_COLABFOLD_M8_HITS_PER_CHAIN = 300`
/// (`INV-CF-TPL300-BOUNDED-FALLBACK-4`).
pub(super) struct AdmittedPdb70Csr {
    seq_offsets: Vec<u32>,
    seq_data: Vec<Residue>,
    kmer_lens: Vec<u16>,
    heads: Vec<u32>,
    next: Vec<u32>,
    admitted_idx: Vec<u16>,
    overlap_counts: Vec<u16>,
    touched: Vec<u16>,
}

impl AdmittedPdb70Csr {
    pub(super) fn with_capacity(max_templates: usize) -> Self {
        let mut seq_offsets = Vec::with_capacity(max_templates.saturating_add(1));
        seq_offsets.push(0);
        Self {
            seq_offsets,
            seq_data: Vec::with_capacity(max_templates.saturating_mul(128)),
            kmer_lens: Vec::with_capacity(max_templates),
            heads: vec![INTRUSIVE_EMPTY_HEAD; EXACT_3MER_BUCKET_COUNT],
            next: Vec::with_capacity(max_templates.saturating_mul(128)),
            admitted_idx: Vec::with_capacity(max_templates.saturating_mul(128)),
            overlap_counts: Vec::with_capacity(max_templates),
            touched: Vec::with_capacity(max_templates),
        }
    }

    pub(super) fn is_redundant(
        &mut self,
        cand_seq: &[Residue],
        cand_3mers: &[u16],
        scratch: &mut pvault_core::search::AlignerScratch,
    ) -> bool {
        if cand_seq.len() < 15 || cand_3mers.is_empty() || self.kmer_lens.is_empty() {
            return false;
        }
        let cand_kmer_len = cand_3mers.len();
        for &kmer in cand_3mers {
            let mut node = self
                .heads
                .get(usize::from(kmer))
                .copied()
                .unwrap_or(INTRUSIVE_EMPTY_HEAD);
            while node != INTRUSIVE_EMPTY_HEAD {
                let n_idx = node as usize;
                let adm = self.admitted_idx[n_idx];
                let slot = &mut self.overlap_counts[usize::from(adm)];
                if *slot == 0 {
                    self.touched.push(adm);
                }
                *slot = slot.saturating_add(1);
                node = self.next[n_idx];
            }
        }
        let mut redundant = false;
        for &adm in &self.touched {
            let adm_usize = usize::from(adm);
            let overlap = usize::from(self.overlap_counts[adm_usize]);
            let adm_kmer_len = usize::from(self.kmer_lens[adm_usize]);
            let min_kmers = cand_kmer_len.min(adm_kmer_len);
            if min_kmers > 0 && overlap.saturating_mul(100) >= min_kmers.saturating_mul(35) {
                let s = self.seq_offsets[adm_usize] as usize;
                let e = self.seq_offsets[adm_usize + 1] as usize;
                let adm_seq = &self.seq_data[s..e];
                if pvault_core::search::align_pct_id_pass1(cand_seq, adm_seq, scratch)
                    .is_some_and(|pct| pct >= 75)
                {
                    redundant = true;
                    break;
                }
            }
        }
        for adm in self.touched.drain(..) {
            self.overlap_counts[usize::from(adm)] = 0;
        }
        redundant
    }

    pub(super) fn push(&mut self, seq: &[Residue], kmers: &[u16]) {
        let Ok(adm_idx) = u16::try_from(self.kmer_lens.len()) else {
            return;
        };
        self.seq_data.extend_from_slice(seq);
        let end_off = u32::try_from(self.seq_data.len()).unwrap_or(u32::MAX);
        self.seq_offsets.push(end_off);
        self.kmer_lens
            .push(u16::try_from(kmers.len()).unwrap_or(u16::MAX));
        self.overlap_counts.push(0);
        for &kmer in kmers {
            let bucket = usize::from(kmer);
            if let Some(head_slot) = self.heads.get_mut(bucket)
                && let Ok(node_id) = u32::try_from(self.next.len())
            {
                self.next.push(*head_slot);
                self.admitted_idx.push(adm_idx);
                *head_slot = node_id;
            }
        }
    }
}

struct TemplateDedupState {
    max_templates: usize,
    cap_per_protein: usize,
    cap_near_self: usize,
    primary: Vec<P3dStructuralSearchHitDto>,
    seen_chain_ids: HashSet<u32>,
    seen_seq_keys: HashSet<(u64, u16)>,
    seen_template_ids: HashSet<String>,
    seen_protein_counts: std::collections::HashMap<String, usize>,
    admitted_pdb70: Option<AdmittedPdb70Csr>,
    near_self_count: usize,
    overflow: Vec<P3dStructuralSearchHitDto>,
}

impl TemplateDedupState {
    fn new(
        p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        policy: TemplateDedupPolicy,
    ) -> Self {
        let cap_per_protein = policy.per_protein_cap.max(1);
        let apply_pdb70_cluster = p3d.is_some() && cap_per_protein == 1;
        Self {
            max_templates: policy.template_limit,
            cap_per_protein,
            cap_near_self: policy.near_self_primary_cap.max(1),
            primary: Vec::with_capacity(policy.template_limit),
            seen_chain_ids: HashSet::with_capacity(policy.template_limit.saturating_mul(2)),
            seen_seq_keys: HashSet::with_capacity(policy.template_limit),
            seen_template_ids: HashSet::with_capacity(policy.template_limit),
            seen_protein_counts: std::collections::HashMap::with_capacity(policy.template_limit),
            admitted_pdb70: apply_pdb70_cluster
                .then(|| AdmittedPdb70Csr::with_capacity(policy.template_limit)),
            near_self_count: 0,
            overflow: Vec::new(),
        }
    }

    fn hit_template_id(hit: &P3dStructuralSearchHitDto) -> String {
        normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id)
    }

    /// Attempts to admit `hit` into `self.primary`, deferring redundant copies to `self.overflow`.
    /// Returns `true` once `self.primary` reaches `self.max_templates`.
    fn try_admit_primary(
        &mut self,
        p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        chains: &[pvault_core::types::RawP3dChainEntry],
        hit: P3dStructuralSearchHitDto,
        scratch: &mut pvault_core::search::AlignerScratch,
    ) -> bool {
        if !self.seen_chain_ids.insert(hit.chain_id) {
            return false;
        }
        let template_id = Self::hit_template_id(&hit);
        if self.seen_template_ids.contains(&template_id) {
            return false;
        }
        let is_near_self = hit.pct_id_1d >= 90 && hit.cov_query >= 70;
        if is_near_self && self.near_self_count >= self.cap_near_self {
            self.overflow.push(hit);
            return false;
        }
        let mut seq_key_opt = None;
        let mut protein_key_opt = None;
        if let Some(entry) = chains.get(hit.chain_id as usize) {
            let key = (entry.seq_hash64, entry.span_len);
            if self.seen_seq_keys.contains(&key) {
                self.overflow.push(hit);
                return false;
            }
            let protein_key = canonical_hit_protein_key(chains, &hit);
            if self
                .seen_protein_counts
                .get(&protein_key)
                .copied()
                .unwrap_or(0)
                >= self.cap_per_protein
            {
                self.overflow.push(hit);
                return false;
            }
            seq_key_opt = Some(key);
            protein_key_opt = Some(protein_key);
        }
        if let (Some(csr), Some(reader)) = (self.admitted_pdb70.as_mut(), p3d)
            && let Some(cand_seq) =
                VaultService::<pvault_storage::backend::LocalMmapStorage>::unpack_aligned_target_slice(
                    reader, &hit,
                )
        {
            let cand_3mers =
                VaultService::<pvault_storage::backend::LocalMmapStorage>::extract_sorted_exact_3mers(
                    &cand_seq,
                );
            if csr.is_redundant(&cand_seq, &cand_3mers, scratch) {
                self.overflow.push(hit);
                return false;
            }
            csr.push(&cand_seq, &cand_3mers);
        }
        if let Some(key) = seq_key_opt {
            self.seen_seq_keys.insert(key);
        }
        if let Some(protein_key) = protein_key_opt {
            *self.seen_protein_counts.entry(protein_key).or_insert(0) += 1;
        }
        if is_near_self {
            self.near_self_count += 1;
        }
        self.seen_template_ids.insert(template_id);
        self.primary.push(hit);
        self.primary.len() >= self.max_templates
    }

    fn finalize(mut self) -> Vec<P3dStructuralSearchHitDto> {
        if self.primary.len() >= self.max_templates {
            return self.primary;
        }
        for hit in self.overflow {
            if self.primary.len() >= self.max_templates {
                break;
            }
            let template_id = Self::hit_template_id(&hit);
            if !self.seen_template_ids.insert(template_id) {
                continue;
            }
            self.primary.push(hit);
        }
        self.primary
    }
}

/// Deterministic total-order comparator for Mode-2 (`SequenceOnly`) `P3dChainId` deduplication
/// between direct hits and PSSM-discovered hits (`INV-TEMPLATE-PSSM-P1D-PASS2`).
#[inline]
fn cmp_mode2_template_hit_best_first(
    a: (&P3dStructuralSearchHitDto, bool),
    b: (&P3dStructuralSearchHitDto, bool),
) -> core::cmp::Ordering {
    let (ha, a_is_direct) = a;
    let (hb, b_is_direct) = b;
    let sa = template_hit_composite_score(ha);
    let sb = template_hit_composite_score(hb);
    sb.total_cmp(&sa)
        .then_with(|| hb.bit_score.total_cmp(&ha.bit_score))
        .then_with(|| hb.alignment_score.cmp(&ha.alignment_score))
        .then_with(|| b_is_direct.cmp(&a_is_direct))
        .then_with(|| ha.chain_id.cmp(&hb.chain_id))
}

fn merge_mode2_direct_and_pssm_hits(
    direct_hits: Vec<P3dStructuralSearchHitDto>,
    pssm_hits: Vec<P3dStructuralSearchHitDto>,
) -> Vec<P3dStructuralSearchHitDto> {
    if pssm_hits.is_empty() {
        return direct_hits;
    }
    if direct_hits.is_empty() {
        return pssm_hits;
    }
    let mut by_chain: std::collections::HashMap<u32, (P3dStructuralSearchHitDto, bool)> =
        std::collections::HashMap::with_capacity(direct_hits.len() + pssm_hits.len());
    for hit in direct_hits {
        let cid = hit.chain_id;
        match by_chain.get_mut(&cid) {
            Some(slot)
                if cmp_mode2_template_hit_best_first((&hit, true), (&slot.0, slot.1)).is_lt() =>
            {
                *slot = (hit, true);
            }
            Some(_) => {}
            None => {
                by_chain.insert(cid, (hit, true));
            }
        }
    }
    for hit in pssm_hits {
        let cid = hit.chain_id;
        match by_chain.get_mut(&cid) {
            Some(slot)
                if cmp_mode2_template_hit_best_first((&hit, false), (&slot.0, slot.1)).is_lt() =>
            {
                *slot = (hit, false);
            }
            Some(_) => {}
            None => {
                by_chain.insert(cid, (hit, false));
            }
        }
    }
    by_chain.into_values().map(|(h, _)| h).collect()
}

/// Short-query threshold (`< 80 aa`) below which Rost (1999) twilight identity curves and
/// Xu & Zhang (2010) short-chain random-pair TM-score tails tighten template fold admission
/// (`INV-TEMPLATE-SHORT-ORPHAN-TM-GATE-3`).
const SHORT_TEMPLATE_QUERY_LEN: u64 = 80;

/// Dimensionally homogeneous, indel-invariant query-length estimator derived from ungapped
/// aligned residue pairs (`matches_1d + mismatches_1d`) and `cov_query = floor(100 * pairs / q_len)`
/// (`INV-TEMPLATE-SHORT-ORPHAN-TM-GATE-3`).
#[inline]
#[must_use]
pub(crate) fn estimate_template_query_len(h: &P3dStructuralSearchHitDto) -> u64 {
    let aligned_pairs = u64::from(h.matches_1d)
        .saturating_add(u64::from(h.mismatches_1d))
        .min(u64::from(h.aln_len));
    let numerator = if aligned_pairs > 0 {
        aligned_pairs
    } else {
        u64::from(h.aln_len.max(1))
    };
    let cov_q = u64::from(h.cov_query.max(1));
    numerator.saturating_mul(100).div_ceil(cov_q).max(numerator)
}

/// Length-normalized Karlin–Altschul (1990) pairwise bit-score significance floor for
/// $E_{\text{pair}} = q_{\text{len,est}} \cdot t_{\text{len}} \cdot 2^{-B} \le 10^{-4}$
/// (`log2(10^4) = 13.287712`, floored at `25.0` bits; `INV-P0-1-TEMPLATE-SIG`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Estimated query/target lengths are bounded by u32 and fit cleanly in f64 mantissa"
)]
pub fn min_template_hit_bit_score(h: &P3dStructuralSearchHitDto) -> f64 {
    let q_len_est = estimate_template_query_len(h);
    let t_len = u64::from(h.span_len.max(1));
    let search_area = (q_len_est as f64) * (t_len as f64);
    (search_area.log2() + 13.287_712_379_549_45_f64).max(25.0)
}

/// Database-wide Karlin–Altschul (1990) bit-score significance floor for unverified 1D
/// (`SequenceOnly`) template queries searching a corpus of `db_num_seqs` chains (`A7`):
/// $E_{\text{db}} = N_{\text{seqs}} \cdot q_{\text{len,est}} \cdot t_{\text{len}} \cdot 2^{-B} \le 10^{-2}$
/// (`log2(10^2) = 6.643856`), bounded below by [`min_template_hit_bit_score`].
///
/// When `db_num_seqs <= 1`, degrades identically to [`min_template_hit_bit_score`].
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Corpus chain count and query/target lengths fit cleanly in f64 mantissa"
)]
pub fn min_template_hit_bit_score_with_db(h: &P3dStructuralSearchHitDto, db_num_seqs: u64) -> f64 {
    let pair_floor = min_template_hit_bit_score(h);
    if db_num_seqs <= 1 {
        return pair_floor;
    }
    let q_len_est = estimate_template_query_len(h);
    let t_len = u64::from(h.span_len.max(1));
    let db_area = (db_num_seqs as f64) * (q_len_est as f64) * (t_len as f64);
    (db_area.log2() + 6.643_856_189_774_724_f64).max(pair_floor)
}

/// Empirical engineering fold-purity admission policy for verified 3D-superposed templates
/// (`INV-TEMPLATE-SHORT-ORPHAN-TM-GATE-3`).
///
/// Anchored at low identity (`pct_id_1d < 10`) on the Xu & Zhang (2010) `TM-score >= 0.50`
/// same-fold threshold and stratified across Rost (1999) twilight-zone sequence-identity regimes
/// with length-aware stringency (`SHORT_TEMPLATE_QUERY_LEN = 80`) and explicit multi-domain /
/// rigid-subspan / short-peptide rescue branches. This is a deterministic monotonic admission
/// heuristic rather than a calibrated `HHsearch` posterior homology probability.
#[inline]
fn passes_verified_template_3d_fold_gate(
    h: &P3dStructuralSearchHitDto,
    rmsd: f32,
    tm_score: f32,
    q_len_est: u64,
    is_larger_multidomain_target: bool,
) -> bool {
    if !rmsd.is_finite() || !tm_score.is_finite() {
        return false;
    }
    if h.pct_id_1d < 10 {
        return tm_score >= 0.50;
    }
    if h.pct_id_1d < 20 {
        if q_len_est < SHORT_TEMPLATE_QUERY_LEN {
            return tm_score >= 0.50;
        }
        return tm_score >= 0.45
            || (is_larger_multidomain_target
                && h.lddt.is_some_and(|l| l.is_finite() && l >= 0.50)
                && rmsd <= 4.5);
    }
    let aln_span_denom = f32::from(
        u16::try_from(h.aln_len)
            .unwrap_or(u16::MAX)
            .min(h.span_len)
            .max(1),
    );
    let tm_aligned_span = tm_score * (f32::from(h.span_len) / aln_span_denom);
    if q_len_est < SHORT_TEMPLATE_QUERY_LEN && h.pct_id_1d < 25 {
        return tm_score >= 0.45
            || (is_larger_multidomain_target
                && h.lddt.is_some_and(|l| l.is_finite() && l >= 0.55)
                && rmsd <= 3.5
                && tm_aligned_span >= 0.50);
    }
    if tm_score >= 0.35 {
        return true;
    }
    let larger_target_rescue = is_larger_multidomain_target
        && h.lddt.is_some_and(|l| l.is_finite() && l >= 0.45)
        && rmsd <= 5.0;
    let multidomain_rigid_rescue = h.aln_len >= 30 && rmsd <= 4.0 && tm_aligned_span >= 0.45;
    let short_high_id_rescue = (h.pct_id_1d >= 40 && h.aln_len >= 20)
        || (h.aln_len >= 15 && h.cov_query >= 90 && h.pct_id_1d >= 80);
    larger_target_rescue || multidomain_rigid_rescue || short_high_id_rescue
}

#[inline]
fn passes_template_3d_fold_gate(
    h: &P3dStructuralSearchHitDto,
    q_len_est: u64,
    is_larger_multidomain_target: bool,
) -> bool {
    if let (Some(rmsd), Some(tm_score)) = (h.superposed_rmsd_angstroms, h.tm_score) {
        return passes_verified_template_3d_fold_gate(
            h,
            rmsd,
            tm_score,
            q_len_est,
            is_larger_multidomain_target,
        );
    }
    // Unverified hits (`superposed_rmsd_angstroms.is_none()`) enforce monotonic length-aware
    // Rost (1999) 1D/3Di fold-purity gates and reject non-finite/negative E-values fail-closed
    // (`INV-TEMPLATE-SHORT-ORPHAN-TM-GATE-3`).
    let valid_ev = |cap: f64| h.e_value.is_finite() && h.e_value >= 0.0 && h.e_value <= cap;
    let strong_3di_unverified =
        valid_ev(1e-6) && h.pct_id_3di >= 40 && h.cov_query >= 60 && h.aln_len >= 50;
    if q_len_est < SHORT_TEMPLATE_QUERY_LEN {
        h.pct_id_1d >= 25 || (h.pct_id_1d >= 10 && strong_3di_unverified)
    } else {
        h.pct_id_1d >= 15
            || (h.pct_id_1d >= 10
                && valid_ev(1e-3)
                && h.pct_id_3di >= 35
                && h.cov_query >= 50
                && h.aln_len >= 40)
            || strong_3di_unverified
    }
}

#[inline]
const fn meets_short_high_id_template_branch(h: &P3dStructuralSearchHitDto) -> bool {
    ((h.aln_len >= 20 && h.pct_id_1d >= 50)
        || (h.aln_len >= 15 && h.cov_query >= 90 && h.pct_id_1d >= 80))
        && h.bit_score >= 25.0
}

#[inline]
#[must_use]
pub fn passes_template_hit_gate(h: &P3dStructuralSearchHitDto) -> bool {
    if !h.bit_score.is_finite() {
        return false;
    }
    let min_bits = min_template_hit_bit_score(h);
    if f64::from(h.bit_score) < min_bits {
        return false;
    }
    let q_len_est = estimate_template_query_len(h);
    let is_larger_multidomain_target = u64::from(h.span_len) > q_len_est;
    if !passes_template_3d_fold_gate(h, q_len_est, is_larger_multidomain_target) {
        return false;
    }
    let meets_global_cov = h.cov_query >= 20
        && h.aln_len >= 20
        && (h.pct_id_1d >= 15 || h.pct_id_3di >= 25 || h.bit_score >= 40.0);
    // Local SW cleanly clips intrinsically disordered flanks and unaligned domains instead of
    // stretching across full-length multidomain queries; admit statistically significant local
    // interaction domains (`aln_len >= 30`, `bit_score >= 30.0`) covering either `>= 70%` of the
    // solved PDB fragment or `>= 25%` 1D identity across the aligned domain.
    let meets_local_domain =
        h.aln_len >= 30 && h.bit_score >= 30.0 && (h.cov_target >= 70 || h.pct_id_1d >= 25);
    // Rost (1999) high-identity short-peptide branch + `>= 15 aa` solved PDB peptide parity.
    let meets_short_high_id = meets_short_high_id_template_branch(h);
    if !(meets_global_cov || meets_local_domain || meets_short_high_id) {
        return false;
    }
    // Unverified (`SequenceOnly`) non-short-peptide hits must also carry a finite database E-value
    // <= 1e-2 (`A7`), preventing noise hits from bypassing significance when 3D Kabsch is absent.
    let is_unverified = h.tm_score.is_none() || h.superposed_rmsd_angstroms.is_none();
    !is_unverified
        || meets_short_high_id
        || (h.e_value.is_finite() && h.e_value >= 0.0 && h.e_value <= 1e-2)
}

/// Extends [`passes_template_hit_gate`] with corpus-size-calibrated database-wide significance
/// (`min_template_hit_bit_score_with_db`, $E_{\text{db}} \le 10^{-2}$) strictly on unverified
/// (`SequenceOnly`) non-short-peptide hits while preserving Kabsch-verified 3D Mode-1 hits and
/// `meets_short_high_id` solved PDB peptides (`A7`).
#[inline]
#[must_use]
pub fn passes_template_hit_gate_with_db(h: &P3dStructuralSearchHitDto, db_num_seqs: u64) -> bool {
    if !passes_template_hit_gate(h) {
        return false;
    }
    let is_unverified = h.tm_score.is_none() || h.superposed_rmsd_angstroms.is_none();
    if is_unverified && !meets_short_high_id_template_branch(h) && db_num_seqs > 1 {
        let min_db_bits = min_template_hit_bit_score_with_db(h, db_num_seqs);
        if f64::from(h.bit_score) < min_db_bits {
            return false;
        }
    }
    true
}

/// Extends [`passes_template_hit_gate_with_db`] with the Wave 7 low-complexity aligned-region
/// admission gate (`INV-W7-13`), rejecting homopolymer/poly-Ala PDB hits (`1WFB`/`1Y03`) whose
/// aligned query region has Shannon entropy `< 1.2 bits` or single-residue dominance `>= 65%`.
#[inline]
#[must_use]
fn passes_template_hit_gate_for_query(
    h: &P3dStructuralSearchHitDto,
    query_residues: &[Residue],
    db_num_seqs: u64,
) -> bool {
    if !passes_template_hit_gate_with_db(h, db_num_seqs) {
        return false;
    }
    let s0 = usize::from(h.query_span.start_1based().saturating_sub(1)).min(query_residues.len());
    let e0 = usize::from(h.query_span.end_1based()).min(query_residues.len());
    let aligned_slice = if s0 < e0 {
        &query_residues[s0..e0]
    } else {
        query_residues
    };
    !pvault_core::biophysics::is_low_complexity_template_region(aligned_slice)
}

#[inline]
fn resolve_with_experimental_fallback(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    mut run: impl FnMut(P3dSourceFilter) -> Vec<P3dStructuralSearchHitDto>,
) -> Vec<P3dStructuralSearchHitDto> {
    let source_filter = p3d.default_template_source_filter();
    let hits = run(source_filter);
    if hits.is_empty()
        && source_filter == P3dSourceFilter::ExperimentalOnly
        && p3d.index_view().chains().len() < 1024
    {
        return run(P3dSourceFilter::AllSources);
    }
    hits
}

const MAX_DISTINCT_HEADER_SEQ_CHECKS: usize = 16;

fn header_chain_matches_query_sequence(
    chain_aa: &[Residue],
    query_residues: &[Residue],
    query_counts: &[u32; 32],
    min_aligned: usize,
) -> bool {
    if chain_aa.len() < min_aligned {
        return false;
    }
    let upper_matches = residue_multiset_upper_matches(chain_aa, query_counts);
    if upper_matches.saturating_mul(100) < min_aligned.saturating_mul(35) {
        return false;
    }
    let proj = pvault_core::types::FrameProjection::<
        pvault_core::types::ModelAtom,
        pvault_core::types::Construct,
    >::build(chain_aa, query_residues);
    let aligned_pairs = proj.aligned_pair_count();
    if aligned_pairs < min_aligned {
        return false;
    }
    let mut matches_1d = 0usize;
    for (q_idx, &q_aa) in query_residues.iter().enumerate() {
        if let Some(atom_pos) = proj.project_back_raw_0based(q_idx)
            && chain_aa[atom_pos.as_usize()] == q_aa
        {
            matches_1d += 1;
        }
    }
    matches_1d.saturating_mul(100) >= aligned_pairs.saturating_mul(35)
}

pub(super) fn extend_verified_header_accession_candidates(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    query_residues: &[Residue],
    max_direct_candidates: usize,
    cids: impl IntoIterator<Item = P3dChainId>,
    buf: &mut UniqueSeqCandidateBuffer<'_>,
) {
    if query_residues.is_empty() || buf.primary_len() >= max_direct_candidates {
        return;
    }
    let min_aligned = (query_residues.len() / 5).max(1);
    let query_counts = count_residue_multiset(query_residues);
    let mut verdicts: std::collections::HashMap<UniqueSeqKey, bool> =
        std::collections::HashMap::new();
    let mut distinct_checked = 0usize;

    for cid in cids {
        if buf.primary_len() >= max_direct_candidates {
            break;
        }
        let c_idx = cid.get() as usize;
        if !buf.accepts_chain_index(c_idx) {
            continue;
        }
        let Some(entry) = buf.chain_entry(c_idx) else {
            continue;
        };
        if usize::from(entry.span_len) < min_aligned {
            continue;
        }
        let key = UniqueSeqKey::from_chain_entry(entry);
        if buf.contains_seq_key(key) {
            buf.push(cid);
            continue;
        }
        let passes = if let Some(&cached) = verdicts.get(&key) {
            cached
        } else {
            if distinct_checked >= MAX_DISTINCT_HEADER_SEQ_CHECKS {
                continue;
            }
            distinct_checked += 1;
            let ok = p3d.unpack_chain_residues(cid).is_ok_and(|chain_aa| {
                header_chain_matches_query_sequence(
                    &chain_aa,
                    query_residues,
                    &query_counts,
                    min_aligned,
                )
            });
            verdicts.insert(key, ok);
            ok
        };
        if passes {
            buf.push(cid);
        }
    }
}

/// Cohesive per-chain specification for `.p3d` template hit resolution.
pub(super) struct ChainTemplateSearchSpec<'a> {
    pub p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub q_id: &'a str,
    pub query_residues: &'a [Residue],
    pub msa_bundle: Option<&'a SynthesizedMsaBundle>,
    pub is_multimer: bool,
    pub seed_policy: TemplateSeedPolicy,
}

pub(super) struct ChainTemplateSynthContext<'a> {
    pub(super) parsed_chains: &'a [ParsedFastaChain],
    pub(super) chain_plan: &'a ColabFoldChainPlan,
    pub(super) primary_bundles: &'a [Arc<SynthesizedMsaBundle>],
    pub(super) want_unpaired: bool,
    pub(super) template_mode: ColabFoldTemplateMode,
    pub(super) seed_policy: TemplateSeedPolicy,
    pub(super) layer2_knobs: super::chain_cache::Layer2SynthKnobs,
    pub(super) active_cache: Option<&'a super::chain_cache::ActiveChainCache<'a>>,
}

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn synthesize_templates_for_chains(
        &self,
        ctx: &ChainTemplateSynthContext<'_>,
    ) -> ChainTemplateArtifacts {
        let mut pdb70_m8 = Vec::new();
        let mut template_cifs: Vec<RenderedCifEntry> = Vec::new();
        if ctx.template_mode == ColabFoldTemplateMode::Disabled {
            return ChainTemplateArtifacts {
                pdb70_m8,
                template_cifs,
                per_chain_hits: ChainStructuralHitCsr::default(),
            };
        }

        // Never fabricate synthetic `cluster_<id>_seq_<id>` non-PDB rows into `pdb70.m8`
        // (`INV-CF-PDB70-REAL-TEMPLATES-ONLY-3`).
        let Some(ref p3d) = self.structure_vault else {
            return ChainTemplateArtifacts {
                pdb70_m8,
                template_cifs,
                per_chain_hits: ChainStructuralHitCsr::default(),
            };
        };

        let parsed_chains = ctx.parsed_chains;
        let chain_plan = ctx.chain_plan;
        let is_multimer = parsed_chains.len() >= 2;
        let chain_arity =
            super::chain_cache::TemplateChainArity::from_chain_count(parsed_chains.len());
        let p3d_fp = ctx
            .active_cache
            .map(|_| super::chain_cache::structure_vault_fingerprint(p3d, self.p3d_join_policy));
        let unique_reps = chain_plan.unique_rep_chain_indices();
        let mut unique_hits: Vec<Arc<[P3dStructuralSearchHitDto]>> =
            Vec::with_capacity(unique_reps.len());
        for (u_idx, &rep_idx) in unique_reps.iter().enumerate() {
            unique_hits.push(self.resolve_or_cache_chain_template_hits(
                p3d,
                ctx,
                u_idx,
                rep_idx,
                chain_arity,
                p3d_fp,
            ));
        }

        let mut per_chain_hits = ChainStructuralHitCsr::with_chain_capacity(parsed_chains.len());
        for idx in 0..parsed_chains.len() {
            let u_idx = chain_plan.unique_seq_idx(idx);
            per_chain_hits.push_chain_hits(unique_hits[u_idx].iter().cloned());
        }

        if is_multimer {
            boost_shared_quaternary_template_hits(&mut per_chain_hits);
        }

        let mut bundle_state = ColabFoldTemplateBundleState::default();
        for idx in 0..parsed_chains.len() {
            let hits = per_chain_hits.hits_for_chain(idx);
            let q_id_str = chain_plan.q_id(idx).to_string();
            let _ = Self::emit_p3d_templates_for_chain(
                p3d,
                &q_id_str,
                hits,
                ctx.template_mode,
                &mut pdb70_m8,
                &mut bundle_state,
            );
        }

        if ctx.template_mode == ColabFoldTemplateMode::M8AndCif
            && !bundle_state.pending_cif_slices.is_empty()
        {
            template_cifs = coalesce_pending_cif_slices(&bundle_state.pending_cif_slices);
        }
        ChainTemplateArtifacts {
            pdb70_m8,
            template_cifs,
            per_chain_hits,
        }
    }

    fn resolve_or_cache_chain_template_hits(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        ctx: &ChainTemplateSynthContext<'_>,
        u_idx: usize,
        rep_idx: usize,
        chain_arity: super::chain_cache::TemplateChainArity,
        p3d_fp: Option<[u8; 32]>,
    ) -> Arc<[P3dStructuralSearchHitDto]> {
        let chain = &ctx.parsed_chains[rep_idx];
        let acc_hint = chain
            .header
            .split_ascii_whitespace()
            .next()
            .unwrap_or("query");
        let cache_key = if let (Some(ac), Some(fp)) = (ctx.active_cache, p3d_fp)
            && ctx.want_unpaired
        {
            let q_len_u16 = u16::try_from(chain.residues.len()).unwrap_or(u16::MAX);
            let hdr_fp = super::chain_cache::template_header_hint_fingerprint(
                p3d,
                acc_hint,
                q_len_u16,
                ctx.seed_policy,
            );
            Some(ac.layer2_template_key(
                u_idx,
                fp,
                ctx.layer2_knobs,
                ctx.seed_policy,
                chain_arity,
                hdr_fp,
            ))
        } else {
            None
        };
        if let (Some(ac), Some(t_key)) = (ctx.active_cache, cache_key)
            && let Some(cached_hits) = ac.cache.get_layer2_templates(t_key)
        {
            return cached_hits;
        }
        let msa_bundle = if ctx.want_unpaired {
            ctx.primary_bundles.get(rep_idx).map(Arc::as_ref)
        } else {
            None
        };
        let computed = self.resolve_p3d_template_hits_for_chain(&ChainTemplateSearchSpec {
            p3d,
            q_id: acc_hint,
            query_residues: &chain.residues,
            msa_bundle,
            is_multimer: chain_arity == super::chain_cache::TemplateChainArity::Multimer,
            seed_policy: ctx.seed_policy,
        });
        let hits_arc: Arc<[P3dStructuralSearchHitDto]> = Arc::from(computed);
        if let (Some(ac), Some(t_key)) = (ctx.active_cache, cache_key) {
            ac.cache
                .insert_layer2_templates(t_key, Arc::clone(&hits_arc));
        }
        hits_arc
    }

    /// Emits up to `MAX_COLABFOLD_M8_HITS_PER_CHAIN` 13-column `pdb70.m8` rows and up to `MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN`
    /// distinct `<template_id>.cif` templates for a single query chain (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`).
    pub(super) fn emit_p3d_templates_for_chain(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        hits: &[P3dStructuralSearchHitDto],
        template_mode: ColabFoldTemplateMode,
        pdb70_m8: &mut Vec<u8>,
        bundle_state: &mut ColabFoldTemplateBundleState,
    ) -> bool {
        if hits.is_empty() {
            return false;
        }
        let mut query_state = QueryChainTemplateEmitState {
            template_mode,
            query_chain_cif_templates: HashSet::with_capacity(
                MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN,
            ),
            m8_text: String::new(),
            bundle: bundle_state,
        };
        let mut emitted_any = false;
        for hit in hits {
            if Self::emit_p3d_template_hit(p3d, q_id, hit, &mut query_state) {
                emitted_any = true;
            }
        }
        if emitted_any {
            pdb70_m8.extend_from_slice(query_state.m8_text.as_bytes());
        }
        emitted_any
    }

    fn collect_direct_p3d_template_candidates(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        msa_bundle: Option<&SynthesizedMsaBundle>,
        source_filter: P3dSourceFilter,
        max_direct_candidates: usize,
    ) -> Vec<P3dChainId> {
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let (mut buf, query_len_u16, min_template_len) = seed_direct_p3d_candidate_buf(
            p3d,
            &p3d_view,
            &soa,
            DirectP3dSeedSpec {
                q_id,
                query_residues,
                source_filter,
                max_direct_candidates,
            },
        );

        // Probe `.p3djoin` v10 across matched UniRef30 clusters BEFORE raw 1D query syncmers so
        // 160 high-ID near-self PDB variants never starve remote `.p3djoin` cluster templates.
        if let Some(bundle) = msa_bundle {
            self.extend_p3djoin_cluster_template_candidates(
                bundle,
                source_filter,
                max_direct_candidates,
                &mut buf,
            );
        }
        buf.extend(p3d.query_1d_syncmer_candidates(
            query_residues,
            source_filter,
            max_direct_candidates.saturating_mul(4),
        ));

        if let Some(bundle) = msa_bundle {
            let view = self.reader.index_view();
            for c_hit in &bundle.matched_clusters {
                if buf.primary_len() >= max_direct_candidates {
                    break;
                }
                if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                    let c_len = if c_acc.contains('/') {
                        view.cluster_centroid_len(c_hit.cluster_id)
                            .unwrap_or(query_len_u16)
                    } else {
                        min_template_len
                    };
                    buf.extend(p3d.resolve_matching_chain_ids_for_accession(&c_acc, c_len));
                }
            }
            let mut ungapped_member: Vec<Residue> = Vec::with_capacity(query_residues.len());
            for (_, hdr, seq) in bundle
                .member_slab
                .iter_rows()
                .take(MAX_DIRECT_MEMBER_TEMPLATE_PROBES)
            {
                if buf.primary_len() >= max_direct_candidates {
                    break;
                }
                let row_min_len = if hdr.contains('/') {
                    query_len_u16
                } else {
                    min_template_len
                };
                let matched_by_acc = p3d.resolve_matching_chain_ids_for_accession(hdr, row_min_len);
                if !matched_by_acc.is_empty() {
                    buf.extend(matched_by_acc);
                    continue;
                }
                ungapped_member.clear();
                for &b in seq {
                    if b.is_ascii_alphabetic()
                        && let Some(r) = Residue::from_ascii(b.to_ascii_uppercase())
                    {
                        ungapped_member.push(r);
                    }
                }
                if !ungapped_member.is_empty() {
                    buf.extend(
                        p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                            &ungapped_member,
                        ))),
                    );
                }
            }
        }
        buf.finalize(max_direct_candidates)
    }

    /// Shared `.p3djoin` cluster-chain visitor driving both direct candidate probing and Pass-2
    /// PSSM harvesting (`INV-TEMPLATE-P3DJOIN-CLUSTER-PROBE-3`).
    fn for_each_p3djoin_cluster_chain(
        &self,
        bundle: &SynthesizedMsaBundle,
        source_filter: P3dSourceFilter,
        max_clusters: usize,
        mut on_chain: impl FnMut(P3dChainId) -> P3dJoinChainVisit,
    ) {
        let Some(join_idx) = self.p3d_join_bitmaps() else {
            return;
        };
        let use_cluster_pdb_csr = source_filter == P3dSourceFilter::ExperimentalOnly
            && join_idx.cluster_pdb_index().is_some();
        let view = self.reader.index_view();

        'clusters: for c_hit in bundle.matched_clusters.iter().take(max_clusters) {
            if !join_idx.clusters_with_3d.contains(c_hit.cluster_id.get()) {
                continue;
            }
            let mut added = 0usize;
            if use_cluster_pdb_csr {
                for entry in join_idx.cluster_pdb_entries(c_hit.cluster_id) {
                    let Some(cid) = P3dChainId::new(entry.chain_id) else {
                        continue;
                    };
                    match on_chain(cid) {
                        P3dJoinChainVisit::Skip => {}
                        P3dJoinChainVisit::Added => {
                            added += 1;
                            if added >= MAX_P3DJOIN_CHAINS_PER_CLUSTER {
                                break;
                            }
                        }
                        P3dJoinChainVisit::ReachedLimit => break 'clusters,
                    }
                }
            } else {
                let range = view.cluster_seq_id_range(c_hit.cluster_id);
                let start_pos = join_idx.seq_to_chain.partition_point_seq_id(range.start);
                for offset in 0..MAX_SEQ_TO_CHAIN_SCAN_PER_CLUSTER {
                    let Some(entry) = join_idx.seq_to_chain.entry_at(start_pos + offset) else {
                        break;
                    };
                    if entry.pvault_seq_id >= range.end {
                        break;
                    }
                    match on_chain(entry.chain_id) {
                        P3dJoinChainVisit::Skip => {}
                        P3dJoinChainVisit::Added => {
                            added += 1;
                            if added >= MAX_P3DJOIN_CHAINS_PER_CLUSTER {
                                break;
                            }
                        }
                        P3dJoinChainVisit::ReachedLimit => break 'clusters,
                    }
                }
            }
        }
    }

    /// Probes matched `.pvault` clusters against the attached `.p3djoin` v10 index
    /// (`clusters_with_3d` `RoaringBitmap` + zero-AFDB `cluster_pdb_entries` CSR) to surface
    /// experimental PDB templates hosted inside non-centroid cluster members without scanning
    /// AFDB entries (`INV-TEMPLATE-P3DJOIN-CLUSTER-PROBE-3`).
    fn extend_p3djoin_cluster_template_candidates(
        &self,
        bundle: &SynthesizedMsaBundle,
        source_filter: P3dSourceFilter,
        max_direct_candidates: usize,
        buf: &mut UniqueSeqCandidateBuffer<'_>,
    ) {
        if buf.primary_len() >= max_direct_candidates {
            return;
        }
        self.for_each_p3djoin_cluster_chain(
            bundle,
            source_filter,
            MAX_P3DJOIN_CLUSTER_PROBES,
            |cid| {
                let before = buf.primary_len();
                buf.push(cid);
                let after = buf.primary_len();
                if after >= max_direct_candidates {
                    P3dJoinChainVisit::ReachedLimit
                } else if after > before {
                    P3dJoinChainVisit::Added
                } else {
                    P3dJoinChainVisit::Skip
                }
            },
        );
    }

    fn count_distinct_candidate_proteins(
        chains: &[pvault_core::types::RawP3dChainEntry],
        candidates: &[P3dStructuralSearchHitDto],
    ) -> usize {
        let mut seen: HashSet<String> = HashSet::with_capacity(candidates.len());
        for hit in candidates {
            seen.insert(canonical_hit_protein_key(chains, hit));
        }
        seen.len()
    }

    pub(super) fn extract_sorted_exact_3mers(residues: &[Residue]) -> Vec<u16> {
        if residues.len() < 3 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(residues.len() - 2);
        for w in residues.windows(3) {
            let a = w[0].as_usize();
            let b = w[1].as_usize();
            let c = w[2].as_usize();
            if a < 20 && b < 20 && c < 20 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Exact 3-mer code (a*400 + b*20 + c) < 8000 fits in u16"
                )]
                out.push((a * 400 + b * 20 + c) as u16);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    #[cfg(test)]
    pub(super) fn count_sorted_u16_overlap(a: &[u16], b: &[u16]) -> usize {
        let (mut i, mut j, mut hits) = (0usize, 0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                core::cmp::Ordering::Equal => {
                    hits += 1;
                    i += 1;
                    j += 1;
                }
                core::cmp::Ordering::Less => i += 1,
                core::cmp::Ordering::Greater => j += 1,
            }
        }
        hits
    }

    fn unpack_aligned_target_slice(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        hit: &P3dStructuralSearchHitDto,
    ) -> Option<Vec<Residue>> {
        let cid = P3dChainId::new(hit.chain_id)?;
        let full = p3d.unpack_chain_residues(cid).ok()?;
        if full.is_empty() {
            return None;
        }
        let start = usize::from(hit.target_span.start_1based().saturating_sub(1)).min(full.len());
        let end = usize::from(hit.target_span.end_1based()).clamp(start, full.len());
        if end.saturating_sub(start) >= 15 {
            Some(full[start..end].to_vec())
        } else {
            Some(full)
        }
    }

    #[cfg(test)]
    pub(super) fn is_redundant_pdb70_member(
        cand_seq: &[Residue],
        cand_3mers: &[u16],
        admitted: &[(Vec<Residue>, Vec<u16>)],
        scratch: &mut pvault_core::search::AlignerScratch,
    ) -> bool {
        if cand_seq.len() < 15 || cand_3mers.is_empty() {
            return false;
        }
        for (adm_seq, adm_3mers) in admitted {
            let min_kmers = cand_3mers.len().min(adm_3mers.len());
            if min_kmers == 0 {
                continue;
            }
            // Fast 3-mer containment filter: >= 75% ID near-orthologs share >= 35% exact 3-mers.
            let overlap = Self::count_sorted_u16_overlap(cand_3mers, adm_3mers);
            if overlap.saturating_mul(100) < min_kmers.saturating_mul(35) {
                continue;
            }
            if pvault_core::search::align_pct_id_pass1(cand_seq, adm_seq, scratch)
                .is_some_and(|pct| pct >= 75)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn dedup_template_hits_by_sequence(
        p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        chains: &[pvault_core::types::RawP3dChainEntry],
        candidates: Vec<P3dStructuralSearchHitDto>,
        policy: TemplateDedupPolicy,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let mut state = TemplateDedupState::new(p3d, policy);
        pvault_core::search::with_tls_aligner_scratch(|scratch| {
            for hit in candidates {
                if state.try_admit_primary(p3d, chains, hit, scratch) {
                    return;
                }
            }
        });
        state.finalize()
    }

    fn rank_and_filter_template_candidates(
        mut candidates: Vec<P3dStructuralSearchHitDto>,
    ) -> Vec<P3dStructuralSearchHitDto> {
        if candidates.len() <= 1 {
            return candidates;
        }
        let has_good_cov = candidates.iter().any(|h| h.cov_query >= 30);
        if has_good_cov {
            let count_ge_30 = candidates.iter().filter(|h| h.cov_query >= 30).count();
            if count_ge_30 >= 2 {
                candidates.retain(|h| h.cov_query >= 30);
            }
        }
        candidates.sort_by(|a, b| {
            let sa = template_hit_composite_score(a);
            let sb = template_hit_composite_score(b);
            sb.total_cmp(&sa)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });
        candidates
    }

    pub(super) fn resolve_query_3di_seed(
        &self,
        spec: &ChainTemplateSearchSpec<'_>,
        direct_cids: &[P3dChainId],
    ) -> ColabFoldTemplateSearchSeed {
        // `CA-1` (`INV-1`): strictly blind 1D-FASTA template search bypasses all query-side `.p3d`
        // `BySeqHash`, accession, MSA-cluster, and PSSM-candidate 3Di/3D coordinate seeding.
        if spec.seed_policy == TemplateSeedPolicy::SequenceOnlyBlind {
            return ColabFoldTemplateSearchSeed::SequenceOnly;
        }
        let p3d = spec.p3d;
        let query_residues = spec.query_residues;
        let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
        let min_seed_len = ((query_len_u16.saturating_mul(7)) / 10).max(1);
        let mut candidate_cids: Vec<P3dChainId> = Vec::with_capacity(direct_cids.len() + 32);
        // Probe exact `BySeqHash` first so identical-length 100%-ID self/AFDB seeds trigger
        // `ProjectedQuery3DiSeed::select_best`'s `max_key` early-prune before unpacking `direct_cids`.
        candidate_cids.extend(
            p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                query_residues,
            ))),
        );
        candidate_cids.extend_from_slice(direct_cids);
        candidate_cids
            .extend(p3d.resolve_matching_chain_ids_for_accession(spec.q_id, min_seed_len));
        if let Some(bundle) = spec.msa_bundle {
            for c_hit in bundle.matched_clusters.iter().take(16) {
                if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                    candidate_cids
                        .extend(p3d.resolve_matching_chain_ids_for_accession(&c_acc, min_seed_len));
                }
            }
        }
        match ProjectedQuery3DiSeed::select_best(p3d, query_residues, candidate_cids) {
            Some(seed) => ColabFoldTemplateSearchSeed::StructuralProfile(seed),
            None => ColabFoldTemplateSearchSeed::SequenceOnly,
        }
    }

    pub(super) fn resolve_p3d_template_hits_for_chain(
        &self,
        spec: &ChainTemplateSearchSpec<'_>,
    ) -> Vec<P3dStructuralSearchHitDto> {
        resolve_with_experimental_fallback(spec.p3d, |sf| {
            self.resolve_p3d_template_hits_with_filter(spec, sf)
        })
    }

    fn collect_p3djoin_cids_for_pssm_pass2(
        &self,
        bundle: &SynthesizedMsaBundle,
        source_filter: P3dSourceFilter,
    ) -> Vec<P3dChainId> {
        let mut out = Vec::with_capacity(256);
        let mut seen: HashSet<u32> = HashSet::with_capacity(256);
        self.for_each_p3djoin_cluster_chain(
            bundle,
            source_filter,
            MAX_PSSM_P3DJOIN_CLUSTER_HARVEST,
            |cid| {
                if seen.insert(cid.get()) {
                    out.push(cid);
                    if out.len() >= MAX_PSSM_P3DJOIN_HARVEST_CIDS {
                        P3dJoinChainVisit::ReachedLimit
                    } else {
                        P3dJoinChainVisit::Added
                    }
                } else {
                    P3dJoinChainVisit::Skip
                }
            },
        );
        out
    }

    fn discover_pssm_p1d_template_candidates(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        msa_bundle: Option<&SynthesizedMsaBundle>,
        source_filter: P3dSourceFilter,
        is_multimer: bool,
    ) -> Vec<PssmP1dDiscoveredCandidate> {
        let Some(bundle) = msa_bundle else {
            return Vec::new();
        };
        let Some(pssm) = bundle.query_pssm.as_deref() else {
            return Vec::new();
        };
        if p3d.companion_p1d().index_view().syncmer_index().is_none() {
            return Vec::new();
        }
        let p3djoin_cids = self.collect_p3djoin_cids_for_pssm_pass2(bundle, source_filter);
        let spec = PssmP1dTemplateSearchSpec {
            query_residues,
            query_pssm: pssm,
            extra_stage0_cids: &p3djoin_cids,
            source_filter,
            config: PssmP1dSearchConfig::for_chain_mode(is_multimer),
        };
        p3d.search_pssm_p1d_template_candidates(&spec)
    }

    fn evaluate_template_candidates_for_strategy(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        search_seed: &ColabFoldTemplateSearchSeed,
        direct_cids: &[P3dChainId],
        pssm_candidates: Vec<PssmP1dDiscoveredCandidate>,
    ) -> Vec<P3dStructuralSearchHitDto> {
        match search_seed.evaluation_strategy() {
            TemplateEvaluationStrategy::WithProjectedSeed {
                states_3di,
                projected_atoms: proj_atoms,
            } => {
                let mut eval_cids = Vec::with_capacity(direct_cids.len() + pssm_candidates.len());
                let mut seen_eval: HashSet<P3dChainId> =
                    HashSet::with_capacity(direct_cids.len() + pssm_candidates.len());
                for &cid in direct_cids {
                    if seen_eval.insert(cid) {
                        eval_cids.push(cid);
                    }
                }
                for cand in &pssm_candidates {
                    if seen_eval.insert(cand.chain_id) {
                        eval_cids.push(cand.chain_id);
                    }
                }
                let mut mode1_hits = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
                    query_residues,
                    Some(states_3di),
                    proj_atoms,
                    &eval_cids,
                );
                let db_num_seqs = p3d.index_view().chains().len() as u64;
                mode1_hits
                    .retain(|h| passes_template_hit_gate_for_query(h, query_residues, db_num_seqs));

                if !pssm_candidates.is_empty() {
                    let surviving_cids: HashSet<u32> =
                        mode1_hits.iter().map(|h| h.chain_id).collect();
                    let missed_pssm: Vec<PssmP1dDiscoveredCandidate> = pssm_candidates
                        .into_iter()
                        .filter(|c| {
                            c.ka.e_value <= MAX_PSSM_MODE1_FALLBACK_E_VALUE
                                && !surviving_cids.contains(&c.chain_id.get())
                        })
                        .collect();
                    if !missed_pssm.is_empty() {
                        mode1_hits
                            .extend(p3d.materialize_pssm_template_hits(&missed_pssm, proj_atoms));
                    }
                }
                mode1_hits
            }
            TemplateEvaluationStrategy::SequenceOnly => {
                let mut direct_hits = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
                    query_residues,
                    None,
                    None,
                    direct_cids,
                );
                let db_num_seqs = p3d.index_view().chains().len() as u64;
                direct_hits
                    .retain(|h| passes_template_hit_gate_for_query(h, query_residues, db_num_seqs));
                let pssm_hits = p3d.materialize_pssm_template_hits(&pssm_candidates, None);
                merge_mode2_direct_and_pssm_hits(direct_hits, pssm_hits)
            }
        }
    }

    fn resolve_p3d_template_hits_with_filter(
        &self,
        spec: &ChainTemplateSearchSpec<'_>,
        source_filter: P3dSourceFilter,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let p3d = spec.p3d;
        let query_residues = spec.query_residues;
        if pvault_core::biophysics::is_low_complexity_template_region(query_residues) {
            return Vec::new();
        }
        let max_templates = MAX_COLABFOLD_M8_HITS_PER_CHAIN as usize;
        let direct_cids = self.collect_direct_p3d_template_candidates(
            p3d,
            spec.q_id,
            query_residues,
            spec.msa_bundle,
            source_filter,
            MAX_DIRECT_TEMPLATE_CANDIDATES,
        );
        let pssm_candidates = self.discover_pssm_p1d_template_candidates(
            p3d,
            query_residues,
            spec.msa_bundle,
            source_filter,
            spec.is_multimer,
        );

        let search_seed = if spec.seed_policy == TemplateSeedPolicy::SequenceOnlyBlind {
            self.resolve_query_3di_seed(spec, &[])
        } else {
            let mut seed_probe_cids = direct_cids.clone();
            for cand in &pssm_candidates {
                if cand.pct_id_1d >= 45 && !seed_probe_cids.contains(&cand.chain_id) {
                    seed_probe_cids.push(cand.chain_id);
                }
            }
            self.resolve_query_3di_seed(spec, &seed_probe_cids)
        };
        let projected_atoms = search_seed.projected_atoms();

        let mut candidates = Self::evaluate_template_candidates_for_strategy(
            p3d,
            query_residues,
            &search_seed,
            &direct_cids,
            pssm_candidates,
        );

        let view = p3d.index_view();
        let db_num_seqs = view.chains().len() as u64;
        let distinct_proteins = Self::count_distinct_candidate_proteins(view.chains(), &candidates);
        if distinct_proteins < TEMPLATE_3DI_FALLBACK_MIN_DISTINCT_PROTEINS {
            let limit = NonZeroU32::new(TEMPLATE_3DI_FALLBACK_LIMIT).unwrap_or(NonZeroU32::MIN);
            if let Ok(mut extra_hits) =
                p3d.search_3di_homologs_with_projected_atoms(&ProjectedStructuralSearchSpec {
                    input: search_seed.as_query_input(query_residues),
                    projected_atoms,
                    min_pct_id_3di: 0,
                    limit,
                    source_filter,
                    dedup_by_protein: !spec.is_multimer,
                    seed_policy: spec.seed_policy,
                })
            {
                extra_hits
                    .retain(|h| passes_template_hit_gate_for_query(h, query_residues, db_num_seqs));
                candidates.extend(extra_hits);
            }
        }
        candidates.retain(|h| passes_template_hit_gate_for_query(h, query_residues, db_num_seqs));
        let ranked = Self::rank_and_filter_template_candidates(candidates);
        Self::dedup_template_hits_by_sequence(
            Some(p3d),
            view.chains(),
            ranked,
            TemplateDedupPolicy::for_colabfold_chain(max_templates, spec.is_multimer),
        )
    }

    pub fn resolve_audit_p3d_novelty_hits(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
        is_multimer: bool,
    ) -> Vec<P3dStructuralSearchHitDto> {
        resolve_with_experimental_fallback(p3d, |sf| {
            self.resolve_audit_p3d_novelty_hits_with_filter(
                p3d,
                q_id,
                query_residues,
                matched_clusters,
                is_multimer,
                sf,
            )
        })
    }

    fn evaluate_audit_subsequence_fallback_hits(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        direct_cids: &[P3dChainId],
        source_filter: P3dSourceFilter,
        db_num_seqs: u64,
    ) -> Vec<P3dStructuralSearchHitDto> {
        if query_residues.len() < pvault_core::search::SYNCMER_BYPASS_QUERY_LEN
            || pvault_core::biophysics::is_low_complexity_template_region(query_residues)
        {
            return Vec::new();
        }
        let subseq_spec = SubsequenceP1dSearchSpec::for_query(query_residues, source_filter, 64);
        let subseq_cids: Vec<P3dChainId> = p3d
            .query_1d_syncmer_subsequence_candidates(&subseq_spec)
            .into_iter()
            .filter(|cid| !direct_cids.contains(cid))
            .collect();
        if subseq_cids.is_empty() {
            return Vec::new();
        }
        let mut subseq_hits = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
            query_residues,
            None,
            None,
            &subseq_cids,
        );
        subseq_hits
            .retain(|hit| passes_template_hit_gate_for_query(hit, query_residues, db_num_seqs));
        subseq_hits
    }

    fn resolve_audit_p3d_novelty_hits_with_filter(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
        is_multimer: bool,
        source_filter: P3dSourceFilter,
    ) -> Vec<P3dStructuralSearchHitDto> {
        const MAX_MONOMER_KABSCH_BACKFILL_HITS: usize = 4;
        if pvault_core::biophysics::is_low_complexity_template_region(query_residues) {
            return Vec::new();
        }
        let max_templates: usize = if is_multimer { 16 } else { 8 };
        let direct_cids = self.collect_audit_direct_p3d_candidates(
            p3d,
            q_id,
            query_residues,
            matched_clusters,
            source_filter,
            max_templates,
        );
        let want_fallback_scan =
            is_multimer || p3d.companion_p1d().index_view().syncmer_index().is_none();
        let db_num_seqs = p3d.index_view().chains().len() as u64;
        let seed_spec = ChainTemplateSearchSpec {
            p3d,
            q_id,
            query_residues,
            msa_bundle: None,
            is_multimer,
            seed_policy: TemplateSeedPolicy::AllowProjected3DiSeed,
        };
        let resolved_seed: std::cell::OnceCell<ColabFoldTemplateSearchSeed> =
            std::cell::OnceCell::new();
        let ensure_seed = || -> &ColabFoldTemplateSearchSeed {
            resolved_seed.get_or_init(|| {
                self.resolve_audit_query_3di_seed(&seed_spec, matched_clusters, &direct_cids)
            })
        };
        let mut candidates = if direct_cids.is_empty() {
            Vec::new()
        } else {
            let mut h = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
                query_residues,
                None,
                None,
                &direct_cids,
            );
            h.retain(|hit| passes_template_hit_gate_for_query(hit, query_residues, db_num_seqs));
            h
        };
        if candidates.is_empty() {
            candidates = Self::evaluate_audit_subsequence_fallback_hits(
                p3d,
                query_residues,
                &direct_cids,
                source_filter,
                db_num_seqs,
            );
        }
        if candidates.is_empty() && !want_fallback_scan {
            return Vec::new();
        }
        if candidates.is_empty() && want_fallback_scan {
            let search_seed = ensure_seed();
            candidates = Self::resolve_audit_fallback_3di_hits(
                &seed_spec,
                search_seed,
                &direct_cids,
                source_filter,
            );
        }
        candidates
            .retain(|hit| passes_template_hit_gate_for_query(hit, query_residues, db_num_seqs));
        let ranked = Self::rank_and_filter_template_candidates(candidates);
        let view = p3d.index_view();
        let mut deduped = Self::dedup_template_hits_by_sequence(
            None,
            view.chains(),
            ranked,
            TemplateDedupPolicy::uncapped_protein_diversity(max_templates),
        );
        if !is_multimer {
            let backfill_len = deduped.len().min(MAX_MONOMER_KABSCH_BACKFILL_HITS);
            if deduped[..backfill_len].iter().any(|h| h.tm_score.is_none())
                && let Some(atoms) = ensure_seed().projected_atoms()
            {
                superpose_single_chain_hits_kabsch_tm_only(
                    p3d,
                    atoms,
                    &mut deduped[..backfill_len],
                );
            }
        }
        deduped
    }

    /// Backfills authentic Kabsch `tm_score` (`superposed_rmsd_angstroms`, `fold_similarity_class`)
    /// across one or more query chains in a single flattened Rayon parallel pass (`INV-AUDIT-1-0-FREEZE-1`).
    pub fn backfill_audit_chains_kabsch_tm_scores(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        chains: &mut [AuditTmBackfillChain<'_>],
    ) {
        if chains.is_empty() {
            return;
        }
        let seeds: Vec<Option<CompactedProjectedAtoms>> = chains
            .par_iter()
            .map(|ch| {
                if ch.hits.iter().all(|h| h.tm_score.is_some()) {
                    return None;
                }
                let seed_spec = ChainTemplateSearchSpec {
                    p3d,
                    q_id: ch.q_id,
                    query_residues: ch.query_residues,
                    msa_bundle: None,
                    is_multimer: true,
                    seed_policy: TemplateSeedPolicy::AllowProjected3DiSeed,
                };
                match self.resolve_audit_query_3di_seed(
                    &seed_spec,
                    ch.matched_clusters,
                    ch.seed_hint_cids,
                ) {
                    ColabFoldTemplateSearchSeed::StructuralProfile(seed) => seed.projected_atoms,
                    ColabFoldTemplateSearchSeed::SequenceOnly => None,
                }
            })
            .collect();

        let mut work: Vec<KabschBackfillItem> = Vec::new();
        for (chain_slot, ch) in chains.iter().enumerate() {
            if seeds[chain_slot].is_none() {
                continue;
            }
            for (hit_idx, hit) in ch.hits.iter().enumerate() {
                if hit.tm_score.is_none()
                    && !hit.cigar.is_empty()
                    && let Some(cid) = P3dChainId::new(hit.chain_id)
                {
                    work.push(KabschBackfillItem {
                        chain_slot,
                        hit_idx,
                        cid,
                        query_span: hit.query_span,
                        target_span: hit.target_span,
                        cigar: hit.cigar.clone(),
                    });
                }
            }
        }
        if work.is_empty() {
            return;
        }
        let results = run_parallel_kabsch_tm_backfill(p3d, &seeds, work);
        for (chain_slot, hit_idx, out) in results {
            let hit = &mut chains[chain_slot].hits[hit_idx];
            hit.tm_score = Some(out.tm_score);
            hit.superposed_rmsd_angstroms = Some(out.superposed_rmsd);
            hit.fold_similarity_class = Some(out.fold_class);
            hit.fold_probability = Some(pvault_3d::compute_same_fold_probability(out.tm_score));
        }
    }

    fn resolve_audit_query_3di_seed(
        &self,
        seed_spec: &ChainTemplateSearchSpec<'_>,
        matched_clusters: &[TransitiveClusterHit],
        direct_cids: &[P3dChainId],
    ) -> ColabFoldTemplateSearchSeed {
        let mut search_seed = self.resolve_query_3di_seed(seed_spec, direct_cids);
        if matches!(search_seed, ColabFoldTemplateSearchSeed::SequenceOnly)
            && !matched_clusters.is_empty()
        {
            search_seed = self.resolve_audit_3di_seed_from_clusters(
                seed_spec.p3d,
                seed_spec.query_residues,
                matched_clusters,
            );
        }
        search_seed
    }

    fn resolve_audit_fallback_3di_hits(
        seed_spec: &ChainTemplateSearchSpec<'_>,
        search_seed: &ColabFoldTemplateSearchSeed,
        direct_cids: &[P3dChainId],
        source_filter: P3dSourceFilter,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let p3d = seed_spec.p3d;
        let query_residues = seed_spec.query_residues;
        let projected_atoms = search_seed.projected_atoms();
        let db_num_seqs = p3d.index_view().chains().len() as u64;
        let mut candidates = Vec::new();
        if let ColabFoldTemplateSearchSeed::StructuralProfile(seed) = search_seed
            && !direct_cids.is_empty()
        {
            candidates = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
                query_residues,
                Some(seed.as_slice()),
                projected_atoms,
                direct_cids,
            );
            candidates
                .retain(|hit| passes_template_hit_gate_for_query(hit, query_residues, db_num_seqs));
        }
        if candidates.is_empty() {
            let limit = NonZeroU32::new(8).unwrap_or(NonZeroU32::MIN);
            if let Ok(mut extra_hits) =
                p3d.search_3di_homologs_with_projected_atoms(&ProjectedStructuralSearchSpec {
                    input: search_seed.as_query_input(query_residues),
                    projected_atoms,
                    min_pct_id_3di: 0,
                    limit,
                    source_filter,
                    dedup_by_protein: false,
                    seed_policy: seed_spec.seed_policy,
                })
            {
                extra_hits.retain(|hit| {
                    passes_template_hit_gate_for_query(hit, query_residues, db_num_seqs)
                });
                candidates.extend(extra_hits);
            }
        }
        candidates
    }

    fn resolve_audit_3di_seed_from_clusters(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
    ) -> ColabFoldTemplateSearchSeed {
        let view = self.reader.index_view();
        let mut candidate_cids: Vec<P3dChainId> = Vec::with_capacity(8);
        for c_hit in matched_clusters.iter().take(4) {
            if let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(c_hit.centroid_seq_id) {
                candidate_cids.push(p3d_entry.chain_id);
                if candidate_cids.len() >= 8 {
                    break;
                }
            }
            for raw_sid in view.cluster_seq_id_range(c_hit.cluster_id).take(4) {
                if let Some(sid) = pvault_core::types::SeqId::new(raw_sid)
                    && let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(sid)
                {
                    candidate_cids.push(p3d_entry.chain_id);
                    if candidate_cids.len() >= 8 {
                        break;
                    }
                }
            }
            if candidate_cids.len() >= 8 {
                break;
            }
        }
        match ProjectedQuery3DiSeed::select_best(p3d, query_residues, candidate_cids) {
            Some(seed) => ColabFoldTemplateSearchSeed::StructuralProfile(seed),
            None => ColabFoldTemplateSearchSeed::SequenceOnly,
        }
    }

    fn collect_audit_direct_p3d_candidates(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
        source_filter: P3dSourceFilter,
        max_direct_candidates: usize,
    ) -> Vec<P3dChainId> {
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        // INV-CORE-CANDIDATE-NO-STARVE-2: probe exact `BySeqHash` (raw + SP mature + 1-aa
        // neo-N-term trimmed), verified header `ByAccession`, and `.p3djoin` / `matched_clusters`
        // strictly BEFORE raw 1D syncmers so mutant syncmer hits never fill `max_direct_candidates`
        // and starve exact-WT `.p3djoin` / `ByAccession` candidates.
        let (mut buf, query_len_u16, min_template_len) = seed_direct_p3d_candidate_buf(
            p3d,
            &p3d_view,
            &soa,
            DirectP3dSeedSpec {
                q_id,
                query_residues,
                source_filter,
                max_direct_candidates,
            },
        );
        let view = self.reader.index_view();
        for (idx, c_hit) in matched_clusters.iter().take(8).enumerate() {
            if buf.primary_len() >= max_direct_candidates {
                break;
            }
            if let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(c_hit.centroid_seq_id) {
                buf.extend(core::iter::once(p3d_entry.chain_id));
            }
            if idx < 4 {
                for raw_sid in view.cluster_seq_id_range(c_hit.cluster_id).take(32) {
                    if let Some(sid) = pvault_core::types::SeqId::new(raw_sid)
                        && let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(sid)
                    {
                        buf.extend(core::iter::once(p3d_entry.chain_id));
                    }
                }
            }
            if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                let c_len = if c_acc.contains('/') {
                    view.cluster_centroid_len(c_hit.cluster_id)
                        .unwrap_or(query_len_u16)
                } else {
                    min_template_len
                };
                buf.extend(p3d.resolve_matching_chain_ids_for_accession(&c_acc, c_len));
            }
        }
        buf.extend(p3d.query_1d_syncmer_candidates(
            query_residues,
            source_filter,
            max_direct_candidates.saturating_mul(4),
        ));
        buf.finalize(max_direct_candidates)
    }

    fn emit_p3d_template_hit(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        hit: &P3dStructuralSearchHitDto,
        state: &mut QueryChainTemplateEmitState<'_>,
    ) -> bool {
        let Some(cid) = P3dChainId::new(hit.chain_id) else {
            return false;
        };
        let Some(&chain_entry) = p3d.index_view().chains().get(hit.chain_id as usize) else {
            return false;
        };
        if chain_entry.span_len == 0 {
            return false;
        }
        let raw_id_src = hit_raw_accession_source(hit);
        let (template_id, pdb_chain_id) =
            split_colabfold_template_and_chain(raw_id_src, hit.chain_id);
        if state.template_mode == ColabFoldTemplateMode::M8Only
            && !is_wire_valid_pdb70_template_target(
                raw_id_src,
                &template_id,
                &pdb_chain_id,
                &hit.source,
            )
        {
            return false;
        }

        if let Some(&bound_cid) = state
            .bundle
            .bound_subjects
            .get(&(template_id.clone(), pdb_chain_id.clone()))
            && bound_cid != cid
        {
            return false;
        }

        let t_start = hit
            .target_span
            .start_1based()
            .clamp(1, chain_entry.span_len);
        let t_end = hit
            .target_span
            .end_1based()
            .clamp(t_start, chain_entry.span_len);

        let want_cif = state.template_mode == ColabFoldTemplateMode::M8AndCif
            && (state.bundle.admitted_cif_templates.contains(&template_id)
                || state.query_chain_cif_templates.len() < MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN);
        if want_cif {
            if !state.bundle.record_cif_hit(
                p3d,
                CifHitRecordSpec {
                    cid,
                    span_start_0based: chain_entry.span_start,
                    template_id: &template_id,
                    pdb_chain_id: &pdb_chain_id,
                    accession: &hit.accession,
                    description: &hit.description,
                    active_start: usize::from(t_start - 1),
                    active_end: usize::from(t_end),
                },
            ) {
                return false;
            }
            state.query_chain_cif_templates.insert(template_id.clone());
        } else if state.template_mode == ColabFoldTemplateMode::M8AndCif {
            state.bundle.deferred_cif_hits.push(DeferredCifHit {
                cid,
                span_start_0based: chain_entry.span_start,
                template_id: template_id.clone(),
                pdb_chain_id: pdb_chain_id.clone(),
                accession: hit.accession.clone(),
                description: hit.description.clone(),
                active_start: usize::from(t_start - 1),
                active_end: usize::from(t_end),
            });
        }
        state
            .bundle
            .bound_subjects
            .entry((template_id.clone(), pdb_chain_id.clone()))
            .or_insert(cid);

        if hit.aln_len == 0 || hit.cigar.is_empty() {
            return false;
        }
        let aln_len = hit.aln_len;
        let fident = f64::from(hit.matches_1d) / f64::from(aln_len);
        let mismatches = hit.mismatches_1d;
        let gap_opens = hit.gap_opens;
        let q_start = hit.query_span.start_1based();
        let q_end = hit.query_span.end_1based();

        let bit_score_bits = if hit.bit_score.is_finite() {
            hit.bit_score.max(0.0).round() + 0.0
        } else {
            0.0
        };
        let _ = writeln!(
            state.m8_text,
            "{q_id}\t{template_id}_{pdb_chain_id}\t{fident:.3}\t{aln_len}\t{mismatches}\t{gap_opens}\t{q_start}\t{q_end}\t{t_start}\t{t_end}\t{:.2e}\t{bit_score_bits:.0}\t{}",
            hit.e_value, hit.cigar
        );
        true
    }
}

struct QueryChainTemplateEmitState<'a> {
    template_mode: ColabFoldTemplateMode,
    query_chain_cif_templates: HashSet<String>,
    m8_text: String,
    bundle: &'a mut ColabFoldTemplateBundleState,
}

#[derive(Copy, Clone)]
struct CifHitRecordSpec<'a> {
    cid: P3dChainId,
    span_start_0based: u16,
    template_id: &'a str,
    pdb_chain_id: &'a str,
    accession: &'a str,
    description: &'a str,
    active_start: usize,
    active_end: usize,
}

struct DeferredCifHit {
    cid: P3dChainId,
    span_start_0based: u16,
    template_id: String,
    pdb_chain_id: String,
    accession: String,
    description: String,
    active_start: usize,
    active_end: usize,
}

#[derive(Default)]
pub(super) struct ColabFoldTemplateBundleState {
    bound_subjects: std::collections::HashMap<(String, String), P3dChainId>,
    admitted_cif_templates: HashSet<String>,
    pub(super) pending_cif_slices: Vec<PendingMmcifChainSlice>,
    deferred_cif_hits: Vec<DeferredCifHit>,
}

impl ColabFoldTemplateBundleState {
    fn record_cif_hit(
        &mut self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: CifHitRecordSpec<'_>,
    ) -> bool {
        if let Some(existing) = self
            .pending_cif_slices
            .iter_mut()
            .find(|s| s.template_id == spec.template_id && s.pdb_chain_id == spec.pdb_chain_id)
        {
            if existing.chain_id != spec.cid {
                return false;
            }
            let clamped_end = spec.active_end.min(existing.residues.len());
            let clamped_start = spec.active_start.min(clamped_end);
            if clamped_start < clamped_end {
                existing.active_ranges.push(clamped_start..clamped_end);
            }
            return true;
        }

        let Ok((full_frame, mean_quality_q, src)) = p3d.load_state0_frame(spec.cid) else {
            return false;
        };
        let full_len = full_frame.len();
        if full_len == 0 {
            return false;
        }
        let full_res = p3d
            .unpack_chain_residues(spec.cid)
            .ok()
            .filter(|v| v.len() == full_len)
            .unwrap_or_else(|| vec![Residue::A; full_len]);
        let clamped_end = spec.active_end.min(full_len);
        let clamped_start = spec.active_start.min(clamped_end);
        if clamped_start >= clamped_end {
            return false;
        }
        let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(src, mean_quality_q);
        let soa = p3d.index_view().soa_3d();
        let c_idx = spec.cid.get() as usize;
        let resolution = soa.resolution(c_idx);
        let release_date = soa.release_date(c_idx);
        let newly_admitted = self
            .admitted_cif_templates
            .insert(spec.template_id.to_owned());
        let mut active_ranges = Vec::with_capacity(2);
        active_ranges.push(clamped_start..clamped_end);
        self.pending_cif_slices.push(PendingMmcifChainSlice {
            template_id: spec.template_id.to_owned(),
            pdb_chain_id: spec.pdb_chain_id.to_owned(),
            chain_id: spec.cid,
            accession: spec.accession.to_owned(),
            description: spec.description.to_owned(),
            residues: full_res,
            frame: full_frame,
            span_start_1based: spec.span_start_0based.saturating_add(1),
            is_experimental: src.is_experimental(),
            mean_plddt,
            mean_b_factor,
            resolution,
            release_date,
            active_ranges,
        });
        if newly_admitted {
            self.replay_deferred_for_template(p3d, spec.template_id);
        }
        true
    }

    fn replay_deferred_for_template(
        &mut self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        template_id: &str,
    ) {
        let mut remaining = Vec::with_capacity(self.deferred_cif_hits.len());
        let mut matching = Vec::new();
        for item in core::mem::take(&mut self.deferred_cif_hits) {
            if item.template_id == template_id {
                matching.push(item);
            } else {
                remaining.push(item);
            }
        }
        self.deferred_cif_hits = remaining;
        for d in matching {
            let _ = self.record_cif_hit(
                p3d,
                CifHitRecordSpec {
                    cid: d.cid,
                    span_start_0based: d.span_start_0based,
                    template_id: &d.template_id,
                    pdb_chain_id: &d.pdb_chain_id,
                    accession: &d.accession,
                    description: &d.description,
                    active_start: d.active_start,
                    active_end: d.active_end,
                },
            );
        }
    }
}

pub(super) struct PendingMmcifChainSlice {
    pub(super) template_id: String,
    pub(super) pdb_chain_id: String,
    pub(super) chain_id: P3dChainId,
    pub(super) accession: String,
    pub(super) description: String,
    pub(super) residues: Vec<Residue>,
    pub(super) frame: AnchoredTorsionFrame,
    pub(super) span_start_1based: u16,
    pub(super) is_experimental: bool,
    pub(super) mean_plddt: Option<u8>,
    pub(super) mean_b_factor: Option<f32>,
    pub(super) resolution: Option<ExperimentalResolution>,
    pub(super) release_date: Option<StructureReleaseDate>,
    pub(super) active_ranges: Vec<core::ops::Range<usize>>,
}

#[must_use]
pub fn extract_bracket_tag(text: &str, key_eq: &str) -> Option<String> {
    let bracket_key = format!("[{key_eq}");
    let start = text.find(&bracket_key)? + bracket_key.len();
    let rest = &text[start..];
    let end = rest.find(']')?;
    let val = rest[..end].trim();
    (!val.is_empty()).then(|| val.to_owned())
}

#[must_use]
pub fn hit_raw_accession_source(hit: &P3dStructuralSearchHitDto) -> &str {
    if hit.accession.is_empty() {
        hit.secondary_accession.as_deref().unwrap_or("")
    } else {
        hit.accession.as_str()
    }
}

/// Local dimensionless heuristic template-ordering score for ranking admitted `ColabFold`
/// template candidates (`INV-TEMPLATE-PSSM-P1D-PASS2`).
///
/// **Not an `HHsearch` posterior homology probability or calibrated physical energy**: linearly
/// combines verified 3D fold quality (`max(TM-score, lDDT)` when finite, else `0.05` floor),
/// capped Karlin–Altschul bit-score (`min(bit_score / 300.0, 1.0)`, fail-closed `0.0` if
/// non-finite), 1D sequence identity (`1.5 * pct_id_1d / 100.0`), query coverage
/// (`clamp(cov_query / 100.0, 0.2, 1.0)`), and a `1.05x` tie-breaking preference for
/// high-resolution experimental structures (`<= 2.5 Å` or `B <= 40`) or confident predicted
/// models (`pLDDT >= 70`). All candidates have already passed statistical bit-score and
/// fold-purity admission gates (`passes_template_hit_gate`).
pub(super) fn template_hit_composite_score(h: &P3dStructuralSearchHitDto) -> f32 {
    let cov_factor = (f32::from(h.cov_query.max(20)) / 100.0).clamp(0.2, 1.0);
    let is_exp = StructureSource::is_experimental_label(&h.source);
    let quality_bonus = if (!is_exp && h.mean_plddt.is_some_and(|p| p >= 70))
        || (is_exp
            && (h.resolution_angstroms.is_some_and(|r| r <= 2.5)
                || (h.resolution_angstroms.is_none()
                    && h.mean_b_factor.is_some_and(|b| b <= 40.0))))
    {
        1.05
    } else {
        1.0
    };
    let bit_term = if h.bit_score.is_finite() {
        (h.bit_score.max(0.0) / 300.0).min(1.0)
    } else {
        0.0
    };
    let seq_id_term = (f32::from(h.pct_id_1d) / 100.0) * 1.5;
    let tm = h.tm_score.filter(|v| v.is_finite()).unwrap_or(0.0);
    let lddt = h.lddt.filter(|v| v.is_finite()).unwrap_or(0.0);
    let fold_quality = tm.max(lddt).max(0.05);
    (fold_quality * 1.5 + bit_term + seq_id_term) * cov_factor * quality_bonus
}

/// Identifies 4-character experimental PDB stems (`template_id.len() == 4`) that appear across `>= 2` query chains
/// in a multimer request and applies a heuristic `1.35x` co-complex ordering boost to
/// [`template_hit_composite_score`] so shared quaternary complexes float to the top of each
/// participating chain's already-gated template list (`INV-CF-QUATERNARY-EXP-5`).
pub fn boost_shared_quaternary_template_hits(per_chain_hits: &mut ChainStructuralHitCsr) {
    let num_chains = per_chain_hits.num_chains();
    let mut stem_chain_mask: std::collections::HashMap<String, (u64, HashSet<String>)> =
        std::collections::HashMap::new();
    for chain_idx in 0..num_chains {
        let bit = 1u64 << (chain_idx.min(63));
        for hit in per_chain_hits.hits_for_chain(chain_idx) {
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() == 4 {
                let entry = stem_chain_mask
                    .entry(stem)
                    .or_insert_with(|| (0, HashSet::new()));
                entry.0 |= bit;
                entry.1.insert(pdb_chain);
            }
        }
    }
    let shared_stems: HashSet<String> = stem_chain_mask
        .into_iter()
        .filter_map(|(stem, (mask, chains))| {
            (mask.count_ones() >= 2 && chains.len() >= 2).then_some(stem)
        })
        .collect();
    if shared_stems.is_empty() {
        return;
    }

    for chain_idx in 0..num_chains {
        per_chain_hits
            .hits_for_chain_mut(chain_idx)
            .sort_by(|a, b| {
                let stem_a =
                    normalize_colabfold_template_id(hit_raw_accession_source(a), a.chain_id);
                let stem_b =
                    normalize_colabfold_template_id(hit_raw_accession_source(b), b.chain_id);
                let mult_a = if shared_stems.contains(&stem_a) {
                    1.35
                } else {
                    1.0
                };
                let mult_b = if shared_stems.contains(&stem_b) {
                    1.35
                } else {
                    1.0
                };
                let sa = template_hit_composite_score(a) * mult_a;
                let sb = template_hit_composite_score(b) * mult_b;
                sb.total_cmp(&sa)
                    .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                    .then_with(|| a.chain_id.cmp(&b.chain_id))
            });
    }
}

/// Coalesces `.cif` chain entries sharing a `template_id` across query chains into a single
/// multi-chain `<template_id>.cif` via [`render_multichain_mmcif_with_metadata`]
/// (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`, `INV-CF-TEMPLATE-DATE-PARITY-4`).
pub(super) fn coalesce_pending_cif_slices(
    slices: &[PendingMmcifChainSlice],
) -> Vec<RenderedCifEntry> {
    let mut ordered_template_ids: Vec<&str> = Vec::new();
    for s in slices {
        if !ordered_template_ids.contains(&s.template_id.as_str()) {
            ordered_template_ids.push(s.template_id.as_str());
        }
    }

    let mut out = Vec::with_capacity(ordered_template_ids.len());
    for tid in ordered_template_ids {
        let mut chain_specs: Vec<MmcifChainSliceSpec<'_>> = Vec::new();
        let mut best_resolution: Option<ExperimentalResolution> = None;
        let mut earliest_release_date: Option<StructureReleaseDate> = None;
        for s in slices.iter().filter(|s| s.template_id == tid) {
            if chain_specs.iter().any(|c| c.chain_id == s.pdb_chain_id) {
                continue;
            }
            if let Some(res) = s.resolution
                && best_resolution.is_none_or(|prev| res < prev)
            {
                best_resolution = Some(res);
            }
            if let Some(rel) = s.release_date
                && earliest_release_date.is_none_or(|prev| rel < prev)
            {
                earliest_release_date = Some(rel);
            }
            chain_specs.push(MmcifChainSliceSpec {
                chain_id: &s.pdb_chain_id,
                accession: &s.accession,
                description: &s.description,
                residues: &s.residues,
                frame: &s.frame,
                span_start_1based: s.span_start_1based,
                temp_factors: ExportTempFactorTrack::from_frame_and_scalars(
                    &s.frame,
                    s.is_experimental,
                    s.mean_plddt,
                    s.mean_b_factor,
                ),
                active_ranges: &s.active_ranges,
            });
        }
        if chain_specs.is_empty() {
            continue;
        }
        chain_specs.sort_by(|a, b| a.chain_id.cmp(b.chain_id));
        if let Ok(cif_str) = render_multichain_mmcif_with_metadata(
            tid,
            &chain_specs,
            best_resolution,
            earliest_release_date,
        ) {
            out.push(RenderedCifEntry {
                filename: format!("{tid}.cif"),
                bytes: cif_str.into_bytes(),
            });
        }
    }
    out
}

/// Normalizes a `.p3d` chain accession (e.g. `"1APS_A"`, `"2LZM:A"`, or `"P0A6F5"`) into a lowercase
/// `ColabFold`-compatible template stem (`"1aps"`, `"2lzm"`, `"p0a6f5"`) by stripping `<pdb>_<chain>` / `<pdb>:<chain>`
/// suffixes prior to alphanumeric filtering (`INV-CF-M8-FORMAT-4`).
#[must_use]
pub fn normalize_colabfold_template_id(raw_id_src: &str, fallback_chain_id: u32) -> String {
    let base_stem = raw_id_src.split(['_', ':']).next().unwrap_or(raw_id_src);
    let template_id: String = base_stem
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(12)
        .collect::<String>()
        .to_ascii_lowercase();
    if template_id.is_empty() {
        format!("p3d{fallback_chain_id}")
    } else {
        template_id
    }
}

/// Validates that a `pdb70.m8` target emitted under [`ColabFoldTemplateMode::M8Only`] is an
/// experimental 4-character wwPDB ID whose `{template_id}_{pdb_chain_id}` token is accepted
/// verbatim by [`PdbTemplateId::parse_wire_id`] (`GET /template/{ids}`), filtering out >4-char
/// AFDB/UniProt fallback stems and synthetic `p3d<N>` fallback IDs.
#[must_use]
fn is_wire_valid_pdb70_template_target(
    raw_id_src: &str,
    template_id: &str,
    pdb_chain_id: &str,
    source_label: &str,
) -> bool {
    if !StructureSource::is_experimental_label(source_label) {
        return false;
    }
    let raw_base = raw_id_src.split(['_', ':']).next().unwrap_or("");
    if raw_base.len() != 4 || !raw_base.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    let mut wire_buf = [0u8; 9];
    let t_bytes = template_id.as_bytes();
    let c_bytes = pdb_chain_id.as_bytes();
    if t_bytes.len() != 4 || c_bytes.is_empty() || c_bytes.len() > 4 {
        return false;
    }
    wire_buf[..4].copy_from_slice(t_bytes);
    wire_buf[4] = b'_';
    wire_buf[5..5 + c_bytes.len()].copy_from_slice(c_bytes);
    let Ok(wire_str) = core::str::from_utf8(&wire_buf[..5 + c_bytes.len()]) else {
        return false;
    };
    PdbTemplateId::parse_wire_id(wire_str).is_some()
}

/// Splits a `.p3d` chain accession (e.g. `"1GLA_B"`, `"2LZM:c"`, or `"P0A6F5"`) into its lowercase
/// `ColabFold` `<template_id>` stem (`"1gla"`, `"2lzm"`, `"p0a6f5"`) and case-preserved
/// `<pdb_chain_id>` (`"B"`, `"c"`, `"A"`), defaulting to `"A"` when no `<pdb>_<chain>` suffix is
/// present (`INV-CF-QUATERNARY-EXP-5`).
#[must_use]
pub fn split_colabfold_template_and_chain(
    raw_id_src: &str,
    fallback_chain_id: u32,
) -> (String, String) {
    let template_id = normalize_colabfold_template_id(raw_id_src, fallback_chain_id);
    let is_afdb = raw_id_src
        .get(..3)
        .is_some_and(|p| p.eq_ignore_ascii_case("AF-"));
    let pdb_chain_id = if !is_afdb && let Some((_, suffix)) = raw_id_src.split_once(['_', ':']) {
        let cleaned: String = suffix
            .chars()
            .take_while(|c| !matches!(c, '_' | ':' | ' ' | '\t' | '|'))
            .filter(char::is_ascii_alphanumeric)
            .take(4)
            .collect();
        if cleaned.is_empty() {
            "A".to_owned()
        } else {
            cleaned
        }
    } else {
        "A".to_owned()
    };
    (template_id, pdb_chain_id)
}

/// Per-chain request descriptor for batched parallel Kabsch `tm_score` backfilling on
/// multimer shared PDB assemblies (`INV-AUDIT-1-0-FREEZE-1`).
pub struct AuditTmBackfillChain<'a> {
    pub q_id: &'a str,
    pub query_residues: &'a [Residue],
    pub matched_clusters: &'a [TransitiveClusterHit],
    pub seed_hint_cids: &'a [P3dChainId],
    pub hits: &'a mut [P3dStructuralSearchHitDto],
}

struct KabschBackfillItem {
    chain_slot: usize,
    hit_idx: usize,
    cid: P3dChainId,
    query_span: ConstructSpan1,
    target_span: ModelAtomSpan1,
    cigar: String,
}

#[derive(Copy, Clone)]
struct KabschTmOutcome {
    tm_score: f32,
    superposed_rmsd: f32,
    fold_class: FoldSimilarityClass,
}

/// Decodes query-centric `MMseqs2`/SAM CIGAR (`INV-CIGAR-MMSEQS-BIJECTION-1`) into 0-based
/// `(query_pos, target_pos)` match pairs in $O(L)$ time without re-running Smith-Waterman DP.
fn decode_cigar_aligned_pairs(
    query_span: ConstructSpan1,
    target_span: ModelAtomSpan1,
    cigar: &str,
    out: &mut Vec<(u16, u16)>,
) {
    out.clear();
    let mut q_pos = query_span.start().get().saturating_sub(1);
    let mut t_pos = target_span.start().get().saturating_sub(1);
    let mut run: u32 = 0;
    for b in cigar.bytes() {
        if b.is_ascii_digit() {
            run = run.saturating_mul(10).saturating_add(u32::from(b - b'0'));
            continue;
        }
        let count = run.max(1);
        run = 0;
        match b {
            b'M' | b'=' | b'X' => {
                let n = usize::try_from(count).unwrap_or(0);
                out.reserve(n);
                for _ in 0..n {
                    out.push((q_pos, t_pos));
                    q_pos = q_pos.saturating_add(1);
                    t_pos = t_pos.saturating_add(1);
                }
            }
            b'I' => {
                q_pos = q_pos.saturating_add(u16::try_from(count).unwrap_or(u16::MAX));
            }
            b'D' => {
                t_pos = t_pos.saturating_add(u16::try_from(count).unwrap_or(u16::MAX));
            }
            _ => {}
        }
    }
}

fn evaluate_single_kabsch_tm(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    projected_atoms: &CompactedProjectedAtoms,
    item: &KabschBackfillItem,
    aligned_pairs: &mut Vec<(u16, u16)>,
    paired_q: &mut Vec<BackboneResidueAtoms>,
    paired_t: &mut Vec<BackboneResidueAtoms>,
) -> Option<KabschTmOutcome> {
    decode_cigar_aligned_pairs(
        item.query_span,
        item.target_span,
        &item.cigar,
        aligned_pairs,
    );
    if aligned_pairs.len() < 3 {
        return None;
    }
    let (t_frame, _, _) = p3d.load_state0_frame(item.cid).ok()?;
    let t_res = p3d.unpack_chain_residues(item.cid).ok()?;
    if t_res.len() != t_frame.len() {
        return None;
    }
    let t_atoms = t_frame.reconstruct_full(&t_res).ok()?;
    paired_q.clear();
    paired_t.clear();
    paired_q.reserve(aligned_pairs.len());
    paired_t.reserve(aligned_pairs.len());
    for &(qp, tp) in aligned_pairs.iter() {
        if let Some(&Some(dense_idx)) = projected_atoms.query_to_dense.get(usize::from(qp))
            && let (Some(&qa), Some(&ta)) = (
                projected_atoms.dense_atoms.get(usize::from(dense_idx)),
                t_atoms.get(usize::from(tp)),
            )
        {
            paired_q.push(qa);
            paired_t.push(ta);
        }
    }
    if paired_q.len() < 3 {
        return None;
    }
    let tm_res = compute_kabsch_tm_score_normalized(paired_q, paired_t, t_atoms.len());
    Some(KabschTmOutcome {
        tm_score: tm_res.tm_score,
        superposed_rmsd: tm_res.superposed_rmsd,
        fold_class: tm_res.fold_class,
    })
}

fn run_parallel_kabsch_tm_backfill(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    seeds: &[Option<CompactedProjectedAtoms>],
    work: Vec<KabschBackfillItem>,
) -> Vec<(usize, usize, KabschTmOutcome)> {
    let prefetch_cids: Vec<P3dChainId> = work.iter().map(|item| item.cid).collect();
    p3d.prefetch_state0_frames(&prefetch_cids);

    work.into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(aligned_pairs, paired_q, paired_t), item| {
                let atoms = seeds[item.chain_slot].as_ref()?;
                let out = evaluate_single_kabsch_tm(
                    p3d,
                    atoms,
                    &item,
                    aligned_pairs,
                    paired_q,
                    paired_t,
                )?;
                Some((item.chain_slot, item.hit_idx, out))
            },
        )
        .flatten()
        .collect()
}

fn superpose_single_chain_hits_kabsch_tm_only(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    projected_atoms: &CompactedProjectedAtoms,
    hits: &mut [P3dStructuralSearchHitDto],
) {
    let work: Vec<KabschBackfillItem> = hits
        .iter()
        .enumerate()
        .filter(|(_, h)| h.tm_score.is_none() && !h.cigar.is_empty())
        .filter_map(|(hit_idx, h)| {
            P3dChainId::new(h.chain_id).map(|cid| KabschBackfillItem {
                chain_slot: 0,
                hit_idx,
                cid,
                query_span: h.query_span,
                target_span: h.target_span,
                cigar: h.cigar.clone(),
            })
        })
        .collect();
    if work.is_empty() {
        return;
    }
    let seeds = [Some(projected_atoms.clone())];
    for (_, hit_idx, out) in run_parallel_kabsch_tm_backfill(p3d, &seeds, work) {
        let hit = &mut hits[hit_idx];
        hit.tm_score = Some(out.tm_score);
        hit.superposed_rmsd_angstroms = Some(out.superposed_rmsd);
        hit.fold_similarity_class = Some(out.fold_class);
        hit.fold_probability = Some(pvault_3d::compute_same_fold_probability(out.tm_score));
    }
}

#[cfg(test)]
mod kabsch_backfill_tests {
    use super::*;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, TaxId};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};
    use std::f32::consts::PI;

    #[test]
    fn superpose_kabsch_tm_only_matches_direct_atoms_on_gapped_cigar() -> anyhow::Result<()> {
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
        let p3d_path = dir.path().join("kabsch_tm_only.p3d");
        let mut writer = StructureVaultWriter::new();
        writer.add_chain(P3dChainInput {
            accession: "8BIK_A".to_owned(),
            secondary_accession: None,
            description: "Synthetic PDB chain".to_owned(),
            tax_id: TaxId::new(9606),
            residues: chain_res.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(chain_res.len())?)
                .ok_or_else(|| anyhow::anyhow!("invalid span"))?,
            resolution: ExperimentalResolution::from_angstroms(2.50),
            source: StructureSource::WwPdb,
            col0_quality_q: 25,
            col1_worst_quality_q: 25,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        writer.finish(&p3d_path)?;

        let p3d = StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path)?)?;
        let mut gapped_query = chain_res;
        gapped_query.insert(15, Residue::G);
        gapped_query.remove(35);
        let projected_atoms = CompactedProjectedAtoms {
            dense_atoms: atoms,
            query_to_dense: (0..gapped_query.len())
                .map(|i| {
                    if i < 15 {
                        u16::try_from(i).ok()
                    } else if i == 15 {
                        None
                    } else if i <= 35 {
                        u16::try_from(i - 1).ok()
                    } else {
                        u16::try_from(i).ok()
                    }
                })
                .collect(),
        };
        let cid0 = P3dChainId::new(0).ok_or_else(|| anyhow::anyhow!("cid 0"))?;
        let direct_with_atoms = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
            &gapped_query,
            None,
            Some(&projected_atoms),
            &[cid0],
        );
        let mut direct_1d = p3d.evaluate_direct_template_candidates_with_3di_and_atoms(
            &gapped_query,
            None,
            None,
            &[cid0],
        );
        assert_eq!(direct_with_atoms.len(), 1);
        assert_eq!(direct_1d.len(), 1);
        assert!(direct_1d[0].tm_score.is_none());
        assert!(
            direct_1d[0].cigar.contains('I') && direct_1d[0].cigar.contains('D'),
            "expected gapped CIGAR with I and D, got {}",
            direct_1d[0].cigar
        );
        superpose_single_chain_hits_kabsch_tm_only(&p3d, &projected_atoms, &mut direct_1d);
        assert_eq!(direct_1d[0].tm_score, direct_with_atoms[0].tm_score);
        assert_eq!(
            direct_1d[0].superposed_rmsd_angstroms,
            direct_with_atoms[0].superposed_rmsd_angstroms
        );
        assert_eq!(
            direct_1d[0].fold_similarity_class,
            direct_with_atoms[0].fold_similarity_class
        );
        assert!(direct_1d[0].tm_score.is_some_and(|tm| tm > 0.85));
        Ok(())
    }
}
