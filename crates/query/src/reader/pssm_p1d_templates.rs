//! Always-On MSA-PSSM Pass-2 Remote Template Discovery on `structures.p3d.p1d`
//! (`pvault_query::reader::pssm_p1d_templates`, `INV-TEMPLATE-PSSM-P1D-PASS2`).

use super::search_3di::{
    CompactedProjectedAtoms, Query3dAtomsView, estimate_alignment_tm_score,
    resolve_chain_dto_provenance, resolve_chain_header_and_tax,
};
use pvault_3d::metrics::{
    FoldSimilarityClass, LddtInclusionRadius, compute_ca_lddt_normalized,
    compute_kabsch_tm_score_normalized,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::packed::{packed_5bit_byte_len, unpack_residue_at, unpack_residues_5bit_into};
use pvault_core::search::{
    CompositionBiasMode, KarlinAltschulParams, KarlinAltschulStats, LocalCigarAlignment,
    PssmLocalSwOptions, QueryPssmProfile, StripedLocalSwPssmI16,
    align_pssm_local_sw_scratch_target_with_score_floor,
    compute_local_pairwise_karlin_altschul_stats, homolog_centroid_len_bounds,
    min_local_pairwise_raw_score_for_e_value, with_tls_aligner_scratch,
};
use pvault_core::simd::{max_u16_64, prefetch_read_l1, visit_packed_residue_blocks_5bit};
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::{
    ByteExtent, CentroidCol0, Construct, ModelAtom, P3dChainId, RawConformationEntry, Residue,
    STATE3DI_CHECKPOINT_STRIDE,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::format::{
    ChainPriorityRankKey, P3dPinnedIndexView, P3dSourceFilter, P3dStructuralSearchHitDto,
};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::syncmer_index::SYNCMER_SHORTLIST_GATE;
use rayon::prelude::*;
use std::collections::HashMap;

/// Raw Stage-1 `TopKU64Selector` shortlist capacity prior to `(seq_hash64, span_len)` and
/// canonical protein deduplication (`INV-TEMPLATE-PSSM-P1D-PASS2`).
const STAGE1_PSSM_3MER_RAW_SHORTLIST: usize = 16_384;
/// Minimum bit-score floor for unsuperposed Mode-2 (`SequenceOnly`) PSSM template emission.
pub(crate) const MIN_PSSM_SEQ_ONLY_BIT_SCORE: f64 = 35.0;
/// Maximum Karlin–Altschul E-value for unsuperposed Mode-2 (`SequenceOnly`) PSSM template emission.
pub(crate) const MAX_PSSM_SEQ_ONLY_E_VALUE: f64 = 1e-4;
/// Maximum Karlin–Altschul E-value for Mode-1 PSSM-direct Kabsch fallback when joint 1D+3Di misses
/// (strictly 3D Kabsch-gated by `TM >= 0.45` or `lDDT >= 0.50 && RMSD <= 4.5 Å`).
pub(crate) const MAX_PSSM_MODE1_FALLBACK_E_VALUE: f64 = 1.0;

/// Minimum query-anchored target length ratio (`40%`, floored at `20 aa`) and multi-domain upper
/// bound (`6x query_len`, clamped to `[512, 2_048]`) for `.p3d.p1d` template discovery.
#[inline]
#[must_use]
pub(crate) const fn pssm_p1d_template_len_bounds(query_len: usize) -> (u16, u16) {
    let (base_min, _) = homolog_centroid_len_bounds(query_len);
    let q_u16 = if query_len > u16::MAX as usize {
        u16::MAX
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "query_len is explicitly guarded <= u16::MAX"
        )]
        {
            query_len as u16
        }
    };
    let six_x = q_u16.saturating_mul(6);
    let max_u16 = if six_x < 512 {
        512
    } else if six_x > 2_048 {
        2_048
    } else {
        six_x
    };
    let min_u16 = if base_min > max_u16 {
        max_u16
    } else {
        base_min
    };
    (min_u16, max_u16)
}

/// Bounded configuration parameters for MSA-PSSM Pass-2 template search on `structures.p3d.p1d`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct PssmP1dSearchConfig {
    pub(crate) stage1_dp_cap: usize,
    pub(crate) returned_hit_cap: usize,
    pub(crate) chains_per_protein_cap: usize,
    pub(crate) e_value_ceiling: f64,
}

impl PssmP1dSearchConfig {
    pub(crate) const DEFAULT: Self = Self {
        stage1_dp_cap: 1_024,
        returned_hit_cap: 224,
        chains_per_protein_cap: 1,
        e_value_ceiling: 1.0,
    };

    #[inline]
    #[must_use]
    pub(crate) const fn for_chain_mode(is_multimer: bool) -> Self {
        Self {
            chains_per_protein_cap: if is_multimer { 3 } else { 1 },
            ..Self::DEFAULT
        }
    }
}

/// Cohesive input specification for [`StructureVaultProjectedSearchExt::search_pssm_p1d_template_candidates`].
pub(crate) struct PssmP1dTemplateSearchSpec<'a> {
    pub(crate) query_residues: &'a [Residue],
    pub(crate) query_pssm: &'a QueryPssmProfile,
    /// High-priority experimental `.p3d` chains harvested transitively from matched `UniRef30`
    /// clusters via `.p3djoin` v10 (`clusters_with_3d` + `cluster_pdb_entries`), merged directly
    /// into Stage-1 deduplication and Local SW PSSM DP scoring.
    pub(crate) extra_stage0_cids: &'a [P3dChainId],
    pub(crate) source_filter: P3dSourceFilter,
    pub(crate) config: PssmP1dSearchConfig,
}

/// Compact Stage-2 surviving PSSM alignment candidate on `structures.p3d.p1d`.
#[derive(Clone, Debug)]
pub(crate) struct PssmP1dDiscoveredCandidate {
    pub(crate) chain_id: P3dChainId,
    pub(crate) scaled_score: i32,
    pub(crate) ka: KarlinAltschulStats,
    pub(crate) pct_id_1d: u8,
    pub(crate) cov_query: u8,
    pub(crate) cov_target: u8,
    pub(crate) alignment: LocalCigarAlignment<Construct, ModelAtom>,
    pub(crate) aligned_pairs: Vec<(u16, u16)>,
}

/// Explicit fail-closed 3D superposition outcome for Mode-1/Mode-2 PSSM template materialization.
#[derive(Copy, Clone, Debug)]
enum PssmSuperpositionOutcome {
    Verified {
        tm_score: f32,
        rmsd: f32,
        lddt: f32,
        fold_class: FoldSimilarityClass,
    },
    UnmodeledAbstention,
    CorruptOrMissingTargetFrame,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Stage1UniqueRep {
    chain_id: P3dChainId,
    /// Ascending rank key (`0` = transitive `.p3djoin` hit; `>= 1` = inverted PSSM diagonal rank).
    primary_rank: u32,
    priority: ChainPriorityRankKey,
}

impl Stage1UniqueRep {
    #[inline]
    fn cmp_best_first(self, other: Self) -> core::cmp::Ordering {
        self.primary_rank
            .cmp(&other.primary_rank)
            .then_with(|| self.priority.cmp(&other.priority))
            .then_with(|| self.chain_id.get().cmp(&other.chain_id.get()))
    }
}

/// Strict profile significance & coverage gate for unsuperposed Mode-2 (`SequenceOnly`) PSSM
/// template hits (and intact unmodeled-region Mode-1 fallbacks), upholding `>= 95%` non-self
/// CATH same-fold precision (`false_fold_fdr <= 0.05`).
#[inline]
#[must_use]
pub(crate) fn passes_pssm_sequence_only_template_gate(h: &P3dStructuralSearchHitDto) -> bool {
    if !h.bit_score.is_finite() || !h.e_value.is_finite() {
        return false;
    }
    let min_bits =
        crate::service::colabfold::min_template_hit_bit_score(h).max(MIN_PSSM_SEQ_ONLY_BIT_SCORE);
    if f64::from(h.bit_score) < min_bits || h.e_value > MAX_PSSM_SEQ_ONLY_E_VALUE {
        return false;
    }
    if h.aln_len < 30 || h.cigar.is_empty() || h.pct_id_1d < 15 {
        return false;
    }
    h.cov_query >= 40 || (h.cov_target >= 70 && h.aln_len >= 40)
}

/// L1-resident (`31.25 KiB`) direct-mapped 2-slot MMseqs2-style PSSM 3-mer banded diagonal
/// prefilter (Steinegger & Söding 2017, *Nat. Biotechnol.* 35:1026–1028; `INV-TEMPLATE-PSSM-P1D-PASS2`).
///
/// Indexes every canonical 20-AA 3-mer (`20^3 = 8,000`) whose biased position-specific PSSM
/// log-odds sum `S(q, a0) + S(q+1, a1) + S(q+2, a2) >= T_3mer`, storing the top-2 `(score << 6) | q_band`
/// postings directly in `lut[kmer]` with zero CSR indirection. Uses 8-residue diagonal bands
/// (`pos >> 3`, `64` bins = `512`-residue wrap modulus) plus adjacent-band summation
/// (`bins[d] + bins[(d+1)&63]`) so remote alignments with loop indels up to `±15` residues
/// accumulate coherently into a single peak, normalized by exact LUT-derived length background.
struct Pssm3MerDiagonalPrefilter {
    /// Direct-mapped top-2 `(score_clamped << 6) | ((q_pos >> 3) & 63)` entries (`0` = empty).
    lut: Box<[[u16; 2]]>,
    /// LUT-derived background score per 256 target residues in a 2-band window (`1.05 * E[2-band/res]`).
    bg_per_256_res: u32,
}

impl Pssm3MerDiagonalPrefilter {
    const SPACE: usize = 8_000;
    const MAX_COL_AAS: usize = 7;

    #[expect(clippy::cast_possible_truncation, reason = "aa < 20 fits in u8")]
    fn build_top_column_aas(
        pssm: &QueryPssmProfile,
    ) -> Vec<([(u8, i16); Self::MAX_COL_AAS], usize)> {
        let q_len = pssm.len();
        let comp_bias = pssm.local_comp_bias();
        let mut col_top: Vec<([(u8, i16); Self::MAX_COL_AAS], usize)> = Vec::with_capacity(q_len);
        for qi in 0..q_len {
            let row = pssm.row(qi);
            let qb = i16::from(comp_bias.get(qi).copied().unwrap_or(0));
            let mut all_aa: [(u8, i16); 20] = [(0, i16::MIN); 20];
            for (aa, slot) in all_aa.iter_mut().enumerate() {
                *slot = (aa as u8, i16::from(row[aa]) + qb);
            }
            all_aa.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let floor = (all_aa[0].1 - 7).max(-2);
            let mut top = [(0u8, i16::MIN); Self::MAX_COL_AAS];
            let mut n = 0usize;
            for &(aa, sc) in all_aa.iter().take(Self::MAX_COL_AAS) {
                if sc >= floor {
                    top[n] = (aa, sc);
                    n += 1;
                }
            }
            col_top.push((top, n));
        }
        col_top
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "kmer < 8000, score clamped to 1..=255, and q_band < 64 fit in u16; bg_per_256_res <= 2000 fits in u32"
    )]
    fn build(pssm: &QueryPssmProfile) -> Self {
        let mut lut = vec![[0u16; 2]; Self::SPACE].into_boxed_slice();
        let q_len = pssm.len();
        if q_len < 3 {
            return Self {
                lut,
                bg_per_256_res: 0,
            };
        }

        let threshold: i16 = if q_len < 80 {
            10
        } else if q_len > 300 {
            13
        } else {
            11
        };
        let col_top = Self::build_top_column_aas(pssm);

        for qi in 0..(q_len - 2) {
            let (t0, n0) = col_top[qi];
            let (t1, n1) = col_top[qi + 1];
            let (t2, n2) = col_top[qi + 2];
            if n0 == 0 || n1 == 0 || n2 == 0 {
                continue;
            }
            let max1 = t1[0].1;
            let max2 = t2[0].1;
            let q_band = ((qi >> 3) & 63) as u16;
            for &(a0, s0) in &t0[..n0] {
                if s0 + max1 + max2 < threshold {
                    break;
                }
                let base0 = usize::from(a0) * 400;
                for &(a1, s1) in &t1[..n1] {
                    if s0 + s1 + max2 < threshold {
                        break;
                    }
                    let base01 = base0 + usize::from(a1) * 20;
                    for &(a2, s2) in &t2[..n2] {
                        let tot = s0 + s1 + s2;
                        if tot < threshold {
                            break;
                        }
                        let kmer = base01 + usize::from(a2);
                        let packed = (tot.clamp(1, 255).cast_unsigned() << 6) | q_band;
                        let slot = &mut lut[kmer];
                        if packed > slot[0] {
                            if (slot[0] & 63) != q_band {
                                slot[1] = slot[0];
                            }
                            slot[0] = packed;
                        } else if (slot[0] & 63) != q_band && packed > slot[1] {
                            slot[1] = packed;
                        }
                    }
                }
            }
        }

        // Exact expected random 2-band score per 256 target residues:
        // E[score/res in 2 of 64 bins] = (sum_lut_scores / 8000) * (2 / 64); scale by 1.05 * 256 ~= 269.
        // 269 / (8000 * 32) ~= 1 / 950.
        let mut total_lut_score: u64 = 0;
        for pair in &lut {
            total_lut_score += u64::from(pair[0] >> 6) + u64::from(pair[1] >> 6);
        }
        let bg_per_256_res = (total_lut_score / 950).max(16) as u32;

        Self {
            lut,
            bg_per_256_res,
        }
    }

    #[inline]
    fn accumulate_3mer(&self, kmer: usize, t_band: usize, bins: &mut [u16; 64]) -> bool {
        let pair = self.lut[kmer];
        let p0 = pair[0];
        if p0 != 0 {
            let d0 = t_band.wrapping_sub(usize::from(p0 & 63)) & 63;
            bins[d0] = bins[d0].saturating_add(p0 >> 6);
            let p1 = pair[1];
            if p1 != 0 {
                let d1 = t_band.wrapping_sub(usize::from(p1 & 63)) & 63;
                bins[d1] = bins[d1].saturating_add(p1 >> 6);
            }
            true
        } else {
            false
        }
    }

    /// Scores a 5-bit packed `.p3d.p1d` sequence directly from `mmap` with zero heap allocations,
    /// returning length-adjusted indel-tolerant 2-band peak PSSM 3-mer diagonal score.
    #[inline]
    fn score_packed_5bit(&self, packed_aa: &[u8], len: u16) -> u16 {
        if len < 3 {
            return 0;
        }
        let mut bins = [0u16; 64];
        let mut a0: usize = 0;
        let mut a1: usize = 0;
        let mut valid_run: u8 = 0;
        let mut any_hit = false;

        let tail_start = visit_packed_residue_blocks_5bit(packed_aa, len, |base, block| {
            let b_usize = usize::from(base);
            for (k, &res) in block.iter().enumerate() {
                let code = res.as_usize();
                if code < 20 {
                    if valid_run >= 2 {
                        let kmer = a0 * 400 + a1 * 20 + code;
                        let t_band = (b_usize + k - 2) >> 3;
                        if self.accumulate_3mer(kmer, t_band, &mut bins) {
                            any_hit = true;
                        }
                    } else {
                        valid_run += 1;
                    }
                    a0 = a1;
                    a1 = code;
                } else {
                    valid_run = 0;
                }
            }
        });
        for t_idx in tail_start..len {
            let Some(res) = CentroidCol0::new(t_idx).and_then(|p| unpack_residue_at(packed_aa, p))
            else {
                break;
            };
            let code = res.as_usize();
            if code < 20 {
                if valid_run >= 2 {
                    let kmer = a0 * 400 + a1 * 20 + code;
                    let t_band = (usize::from(t_idx) - 2) >> 3;
                    if self.accumulate_3mer(kmer, t_band, &mut bins) {
                        any_hit = true;
                    }
                } else {
                    valid_run += 1;
                }
                a0 = a1;
                a1 = code;
            } else {
                valid_run = 0;
            }
        }
        if !any_hit {
            return 0;
        }

        let mut adj = [0u16; 64];
        for d in 0..64 {
            adj[d] = bins[d].saturating_add(bins[(d + 1) & 63]);
        }
        let peak = max_u16_64(&adj);
        let bg = u16::try_from((u32::from(len) * self.bg_per_256_res) >> 8).unwrap_or(u16::MAX);
        peak.saturating_sub(bg)
    }
}

fn select_protein_diverse_prefix<S: VaultStorage, T>(
    p3d: &StructureVaultReader<S>,
    items: Vec<T>,
    cid_of: impl Fn(&T) -> P3dChainId,
    max_per_protein: usize,
    limit: usize,
) -> Vec<T> {
    if items.len() <= limit || limit == 0 {
        return items;
    }
    let cap_per_protein = max_per_protein.max(1);
    let mut primary: Vec<T> = Vec::with_capacity(limit);
    let mut overflow: Vec<T> = Vec::with_capacity(limit.min(items.len()));
    let mut counts: HashMap<String, usize> = HashMap::with_capacity(limit);

    for item in items {
        let cid = cid_of(&item);
        let key_opt = p3d
            .secondary_accession(cid)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let stem = pvault_storage::pdom::extract_uniprot_protein_stem(s);
                if stem.is_empty() {
                    s.to_ascii_uppercase()
                } else {
                    stem.to_ascii_uppercase()
                }
            });
        let admit_primary = if let Some(key) = key_opt {
            let entry = counts.entry(key).or_insert(0);
            if *entry < cap_per_protein {
                *entry += 1;
                true
            } else {
                false
            }
        } else {
            true
        };
        if admit_primary {
            primary.push(item);
            if primary.len() >= limit {
                return primary;
            }
        } else if overflow.len() < limit {
            overflow.push(item);
        }
    }
    for item in overflow {
        if primary.len() >= limit {
            break;
        }
        primary.push(item);
    }
    primary
}

fn finalize_unique_stage1_reps<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    by_seq: HashMap<(u64, u16), Stage1UniqueRep>,
    max_per_protein: usize,
    max_unique: usize,
) -> Vec<P3dChainId> {
    let mut reps: Vec<Stage1UniqueRep> = by_seq.into_values().collect();
    reps.sort_unstable_by(|a, b| a.cmp_best_first(*b));
    let selected =
        select_protein_diverse_prefix(p3d, reps, |r| r.chain_id, max_per_protein, max_unique);
    selected.into_iter().map(|r| r.chain_id).collect()
}

fn collect_small_vault_stage1_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    source_filter: P3dSourceFilter,
    len_bounds: (u16, u16),
    query_len_u16: u16,
    max_per_protein: usize,
    max_unique: usize,
) -> Vec<P3dChainId> {
    let chains = view.chains();
    let soa = view.soa_3d();
    let (min_len, max_len) = len_bounds;
    let mut by_seq: HashMap<(u64, u16), Stage1UniqueRep> =
        HashMap::with_capacity(chains.len().min(max_unique.saturating_mul(2)));
    for (c_idx, entry) in chains.iter().enumerate() {
        if entry.span_len == 0
            || entry.span_len < min_len
            || entry.span_len > max_len
            || !source_filter.accepts(soa.source(c_idx))
        {
            continue;
        }
        let Ok(raw_cid) = u32::try_from(c_idx) else {
            continue;
        };
        let Some(cid) = P3dChainId::new(raw_cid) else {
            continue;
        };
        let cand = Stage1UniqueRep {
            chain_id: cid,
            primary_rank: 1,
            priority: view.chain_priority_key(cid, Some(query_len_u16)),
        };
        let key = (entry.seq_hash64, entry.span_len);
        match by_seq.get_mut(&key) {
            Some(slot) if cand.cmp_best_first(*slot).is_lt() => *slot = cand,
            Some(_) => {}
            None => {
                by_seq.insert(key, cand);
            }
        }
    }
    finalize_unique_stage1_reps(p3d, by_seq, max_per_protein, max_unique)
}

fn scan_p1d_pssm_3mer_diagonals(
    view: &P3dPinnedIndexView<'_>,
    aa_arena: &[u8],
    prefilter: &Pssm3MerDiagonalPrefilter,
    source_filter: P3dSourceFilter,
    len_bounds: (u16, u16),
) -> Vec<pvault_core::sort::RankedSeqId> {
    let chains = view.chains();
    let soa = view.soa_3d();
    let state3di_cps = view.state3di_checkpoints();
    let (min_len, max_len) = len_bounds;

    // Zero-copy parallel direct-mapped L1 PSSM 3-mer banded diagonal scan across all
    // source-filtered `.p3d.p1d` chains (`~15–20 ms` across ~140k unique experimental PDB chains).
    let merged_sel = chains
        .par_chunks(STATE3DI_CHECKPOINT_STRIDE)
        .enumerate()
        .fold(
            || TopKU64Selector::with_capacity(STAGE1_PSSM_3MER_RAW_SHORTLIST),
            |mut sel, (cp_idx, chunk)| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "64-bit checkpoint offset maps into 64-bit host slice index"
                )]
                let mut byte_off = state3di_cps.get(cp_idx).copied().unwrap_or(0) as usize;
                let base_c_idx = cp_idx * STATE3DI_CHECKPOINT_STRIDE;
                // 4-slot register-resident ring buffer skips adjacent homooligomer (`A,A,A`) and
                // alternating heteromer (`A,B,A,B` / `A,B,C,D,A,B,C,D`) PDB chain copies in O(1).
                let mut recent_keys = [(0u64, 0u16); 4];
                let mut recent_cursor = 0usize;

                for (local_idx, entry) in chunk.iter().enumerate() {
                    let c_idx = base_c_idx + local_idx;
                    let len = entry.span_len;
                    let byte_len = packed_5bit_byte_len(len as usize);
                    let cur_off = byte_off;
                    byte_off += byte_len;

                    if len < min_len || len > max_len || !source_filter.accepts(soa.source(c_idx)) {
                        continue;
                    }
                    let seq_key = (entry.seq_hash64, len);
                    if recent_keys.contains(&seq_key) {
                        continue;
                    }
                    recent_keys[recent_cursor] = seq_key;
                    recent_cursor = (recent_cursor + 1) & 3;

                    if let Some(pf_aa) = aa_arena.get(cur_off + 256..) {
                        prefetch_read_l1(pf_aa);
                    }
                    let Some(aa_slice) = aa_arena.get(cur_off..cur_off + byte_len) else {
                        continue;
                    };
                    let diag_score = prefilter.score_packed_5bit(aa_slice, len);
                    if diag_score >= 22 {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "chain ordinal c_idx fits in u32"
                        )]
                        sel.push(u32::from(u16::MAX - diag_score), c_idx as u32);
                    }
                }
                sel
            },
        )
        .reduce(
            || TopKU64Selector::with_capacity(STAGE1_PSSM_3MER_RAW_SHORTLIST),
            TopKU64Selector::merge,
        );
    merged_sel.into_ranked_page(0, STAGE1_PSSM_3MER_RAW_SHORTLIST)
}

fn collect_stage1_unique_p1d_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    spec: &PssmP1dTemplateSearchSpec<'_>,
) -> Vec<P3dChainId> {
    let p1d_view = p3d.companion_p1d().index_view();
    if p1d_view.syncmer_index().is_none() {
        return Vec::new();
    }
    let chains = view.chains();
    let q_len = spec.query_residues.len();
    let query_len_u16 = u16::try_from(q_len).unwrap_or(u16::MAX);
    let len_bounds = pssm_p1d_template_len_bounds(q_len);
    let max_unique = spec.config.stage1_dp_cap;
    if chains.is_empty() || max_unique == 0 {
        return Vec::new();
    }

    // Bounded small-vault fast path (strictly when SyncmerIndex is present and chains <= 8,192).
    if chains.len() <= SYNCMER_SHORTLIST_GATE {
        return collect_small_vault_stage1_candidates(
            p3d,
            view,
            spec.source_filter,
            len_bounds,
            query_len_u16,
            spec.config.chains_per_protein_cap,
            max_unique,
        );
    }

    let aa_arena = p1d_view.centroid_aa_arena();
    if aa_arena.is_empty() {
        return Vec::new();
    }
    let prefilter = Pssm3MerDiagonalPrefilter::build(spec.query_pssm);
    let ranked_diag =
        scan_p1d_pssm_3mer_diagonals(view, aa_arena, &prefilter, spec.source_filter, len_bounds);

    let soa = view.soa_3d();
    let (min_len, max_len) = len_bounds;
    let mut by_seq: HashMap<(u64, u16), Stage1UniqueRep> =
        HashMap::with_capacity(max_unique.saturating_mul(2));

    let mut insert_cand = |raw_cid: u32, primary_rank: u32| {
        let c_idx = raw_cid as usize;
        let Some(entry) = chains.get(c_idx) else {
            return;
        };
        if entry.span_len == 0
            || entry.span_len < min_len
            || entry.span_len > max_len
            || !spec.source_filter.accepts(soa.source(c_idx))
        {
            return;
        }
        let Some(cid) = P3dChainId::new(raw_cid) else {
            return;
        };
        let cand = Stage1UniqueRep {
            chain_id: cid,
            primary_rank,
            priority: view.chain_priority_key(cid, Some(query_len_u16)),
        };
        let key = (entry.seq_hash64, entry.span_len);
        match by_seq.get_mut(&key) {
            Some(slot) if cand.cmp_best_first(*slot).is_lt() => *slot = cand,
            Some(_) => {}
            None => {
                by_seq.insert(key, cand);
            }
        }
    };

    for &cid in spec.extra_stage0_cids {
        insert_cand(cid.get(), 0);
    }
    for item in ranked_diag {
        insert_cand(item.raw_seq_id, item.primary_rank.max(1));
    }

    finalize_unique_stage1_reps(p3d, by_seq, spec.config.chains_per_protein_cap, max_unique)
}

struct Stage2PssmScoreCtx<'a> {
    query_residues: &'a [Residue],
    query_pssm: &'a QueryPssmProfile,
    comp_bias: &'a [i8],
    striped_pass1: Option<&'a StripedLocalSwPssmI16>,
    query_len_u16: u16,
    db_num_seqs: u64,
    e_value_ceiling: f64,
}

fn score_stage1_pssm_candidate(
    packed_table: &pvault_storage::p3d::P3dPackedResidueTable<'_>,
    ctx: &Stage2PssmScoreCtx<'_>,
    cid: P3dChainId,
) -> Option<PssmP1dDiscoveredCandidate> {
    let (packed_slice, span_len) = packed_table.chain_residues_packed(cid).ok()?;
    if span_len == 0 {
        return None;
    }
    let ka_params = KarlinAltschulParams::BLOSUM62_GAPPED;
    let min_half_bits = min_local_pairwise_raw_score_for_e_value(
        ctx.query_len_u16,
        span_len,
        ctx.db_num_seqs,
        ctx.e_value_ceiling,
        25.0,
        ka_params,
    );
    let min_raw_score = ctx.query_pssm.min_raw_score_for_half_bits(min_half_bits);

    with_tls_aligner_scratch(|scratch| {
        if !unpack_residues_5bit_into(packed_slice, span_len as usize, &mut scratch.target_aa) {
            return None;
        }
        let aln = align_pssm_local_sw_scratch_target_with_score_floor(
            ctx.query_residues,
            ctx.query_pssm,
            PssmLocalSwOptions {
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                min_score: min_raw_score,
                precomputed_comp_bias: Some(ctx.comp_bias),
                striped_pass1: ctx.striped_pass1,
            },
            scratch,
        )?;
        let scaled_score = ctx.query_pssm.rescale_score_to_half_bits(aln.score);
        if scaled_score <= 0 {
            return None;
        }
        let ka = compute_local_pairwise_karlin_altschul_stats(
            scaled_score,
            ctx.query_len_u16,
            span_len,
            ctx.db_num_seqs,
            ka_params,
        );
        if !ka.bit_score.is_finite()
            || !ka.e_value.is_finite()
            || ka.e_value > ctx.e_value_ceiling
            || f64::from(ka.bit_score) < 25.0
        {
            return None;
        }
        let alignment = aln.alignment?;
        Some(PssmP1dDiscoveredCandidate {
            chain_id: cid,
            scaled_score,
            ka,
            pct_id_1d: aln.pct_id_aligned,
            cov_query: aln.cov_query,
            cov_target: aln.cov_target,
            alignment,
            aligned_pairs: aln.aligned_pairs,
        })
    })
}

/// Executes Stage-1/2 MSA-PSSM Pass-2 candidate discovery on `structures.p3d.p1d`
/// (`INV-TEMPLATE-PSSM-P1D-PASS2`).
pub(super) fn search_pssm_p1d_template_candidates_impl<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    spec: &PssmP1dTemplateSearchSpec<'_>,
) -> Vec<PssmP1dDiscoveredCandidate> {
    let q_len = spec.query_residues.len();
    if q_len < 5
        || spec.query_pssm.len() != q_len
        || spec.config.returned_hit_cap == 0
        || !(spec.config.e_value_ceiling.is_finite() && spec.config.e_value_ceiling > 0.0)
    {
        return Vec::new();
    }
    let view = p3d.index_view();
    let Some(packed_table) = p3d.packed_residue_table() else {
        return Vec::new();
    };
    let stage1_cids = collect_stage1_unique_p1d_candidates(p3d, &view, spec);
    if stage1_cids.is_empty() {
        return Vec::new();
    }

    let comp_bias = spec.query_pssm.local_comp_bias();
    let striped_pass1 = StripedLocalSwPssmI16::try_new(spec.query_pssm, comp_bias);
    let score_ctx = Stage2PssmScoreCtx {
        query_residues: spec.query_residues,
        query_pssm: spec.query_pssm,
        comp_bias,
        striped_pass1: striped_pass1.as_ref(),
        query_len_u16: u16::try_from(q_len).unwrap_or(u16::MAX),
        db_num_seqs: view.header().num_chains.max(1),
        e_value_ceiling: spec.config.e_value_ceiling,
    };

    let mut discovered: Vec<PssmP1dDiscoveredCandidate> = stage1_cids
        .into_par_iter()
        .filter_map(|cid| score_stage1_pssm_candidate(&packed_table, &score_ctx, cid))
        .collect();

    discovered.sort_unstable_by(|a, b| {
        a.ka.e_value
            .total_cmp(&b.ka.e_value)
            .then_with(|| b.ka.bit_score.total_cmp(&a.ka.bit_score))
            .then_with(|| b.scaled_score.cmp(&a.scaled_score))
            .then_with(|| a.chain_id.get().cmp(&b.chain_id.get()))
    });
    select_protein_diverse_prefix(
        p3d,
        discovered,
        |c| c.chain_id,
        spec.config.chains_per_protein_cap,
        spec.config.returned_hit_cap,
    )
}

fn evaluate_pssm_candidate_superposition<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    cand: &PssmP1dDiscoveredCandidate,
    query_atoms: Option<Query3dAtomsView<'_>>,
    paired_q: &mut Vec<BackboneResidueAtoms>,
    paired_t: &mut Vec<BackboneResidueAtoms>,
    dense_pairs: &mut Vec<(u16, u16)>,
) -> PssmSuperpositionOutcome {
    let Some(q_atoms_view) = query_atoms else {
        return PssmSuperpositionOutcome::UnmodeledAbstention;
    };
    if cand.aligned_pairs.len() < 3 {
        return PssmSuperpositionOutcome::UnmodeledAbstention;
    }
    let Ok((t_frame, _, _)) = p3d.load_state0_frame(cand.chain_id) else {
        return PssmSuperpositionOutcome::CorruptOrMissingTargetFrame;
    };
    let Ok(t_res) = p3d.unpack_chain_residues(cand.chain_id) else {
        return PssmSuperpositionOutcome::CorruptOrMissingTargetFrame;
    };
    if t_res.len() != t_frame.len() {
        return PssmSuperpositionOutcome::CorruptOrMissingTargetFrame;
    }
    let Ok(t_atoms) = t_frame.reconstruct_full(&t_res) else {
        return PssmSuperpositionOutcome::CorruptOrMissingTargetFrame;
    };
    paired_q.clear();
    paired_t.clear();
    dense_pairs.clear();
    paired_q.reserve(cand.aligned_pairs.len());
    paired_t.reserve(cand.aligned_pairs.len());
    dense_pairs.reserve(cand.aligned_pairs.len());
    for &(qp, tp) in &cand.aligned_pairs {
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
        return PssmSuperpositionOutcome::UnmodeledAbstention;
    }
    let tm_res = compute_kabsch_tm_score_normalized(paired_q, paired_t, t_atoms.len());
    let lddt_res = compute_ca_lddt_normalized(
        q_atoms_view.dense_slice(),
        &t_atoms,
        dense_pairs,
        LddtInclusionRadius::default(),
    );
    PssmSuperpositionOutcome::Verified {
        tm_score: tm_res.tm_score,
        rmsd: tm_res.superposed_rmsd,
        lddt: lddt_res.global_lddt,
        fold_class: tm_res.fold_class,
    }
}

fn build_and_gate_pssm_hit_dto<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    view: &P3dPinnedIndexView<'_>,
    cand: &PssmP1dDiscoveredCandidate,
    outcome: PssmSuperpositionOutcome,
) -> Option<P3dStructuralSearchHitDto> {
    let chain_ord = cand.chain_id.get();
    let c_idx = chain_ord as usize;
    let entry = view.chains().get(c_idx)?;
    let (tm_score, rmsd_opt, lddt_opt, fold_class, require_seq_only_gate) = match outcome {
        PssmSuperpositionOutcome::CorruptOrMissingTargetFrame => return None,
        PssmSuperpositionOutcome::Verified {
            tm_score,
            rmsd,
            lddt,
            fold_class,
        } => (tm_score, Some(rmsd), Some(lddt), fold_class, false),
        PssmSuperpositionOutcome::UnmodeledAbstention => {
            let est_tm =
                estimate_alignment_tm_score(cand.pct_id_1d, cand.cov_query, cand.cov_target);
            (
                est_tm,
                None,
                None,
                FoldSimilarityClass::from_tm_score(est_tm),
                true,
            )
        }
    };
    let soa = view.soa_3d();
    let prov =
        resolve_chain_dto_provenance(&soa, c_idx, view.confs().get(entry.first_conf_id as usize));
    let (accession, description, tax_id) = resolve_chain_header_and_tax(p3d, chain_ord);
    let secondary_accession = p3d.secondary_accession(cand.chain_id).map(str::to_owned);
    let dto = P3dStructuralSearchHitDto {
        chain_id: chain_ord,
        accession,
        secondary_accession,
        description,
        tax_id,
        span_len: entry.span_len,
        mean_plddt: prov.mean_plddt,
        mean_b_factor: prov.mean_b_factor,
        resolution_angstroms: prov.resolution_angstroms,
        source: prov.source_label,
        license: prov.license_label,
        alignment_score: cand.scaled_score,
        bit_score: cand.ka.bit_score,
        e_value: cand.ka.e_value,
        pct_id_1d: cand.pct_id_1d,
        pct_id_3di: 0,
        cov_query: cand.cov_query,
        cov_target: cand.cov_target,
        query_span: cand.alignment.query_span,
        target_span: cand.alignment.target_span,
        aln_len: cand.alignment.aln_len.get(),
        matches_1d: cand.alignment.matches_1d,
        mismatches_1d: cand.alignment.mismatches_1d,
        gap_opens: cand.alignment.gap_opens,
        cigar: cand.alignment.cigar.clone(),
        tm_score,
        superposed_rmsd_angstroms: rmsd_opt,
        lddt: lddt_opt,
        fold_similarity_class: fold_class.as_str().to_owned(),
    };
    if !crate::service::colabfold::passes_template_hit_gate(&dto) {
        return None;
    }
    if require_seq_only_gate {
        return passes_pssm_sequence_only_template_gate(&dto).then_some(dto);
    }
    // Mode-1 PSSM-direct Kabsch fallback (candidates that did not survive joint 1D+3Di DP) must
    // confirm a genuine 3D fold (Xu & Zhang 2010 TM >= 0.45, local superposition lDDT >= 0.50 &&
    // RMSD <= 4.5 Å, or a statistically significant E <= 0.1 multi-domain rigid domain already
    // verified by `passes_template_hit_gate`).
    let strong_3d_fold = dto.tm_score >= 0.45
        || (dto.lddt.is_some_and(|l| l >= 0.50)
            && dto.superposed_rmsd_angstroms.is_some_and(|r| r <= 4.5))
        || (dto.e_value <= 0.1
            && dto.superposed_rmsd_angstroms.is_some_and(|r| r <= 4.0)
            && dto.aln_len >= 30);
    strong_3d_fold.then_some(dto)
}

/// Materializes and gates [`PssmP1dDiscoveredCandidate`] records into [`P3dStructuralSearchHitDto`]s
/// with offset-sorted `.p3d.pack` prefetching and explicit fail-closed `PssmSuperpositionOutcome`
/// enforcement (`INV-TEMPLATE-PSSM-P1D-PASS2`).
pub(super) fn materialize_pssm_template_hits_impl<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    candidates: &[PssmP1dDiscoveredCandidate],
    projected_atoms: Option<&CompactedProjectedAtoms>,
) -> Vec<P3dStructuralSearchHitDto> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let view = p3d.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let query_atoms_view = projected_atoms.map(Query3dAtomsView::Compacted);

    if query_atoms_view.is_some() {
        let mut prefetch_extents: Vec<ByteExtent> = candidates
            .iter()
            .filter(|c| c.aligned_pairs.len() >= 3)
            .filter_map(|c| {
                chains
                    .get(c.chain_id.get() as usize)
                    .and_then(|e| confs.get(e.first_conf_id as usize))
                    .and_then(RawConformationEntry::frame_extent)
            })
            .collect();
        prefetch_extents.sort_unstable_by_key(|ext| ext.offset);
        let _ = p3d.storage().fetch_extents(&prefetch_extents);
    }

    candidates
        .par_iter()
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(paired_q, paired_t, dense_pairs), cand| {
                let outcome = evaluate_pssm_candidate_superposition(
                    p3d,
                    cand,
                    query_atoms_view,
                    paired_q,
                    paired_t,
                    dense_pairs,
                );
                build_and_gate_pssm_hit_dto(p3d, &view, cand, outcome)
            },
        )
        .flatten()
        .collect()
}
