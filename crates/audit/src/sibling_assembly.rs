//! Homomer Polymer-Entity Sibling Matching, Crystal-Packing Contact Graph,
//! and Subunit Sequence Equivalence Partitioning (`pvault_audit::sibling_assembly`).

use pvault_3d::nerf::{BackboneResidueAtoms, dot, sub};
use pvault_core::search::align_dp::{AlignerScratch, align_pass1_stats};
use pvault_core::types::{P3dChainId, RawAssemblyOp, Residue};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Resolved structural coordinate source for a PDB assembly chain: either a stored `.p3d` chain
/// (`se3_op == None`) or a virtual rigid-body $SE(3)$ symmetry/ASU mate (`se3_op == Some(op)`)
/// from `PV3DASM1` (`P3D_VERSION = 4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedAssemblyChain {
    pub(crate) source_cid: P3dChainId,
    pub(crate) se3_op: Option<RawAssemblyOp>,
}

impl ResolvedAssemblyChain {
    #[inline]
    #[must_use]
    pub(crate) const fn stored(source_cid: P3dChainId) -> Self {
        Self {
            source_cid,
            se3_op: None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn virtual_mate(source_cid: P3dChainId, op: RawAssemblyOp) -> Self {
        Self {
            source_cid,
            se3_op: Some(op),
        }
    }
}

/// Applies rigid-body $SE(3)$ operator `op` ($x' = R x + t$) to all backbone + $C_\beta$ atoms of a chain.
#[must_use]
pub(crate) fn transform_backbone_atoms(
    src: &[BackboneResidueAtoms],
    op: &RawAssemblyOp,
) -> Vec<BackboneResidueAtoms> {
    src.iter()
        .map(|a| BackboneResidueAtoms {
            n: op.transform_point(a.n),
            ca: op.transform_point(a.ca),
            c: op.transform_point(a.c),
            o: op.transform_point(a.o),
            cb: op.transform_point(a.cb),
        })
        .collect()
}

/// Minimum inter-chain $C_\alpha$ contact pairs within [`QUATERNARY_CA_CONTACT_DIST_A`] required
/// to accept an ASU-discovered homomer pair or project inter-chain 3D interface masks (`INV-2`).
pub(crate) const MIN_QUATERNARY_CA_CONTACTS: usize = 10;

/// Inter-chain $C_\alpha$ distance cutoff (`8.0 Å`) for physical quaternary interface validation (`INV-2`).
pub(crate) const QUATERNARY_CA_CONTACT_DIST_A: f32 = 8.0;

/// Maximum sequence length eligible for Gotoh affine-gap DP during same-stem sibling matching (`INV-1`).
const MAX_SIBLING_DP_LEN: usize = 2048;

/// Maximum candidate chains per matched entity loaded for State-0 physical connectivity checks (`INV-2`).
const MAX_ENTITY_CONTACT_CHAINS: usize = 16;

/// Canonical cargo-core sequence key normalizing an optional single leading initiator `Residue::M`
/// strictly when `residues.len() > MIN_MATURE_CORE_LEN` (`RW-13`, `INV-5`).
///
/// Ensures heterotagged homomer copies where an N-terminal protease cassette replaced native `Met1`
/// (e.g., `His6-TEV-GFP(2..238)` vs. `StrepII-GFP(1..238)`) collapse into the same biological
/// cargo equivalence class without conflating distinct paralogs or short peptides.
#[inline]
#[must_use]
pub(crate) fn canonical_cargo_core_key(residues: &[Residue]) -> &[Residue] {
    if residues.len() > pvault_core::biophysics::MIN_MATURE_CORE_LEN
        && residues.first() == Some(&Residue::M)
    {
        &residues[1..]
    } else {
        residues
    }
}

/// Groups `indices` into deterministic first-seen exact-residue subgroups `(rep_idx, members)`
/// so 1-aa `Met1`-delta copies inside the same biological equivalence class never share
/// mismatched-length coordinates while avoiding duplicate evaluations (`RW-13`, `INV-5`).
#[must_use]
pub(crate) fn group_indices_by_exact_residues<'a, F>(
    indices: &[usize],
    residues_of: F,
) -> Vec<(usize, Vec<usize>)>
where
    F: Fn(usize) -> &'a [Residue],
{
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for &idx in indices {
        let seq = residues_of(idx);
        if let Some((_, members)) = groups.iter_mut().find(|(rep, _)| residues_of(*rep) == seq) {
            members.push(idx);
        } else {
            groups.push((idx, vec![idx]));
        }
    }
    groups
}

/// One sequence equivalence class inside a [`SequenceEquivalencePartition`] (`INV-SEAM-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SubunitEquivalenceClass {
    pub(crate) rep_idx: usize,
    pub(crate) member_indices: Vec<usize>,
}

impl SubunitEquivalenceClass {
    #[inline]
    #[must_use]
    pub(crate) const fn is_multi_copy(&self) -> bool {
        self.member_indices.len() >= 2
    }
}

/// Single-tier sequence equivalence partition across a chain slice (`INV-4`, `INV-5`, `INV-SEAM-5`).
#[derive(Clone, Debug)]
pub(crate) struct SequenceEquivalencePartition {
    pub(crate) unique_rep_indices: Vec<usize>,
    pub(crate) chain_to_rep_idx: Vec<usize>,
    pub(crate) classes: Vec<SubunitEquivalenceClass>,
    pub(crate) total_chains: usize,
}

impl SequenceEquivalencePartition {
    #[must_use]
    pub(crate) fn from_key_slices(keys: &[&[Residue]]) -> Self {
        let mut unique_rep_indices: Vec<usize> = Vec::with_capacity(keys.len());
        let mut chain_to_rep_idx = vec![0usize; keys.len()];
        let mut classes: Vec<SubunitEquivalenceClass> = Vec::with_capacity(keys.len());
        for (idx, &key) in keys.iter().enumerate() {
            if let Some((class_idx, &rep_idx)) = unique_rep_indices
                .iter()
                .enumerate()
                .find(|&(_, &r)| keys[r] == key)
            {
                chain_to_rep_idx[idx] = rep_idx;
                classes[class_idx].member_indices.push(idx);
            } else {
                unique_rep_indices.push(idx);
                chain_to_rep_idx[idx] = idx;
                classes.push(SubunitEquivalenceClass {
                    rep_idx: idx,
                    member_indices: vec![idx],
                });
            }
        }
        Self {
            unique_rep_indices,
            chain_to_rep_idx,
            classes,
            total_chains: keys.len(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_parsed_chains(chains: &[ParsedFastaChain]) -> Self {
        let keys: Vec<&[Residue]> = chains.iter().map(|c| c.residues.as_slice()).collect();
        Self::from_key_slices(&keys)
    }

    #[must_use]
    pub(crate) fn from_cargo_chains(chains: &[ParsedFastaChain]) -> Self {
        let keys: Vec<&[Residue]> = chains
            .iter()
            .map(|c| canonical_cargo_core_key(&c.residues))
            .collect();
        Self::from_key_slices(&keys)
    }

    #[inline]
    #[must_use]
    pub(crate) fn classes(&self) -> &[SubunitEquivalenceClass] {
        &self.classes
    }

    #[inline]
    #[must_use]
    pub(crate) fn class_for_chain(&self, idx: usize) -> Option<&SubunitEquivalenceClass> {
        let rep = *self.chain_to_rep_idx.get(idx)?;
        self.classes.iter().find(|c| c.rep_idx == rep)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn unique_count(&self) -> usize {
        self.unique_rep_indices.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_pure_homomer(&self) -> bool {
        self.total_chains >= 2 && self.unique_rep_indices.len() == 1
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_mixed_stoichiometry(&self) -> bool {
        self.unique_rep_indices.len() >= 2 && self.unique_rep_indices.len() < self.total_chains
    }
}

/// Two-tier subunit equivalence partition separating expressed-sequence wire stub identity from
/// biological tag-stripped cargo-core identity (`RW-13`, `INV-5`).
#[derive(Clone, Debug)]
pub(crate) struct SubunitEquivalencePartition {
    /// Strict expressed-sequence classes (`expressed_chain.residues`); used exclusively for
    /// identical-chain wire DTO stub compression (`identical_to_chain_id`) and single-pass
    /// identical-expressed-chain DTO evaluation.
    pub(crate) expressed_identity_classes: SequenceEquivalencePartition,
    /// Biological tag-stripped cargo-core classes (`canonical_cargo_core_key(cargo_chain.residues)`);
    /// used for stoichiometry, multimer pairing, Stage-5 PDB novelty, `PARALOGOUS_SUBUNIT_COMPETITION`,
    /// template catalog pooling, and symmetric quaternary interface / disulfide mask propagation.
    pub(crate) cargo_core_classes: SequenceEquivalencePartition,
}

impl SubunitEquivalencePartition {
    #[must_use]
    pub(crate) fn from_prepared_chains(
        prepared: &[crate::chain_eval::frames::PreparedChainState],
    ) -> Self {
        let exp_keys: Vec<&[Residue]> = prepared
            .iter()
            .map(|p| p.expressed_chain().residues.as_slice())
            .collect();
        let cargo_keys: Vec<&[Residue]> = prepared
            .iter()
            .map(|p| canonical_cargo_core_key(&p.cargo_chain().residues))
            .collect();
        Self {
            expressed_identity_classes: SequenceEquivalencePartition::from_key_slices(&exp_keys),
            cargo_core_classes: SequenceEquivalencePartition::from_key_slices(&cargo_keys),
        }
    }

    #[must_use]
    pub(crate) fn from_prepared_subset(
        prepared: &[crate::chain_eval::frames::PreparedChainState],
        indices: &[usize],
    ) -> Self {
        let exp_keys: Vec<&[Residue]> = indices
            .iter()
            .map(|&idx| prepared[idx].expressed_chain().residues.as_slice())
            .collect();
        let cargo_keys: Vec<&[Residue]> = indices
            .iter()
            .map(|&idx| canonical_cargo_core_key(&prepared[idx].cargo_chain().residues))
            .collect();
        Self {
            expressed_identity_classes: SequenceEquivalencePartition::from_key_slices(&exp_keys),
            cargo_core_classes: SequenceEquivalencePartition::from_key_slices(&cargo_keys),
        }
    }
}

/// Maximum cached pair evaluations inside [`SiblingMatchContext`] (`INV-PERF-SIBLING-3`).
const MAX_SIBLING_MEMO_ENTRIES: usize = 4_096;

/// Canonical sequence-entity cache key for symmetric memoization of
/// `sequences_share_homologous_entity` (`INV-PERF-SIBLING-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SiblingSeqKey {
    SeqHash { seq_hash64: u64, span_len: u16 },
    ChainId(P3dChainId),
}

impl SiblingSeqKey {
    #[inline]
    const fn from_entry(cid: P3dChainId, seq_hash64: u64, span_len: u16) -> Self {
        if seq_hash64 != 0 {
            Self::SeqHash {
                seq_hash64,
                span_len,
            }
        } else {
            Self::ChainId(cid)
        }
    }
}

/// Reusable scratch buffers and bounded symmetric sequence-pair memoization table eliminating
/// redundant unpack and DP evaluations during same-stem sibling matching (`INV-1`, `INV-PERF-SIBLING-3`).
#[derive(Default)]
pub(crate) struct SiblingMatchContext {
    seed_res: Vec<Residue>,
    cand_res: Vec<Residue>,
    aligner_scratch: AlignerScratch,
    seq_pair_memo: BTreeMap<(SiblingSeqKey, SiblingSeqKey), bool>,
}

#[inline]
fn is_finite_vec3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn finite_ca_aabb(atoms: &[BackboneResidueAtoms]) -> Option<([f32; 3], [f32; 3])> {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    let mut any_finite = false;
    for a in atoms {
        if !is_finite_vec3(a.ca) {
            continue;
        }
        any_finite = true;
        for k in 0..3 {
            min_v[k] = min_v[k].min(a.ca[k]);
            max_v[k] = max_v[k].max(a.ca[k]);
        }
    }
    any_finite.then_some((min_v, max_v))
}

/// Returns `true` iff `atoms_a` and `atoms_b` share at least `min_pairs` finite inter-chain
/// $C_\alpha$ residue pairs within `max_dist_a` Å (`INV-2`).
#[must_use]
pub(crate) fn has_min_interchain_ca_contacts(
    atoms_a: &[BackboneResidueAtoms],
    atoms_b: &[BackboneResidueAtoms],
    max_dist_a: f32,
    min_pairs: usize,
) -> bool {
    if min_pairs == 0 {
        return true;
    }
    if atoms_a.is_empty() || atoms_b.is_empty() || !max_dist_a.is_finite() || max_dist_a < 0.0 {
        return false;
    }
    let (Some((min_a, max_a)), Some((min_b, max_b))) =
        (finite_ca_aabb(atoms_a), finite_ca_aabb(atoms_b))
    else {
        return false;
    };
    for k in 0..3 {
        if max_a[k] + max_dist_a < min_b[k] || max_b[k] + max_dist_a < min_a[k] {
            return false;
        }
    }
    let max_dist_sq = max_dist_a * max_dist_a;
    let mut count = 0usize;
    for a in atoms_a {
        if !is_finite_vec3(a.ca) {
            continue;
        }
        if a.ca[0] + max_dist_a < min_b[0]
            || a.ca[0] - max_dist_a > max_b[0]
            || a.ca[1] + max_dist_a < min_b[1]
            || a.ca[1] - max_dist_a > max_b[1]
            || a.ca[2] + max_dist_a < min_b[2]
            || a.ca[2] - max_dist_a > max_b[2]
        {
            continue;
        }
        for b in atoms_b {
            if !is_finite_vec3(b.ca) {
                continue;
            }
            let d = sub(b.ca, a.ca);
            if dot(d, d) <= max_dist_sq {
                count += 1;
                if count >= min_pairs {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
const fn passes_reciprocal_length_floor(len_a: usize, len_b: usize) -> bool {
    if len_a == 0 || len_b == 0 {
        return false;
    }
    let (min_len, max_len) = if len_a <= len_b {
        (len_a, len_b)
    } else {
        (len_b, len_a)
    };
    min_len.saturating_mul(100) >= max_len.saturating_mul(50)
}

#[inline]
const fn min_required_identity_matches(min_len: usize) -> usize {
    // Exact lossless ceiling of 0.90 * 0.75 * min_len = 6750 / 10000 * min_len.
    min_len.saturating_mul(6750).div_ceil(10_000)
}

fn aa_histogram(seq: &[Residue]) -> [u32; 20] {
    let mut hist = [0u32; 20];
    for &res in seq {
        let idx = res.as_usize();
        if idx < 20 {
            hist[idx] = hist[idx].saturating_add(1);
        }
    }
    hist
}

fn histogram_intersection(a: &[u32; 20], b: &[u32; 20]) -> usize {
    let mut sum = 0usize;
    for k in 0..20 {
        sum = sum.saturating_add(a[k].min(b[k]) as usize);
    }
    sum
}

fn passes_fast_ungapped_shift_identity(canon_a: &[Residue], canon_b: &[Residue]) -> bool {
    let len_a = canon_a.len();
    let len_b = canon_b.len();
    let min_len = len_a.min(len_b);
    let len_diff = len_a.abs_diff(len_b);
    let max_shift = (len_diff + 8).min(15);
    let max_shift_i = isize::try_from(max_shift).unwrap_or(15);
    for delta in -max_shift_i..=max_shift_i {
        let (a_start, b_start) = if delta >= 0 {
            (0usize, usize::try_from(delta).unwrap_or(0))
        } else {
            (usize::try_from(-delta).unwrap_or(0), 0usize)
        };
        if a_start >= len_a || b_start >= len_b {
            continue;
        }
        let overlap = (len_a - a_start).min(len_b - b_start);
        if overlap.saturating_mul(100) < min_len.saturating_mul(75) {
            continue;
        }
        let matches = canon_a[a_start..a_start + overlap]
            .iter()
            .zip(&canon_b[b_start..b_start + overlap])
            .filter(|(ra, rb)| ra == rb)
            .count();
        if matches.saturating_mul(100) >= overlap.saturating_mul(90) {
            return true;
        }
    }
    false
}

#[inline]
fn pack_7mer(window: &[Residue]) -> u64 {
    let mut key = 0u64;
    for &r in window {
        key = (key << 5) | u64::from(r.as_u8() & 0x1F);
    }
    key
}

const MIN_GIANT_DIAGONAL_7MER_VOTES: usize = 4;
const MAX_GIANT_DIAGONALS: usize = 8;
const GIANT_SAME_DIAG_MERGE_GAP: usize = 32;
const MIN_GIANT_BLOCK_LEN: usize = 32;
const MAX_GIANT_CHAIN_BLOCKS: usize = 64;

#[derive(Copy, Clone, Debug)]
struct GiantAlignBlock {
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    matches: usize,
}

impl GiantAlignBlock {
    #[inline]
    const fn len(self) -> usize {
        self.a_end - self.a_start
    }
}

fn collect_giant_diagonal_blocks(
    canon_a: &[Residue],
    canon_b: &[Residue],
    diag: isize,
    mut hit_positions_a: Vec<usize>,
) -> Vec<GiantAlignBlock> {
    hit_positions_a.sort_unstable();
    hit_positions_a.dedup();
    if hit_positions_a.is_empty() {
        return Vec::new();
    }

    // Coalesce 7-mer seeds and merge same-diagonal runs separated by <= GIANT_SAME_DIAG_MERGE_GAP
    // so multi-residue substitution runs on the same diagonal are always counted in block_len.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for pos_a in hit_positions_a {
        let s = pos_a;
        let e = (pos_a + 7).min(canon_a.len());
        if let Some(last) = spans.last_mut()
            && s <= last.1.saturating_add(GIANT_SAME_DIAG_MERGE_GAP)
        {
            last.1 = last.1.max(e);
        } else {
            spans.push((s, e));
        }
    }

    let mut blocks = Vec::new();
    for (mut a_s, mut a_e) in spans {
        let b_s_raw = isize::try_from(a_s).unwrap_or(0).saturating_add(diag);
        let b_e_raw = isize::try_from(a_e).unwrap_or(0).saturating_add(diag);
        if b_s_raw < 0 || b_e_raw <= b_s_raw {
            continue;
        }
        let mut b_s = usize::try_from(b_s_raw).unwrap_or(0);
        let mut b_e = usize::try_from(b_e_raw).unwrap_or(0).min(canon_b.len());
        let clamped_len = (a_e - a_s).min(b_e.saturating_sub(b_s));
        a_e = a_s + clamped_len;
        b_e = b_s + clamped_len;

        // Extend outward strictly on exact residue matches.
        while a_s > 0 && b_s > 0 && canon_a[a_s - 1] == canon_b[b_s - 1] {
            a_s -= 1;
            b_s -= 1;
        }
        while a_e < canon_a.len() && b_e < canon_b.len() && canon_a[a_e] == canon_b[b_e] {
            a_e += 1;
            b_e += 1;
        }
        // Trim any mismatching boundaries.
        while a_s < a_e && canon_a[a_s] != canon_b[b_s] {
            a_s += 1;
            b_s += 1;
        }
        while a_e > a_s && canon_a[a_e - 1] != canon_b[b_e - 1] {
            a_e -= 1;
            b_e -= 1;
        }
        let block_len = a_e.saturating_sub(a_s);
        if block_len < MIN_GIANT_BLOCK_LEN {
            continue;
        }
        let matches = canon_a[a_s..a_e]
            .iter()
            .zip(&canon_b[b_s..b_e])
            .filter(|(ra, rb)| ra == rb)
            .count();
        if matches.saturating_mul(100) >= block_len.saturating_mul(90) {
            blocks.push(GiantAlignBlock {
                a_start: a_s,
                a_end: a_e,
                b_start: b_s,
                b_end: b_e,
                matches,
            });
        }
    }
    blocks
}

fn best_monotone_block_chain(
    canon_a: &[Residue],
    canon_b: &[Residue],
    blocks: &mut Vec<GiantAlignBlock>,
) -> (usize, usize) {
    if blocks.is_empty() {
        return (0, 0);
    }
    if blocks.len() > MAX_GIANT_CHAIN_BLOCKS {
        blocks.sort_unstable_by(|x, y| {
            y.matches
                .cmp(&x.matches)
                .then_with(|| x.a_start.cmp(&y.a_start))
                .then_with(|| x.b_start.cmp(&y.b_start))
                .then_with(|| x.a_end.cmp(&y.a_end))
        });
        blocks.truncate(MAX_GIANT_CHAIN_BLOCKS);
    }
    blocks.sort_unstable_by(|x, y| {
        x.a_start
            .cmp(&y.a_start)
            .then_with(|| x.b_start.cmp(&y.b_start))
            .then_with(|| y.matches.cmp(&x.matches))
            .then_with(|| x.a_end.cmp(&y.a_end))
    });

    let m = blocks.len();
    let mut dp_matches = vec![0usize; m];
    let mut dp_aligned = vec![0usize; m];
    let mut best_matches = 0usize;
    let mut best_aligned = 0usize;

    for i in 0..m {
        let bi = blocks[i];
        let mut cur_m = bi.matches;
        let mut cur_a = bi.len();
        for j in 0..i {
            let bj = blocks[j];
            if !(bj.a_start < bi.a_start
                && bj.b_start < bi.b_start
                && bj.a_end < bi.a_end
                && bj.b_end < bi.b_end)
            {
                continue;
            }
            let ov = bj
                .a_end
                .saturating_sub(bi.a_start)
                .max(bj.b_end.saturating_sub(bi.b_start));
            if ov >= bi.len() {
                continue;
            }
            let (add_m, add_a) = if ov == 0 {
                (bi.matches, bi.len())
            } else {
                let prefix_matches = canon_a[bi.a_start..bi.a_start + ov]
                    .iter()
                    .zip(&canon_b[bi.b_start..bi.b_start + ov])
                    .filter(|(ra, rb)| ra == rb)
                    .count();
                (bi.matches.saturating_sub(prefix_matches), bi.len() - ov)
            };
            let cand_m = dp_matches[j].saturating_add(add_m);
            let cand_a = dp_aligned[j].saturating_add(add_a);
            if cand_m > cur_m || (cand_m == cur_m && cand_a > cur_a) {
                cur_m = cand_m;
                cur_a = cand_a;
            }
        }
        dp_matches[i] = cur_m;
        dp_aligned[i] = cur_a;
        if cur_m > best_matches || (cur_m == best_matches && cur_a > best_aligned) {
            best_matches = cur_m;
            best_aligned = cur_a;
        }
    }
    (best_matches, best_aligned)
}

/// Strictly $O(L)$-memory non-overlapping monotone block chaining over exact 7-mer seeds for giant
/// cryo-EM chains (`max_len > 2048`), avoiding quadratic `AlignerScratch::trace` allocations while
/// counting every residue (including multi-residue mismatch runs) in `aligned_cols` (`INV-1`).
fn passes_giant_chain_7mer_identity(canon_a: &[Residue], canon_b: &[Residue]) -> bool {
    let min_len = canon_a.len().min(canon_b.len());
    if min_len < MIN_GIANT_BLOCK_LEN {
        return false;
    }
    let mut index_a: Vec<(u64, u32)> = Vec::with_capacity(canon_a.len().saturating_sub(6));
    for (pos, win) in canon_a.windows(7).enumerate() {
        if let Ok(p32) = u32::try_from(pos) {
            index_a.push((pack_7mer(win), p32));
        }
    }
    index_a.sort_unstable();

    let mut diag_hits: BTreeMap<isize, Vec<usize>> = BTreeMap::new();
    for (pos_b, win) in canon_b.windows(7).enumerate() {
        let key = pack_7mer(win);
        let lo = index_a.partition_point(|&(k, _)| k < key);
        for &(k, pos_a) in index_a[lo..].iter().take(4) {
            if k != key {
                break;
            }
            let pos_a_usize = pos_a as usize;
            let pos_a_i = isize::try_from(pos_a_usize).unwrap_or(0);
            let pos_b_i = isize::try_from(pos_b).unwrap_or(0);
            diag_hits
                .entry(pos_b_i - pos_a_i)
                .or_default()
                .push(pos_a_usize);
        }
    }

    let mut ranked_diags: Vec<(usize, isize, Vec<usize>)> = diag_hits
        .into_iter()
        .filter(|(_, hits)| hits.len() >= MIN_GIANT_DIAGONAL_7MER_VOTES)
        .map(|(diag, hits)| (hits.len(), diag, hits))
        .collect();
    ranked_diags.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked_diags.truncate(MAX_GIANT_DIAGONALS);

    let mut blocks: Vec<GiantAlignBlock> = Vec::new();
    for (_, diag, hits) in ranked_diags {
        blocks.extend(collect_giant_diagonal_blocks(canon_a, canon_b, diag, hits));
    }
    let (total_matches, total_aligned_cols) =
        best_monotone_block_chain(canon_a, canon_b, &mut blocks);
    total_aligned_cols.saturating_mul(100) >= min_len.saturating_mul(75)
        && total_matches.saturating_mul(100) >= total_aligned_cols.saturating_mul(90)
}

/// Permutation-invariant, bounded same-entity sequence identity predicate (`>= 90%` aligned identity
/// over `>= 75%` of `min(len_a, len_b)` with `>= 50%` reciprocal length floor, `INV-1`).
pub(crate) fn sequences_share_homologous_entity(
    seq_a: &[Residue],
    seq_b: &[Residue],
    scratch: &mut AlignerScratch,
) -> bool {
    if !passes_reciprocal_length_floor(seq_a.len(), seq_b.len()) {
        return false;
    }
    let (canon_a, canon_b) = if (seq_a.len(), seq_a) <= (seq_b.len(), seq_b) {
        (seq_a, seq_b)
    } else {
        (seq_b, seq_a)
    };
    let min_len = canon_a.len();
    let max_len = canon_b.len();

    let hist_a = aa_histogram(canon_a);
    let hist_b = aa_histogram(canon_b);
    if histogram_intersection(&hist_a, &hist_b) < min_required_identity_matches(min_len) {
        return false;
    }
    if passes_fast_ungapped_shift_identity(canon_a, canon_b) {
        return true;
    }
    if max_len > MAX_SIBLING_DP_LEN {
        return passes_giant_chain_7mer_identity(canon_a, canon_b);
    }
    let Some(stats) = align_pass1_stats(canon_a, canon_b, scratch) else {
        return false;
    };
    let aligned_cols = usize::from(stats.aligned_cols);
    let pct_id_aligned = (usize::from(stats.matches) * 100)
        .checked_div(aligned_cols)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    pct_id_aligned >= 90 && aligned_cols.saturating_mul(100) >= min_len.saturating_mul(75)
}

fn canonical_spans_disjoint(start_a: u16, len_a: u16, start_b: u16, len_b: u16) -> bool {
    if (start_a == 0 && start_b == 0) || start_a == start_b {
        return false;
    }
    let end_a = usize::from(start_a).saturating_add(usize::from(len_a));
    let end_b = usize::from(start_b).saturating_add(usize::from(len_b));
    let lo = usize::from(start_a).max(usize::from(start_b));
    let hi = end_a.min(end_b);
    let overlap = hi.saturating_sub(lo);
    let min_len = usize::from(len_a).min(usize::from(len_b));
    overlap.saturating_mul(100) < min_len.saturating_mul(50)
}

fn unpack_p3d_chain_into(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    span_len: u16,
    out: &mut Vec<Residue>,
) -> bool {
    out.clear();
    let Some(slice) = p3d.resolve_residue_slice(cid, 0, span_len) else {
        return false;
    };
    slice.unpack_into(out) && !out.is_empty()
}

/// Evaluates whether two experimental `.p3d` chains from the same PDB stem belong to the same
/// polymer entity under `INV-1` (handling crystal disorder while rejecting cleaved polyprotein
/// chains and short bound peptides).
pub(crate) fn chains_belong_to_same_polymer_entity(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid_a: P3dChainId,
    cid_b: P3dChainId,
    ctx: &mut SiblingMatchContext,
) -> bool {
    if cid_a == cid_b {
        return true;
    }
    let view = p3d.index_view();
    let (Some(entry_a), Some(entry_b)) = (view.chain_entry(cid_a), view.chain_entry(cid_b)) else {
        return false;
    };
    if entry_a.span_len == 0 || entry_b.span_len == 0 {
        return false;
    }
    if entry_a.seq_hash64 != 0
        && entry_a.seq_hash64 == entry_b.seq_hash64
        && entry_a.span_len == entry_b.span_len
    {
        return true;
    }
    if !passes_reciprocal_length_floor(usize::from(entry_a.span_len), usize::from(entry_b.span_len))
    {
        return false;
    }
    if let (Some(sec_a), Some(sec_b)) = (
        p3d.secondary_accession(cid_a),
        p3d.secondary_accession(cid_b),
    ) && !sec_a.is_empty()
        && sec_a.eq_ignore_ascii_case(sec_b)
        && canonical_spans_disjoint(
            entry_a.span_start,
            entry_a.span_len,
            entry_b.span_start,
            entry_b.span_len,
        )
    {
        return false;
    }
    let key_a = SiblingSeqKey::from_entry(cid_a, entry_a.seq_hash64, entry_a.span_len);
    let key_b = SiblingSeqKey::from_entry(cid_b, entry_b.seq_hash64, entry_b.span_len);
    let pair_key = if key_a <= key_b {
        (key_a, key_b)
    } else {
        (key_b, key_a)
    };
    if let Some(&cached) = ctx.seq_pair_memo.get(&pair_key) {
        return cached;
    }
    if !unpack_p3d_chain_into(p3d, cid_a, entry_a.span_len, &mut ctx.seed_res)
        || !unpack_p3d_chain_into(p3d, cid_b, entry_b.span_len, &mut ctx.cand_res)
    {
        return false;
    }
    let matched =
        sequences_share_homologous_entity(&ctx.seed_res, &ctx.cand_res, &mut ctx.aligner_scratch);
    if ctx.seq_pair_memo.len() < MAX_SIBLING_MEMO_ENTRIES {
        ctx.seq_pair_memo.insert(pair_key, matched);
    }
    matched
}

/// Candidate chain node participating in Stage-5 physical connectivity validation (`INV-2`).
pub(crate) struct EntityCandidateChains<'a> {
    pub(crate) entity_idx: usize,
    pub(crate) required_copies: usize,
    pub(crate) chains: Vec<(&'a str, Option<ResolvedAssemblyChain>)>,
}

struct ContactGraphNode<'a> {
    entity_idx: usize,
    pdb_chain: &'a str,
    atoms: Vec<BackboneResidueAtoms>,
}

fn load_state0_atoms_cached(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    cache: &mut BTreeMap<P3dChainId, Option<Vec<BackboneResidueAtoms>>>,
) -> Option<Vec<BackboneResidueAtoms>> {
    if let Some(cached) = cache.get(&cid) {
        return cached.clone();
    }
    let loaded = (|| -> Option<Vec<BackboneResidueAtoms>> {
        let (frame, _, _) = p3d.load_state0_frame(cid).ok()?;
        let residues = p3d.unpack_chain_residues(cid).ok()?;
        if residues.len() != frame.len() || residues.is_empty() {
            return None;
        }
        frame.reconstruct_full(&residues).ok()
    })();
    cache.insert(cid, loaded.clone());
    loaded
}

fn find_connected_components(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = adj.len();
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        components.push(comp);
    }
    components
}

/// Selects the deterministic best physically connected component (edges defined by `>= 10`
/// inter-chain $C_\alpha$ pairs within `8.0 Å`) across the matched entities of a PDB stem (`INV-2`).
///
/// Returns `BTreeMap<entity_idx, BTreeSet<pdb_chain>>` containing only chains belonging to the
/// winning connected component. If no component maps `>= 2` query subunits, returns an empty map.
pub(crate) fn select_physically_connected_assembly_chains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    assigned_entities: &[EntityCandidateChains<'_>],
    atoms_cache: &mut BTreeMap<P3dChainId, Option<Vec<BackboneResidueAtoms>>>,
) -> BTreeMap<usize, BTreeSet<String>> {
    let mut required_by_entity: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes: Vec<ContactGraphNode<'_>> = Vec::new();
    for ent in assigned_entities {
        required_by_entity.insert(ent.entity_idx, ent.required_copies);
        for &(pdb_chain, resolved_opt) in ent.chains.iter().take(MAX_ENTITY_CONTACT_CHAINS) {
            if let Some(resolved) = resolved_opt
                && let Some(src_atoms) =
                    load_state0_atoms_cached(p3d, resolved.source_cid, atoms_cache)
            {
                let atoms = match resolved.se3_op {
                    Some(op) => transform_backbone_atoms(&src_atoms, &op),
                    None => src_atoms,
                };
                nodes.push(ContactGraphNode {
                    entity_idx: ent.entity_idx,
                    pdb_chain,
                    atoms,
                });
            }
        }
    }
    let n = nodes.len();
    if n < 2 {
        return BTreeMap::new();
    }
    let mut adj = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if has_min_interchain_ca_contacts(
                &nodes[i].atoms,
                &nodes[j].atoms,
                QUATERNARY_CA_CONTACT_DIST_A,
                MIN_QUATERNARY_CA_CONTACTS,
            ) {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    let components = find_connected_components(&adj);
    let mut best_score = 0usize;
    let mut best_key: Option<Vec<&str>> = None;
    let mut best_comp: Option<Vec<usize>> = None;

    for comp in components {
        let mut counts_by_entity: BTreeMap<usize, usize> = BTreeMap::new();
        for &node_idx in &comp {
            *counts_by_entity
                .entry(nodes[node_idx].entity_idx)
                .or_insert(0) += 1;
        }
        let mappable: usize = counts_by_entity
            .iter()
            .map(|(&e_idx, &cnt)| {
                let req = required_by_entity.get(&e_idx).copied().unwrap_or(0);
                cnt.min(req)
            })
            .sum();
        if mappable < 2 {
            continue;
        }
        let mut chain_key: Vec<&str> = comp.iter().map(|&idx| nodes[idx].pdb_chain).collect();
        chain_key.sort_unstable();
        let is_better = mappable > best_score
            || (mappable == best_score
                && best_key
                    .as_ref()
                    .is_none_or(|prev| chain_key.as_slice() < prev.as_slice()));
        if is_better {
            best_score = mappable;
            best_key = Some(chain_key);
            best_comp = Some(comp);
        }
    }

    let mut allowed: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    if let Some(comp) = best_comp {
        for node_idx in comp {
            let node = &nodes[node_idx];
            allowed
                .entry(node.entity_idx)
                .or_default()
                .insert(node.pdb_chain.to_owned());
        }
    }
    allowed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_indices_by_exact_residues_preserves_first_seen_order_and_splits_met1_deltas() {
        let seqs = [
            vec![Residue::M, Residue::A, Residue::C],
            vec![Residue::A, Residue::C],
            vec![Residue::M, Residue::A, Residue::C],
            vec![Residue::A, Residue::C],
        ];
        let groups = group_indices_by_exact_residues(&[0, 1, 2, 3], |idx| seqs[idx].as_slice());
        assert_eq!(groups, vec![(0, vec![0, 2]), (1, vec![1, 3])]);
    }

    #[test]
    fn best_monotone_block_chain_single_pass_truncates_above_cap_deterministically() {
        let seq = vec![Residue::A; 4000];
        let mut blocks: Vec<GiantAlignBlock> = (0..(MAX_GIANT_CHAIN_BLOCKS + 10))
            .map(|i| {
                let s = i * 20;
                GiantAlignBlock {
                    a_start: s,
                    a_end: s + 15,
                    b_start: s,
                    b_end: s + 15,
                    matches: if i < 10 { 10 } else { 15 },
                }
            })
            .collect();
        let (m, aln) = best_monotone_block_chain(&seq, &seq, &mut blocks);
        assert_eq!(blocks.len(), MAX_GIANT_CHAIN_BLOCKS);
        assert_eq!(m, MAX_GIANT_CHAIN_BLOCKS * 15);
        assert_eq!(aln, MAX_GIANT_CHAIN_BLOCKS * 15);
    }
}
