//! Homomer Polymer-Entity Sibling Matching, Crystal-Packing Contact Graph,
//! and Subunit Sequence Equivalence Partitioning (`pvault_audit::sibling_assembly`).

use pvault_3d::nerf::{BackboneResidueAtoms, dot, sub};
use pvault_core::search::align_dp::{AlignerScratch, align_query_to_centroid_with_options};
use pvault_core::search::stats::{CompositionBiasMode, ScoringMode};
use pvault_core::types::{P3dChainId, Residue};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Minimum inter-chain $C_\alpha$ contact pairs within [`QUATERNARY_CA_CONTACT_DIST_A`] required
/// to accept an ASU-discovered homomer pair or project inter-chain 3D interface masks (`INV-2`).
pub(crate) const MIN_QUATERNARY_CA_CONTACTS: usize = 10;

/// Inter-chain $C_\alpha$ distance cutoff (`8.0 Å`) for physical quaternary interface validation (`INV-2`).
pub(crate) const QUATERNARY_CA_CONTACT_DIST_A: f32 = 8.0;

/// Maximum sequence length eligible for Gotoh affine-gap DP during same-stem sibling matching (`INV-1`).
const MAX_SIBLING_DP_LEN: usize = 2048;

/// Maximum candidate chains per matched entity loaded for State-0 physical connectivity checks (`INV-2`).
const MAX_ENTITY_CONTACT_CHAINS: usize = 16;

/// Exact-sequence equivalence partition across submitted query chains (`INV-4`, `INV-5`).
#[derive(Clone, Debug)]
pub(crate) struct SubunitEquivalencePartition {
    pub(crate) unique_rep_indices: Vec<usize>,
    pub(crate) chain_to_rep_idx: Vec<usize>,
    pub(crate) total_chains: usize,
}

impl SubunitEquivalencePartition {
    #[must_use]
    pub(crate) fn from_parsed_chains(chains: &[ParsedFastaChain]) -> Self {
        let mut unique_rep_indices: Vec<usize> = Vec::with_capacity(chains.len());
        let mut chain_to_rep_idx = vec![0usize; chains.len()];
        for (idx, chain) in chains.iter().enumerate() {
            if let Some(&rep_idx) = unique_rep_indices
                .iter()
                .find(|&&r| chains[r].residues == chain.residues)
            {
                chain_to_rep_idx[idx] = rep_idx;
            } else {
                unique_rep_indices.push(idx);
                chain_to_rep_idx[idx] = idx;
            }
        }
        Self {
            unique_rep_indices,
            chain_to_rep_idx,
            total_chains: chains.len(),
        }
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

/// Reusable scratch buffers eliminating per-candidate heap churn during same-stem sibling matching (`INV-1`).
#[derive(Default)]
pub(crate) struct SiblingMatchContext {
    seed_res: Vec<Residue>,
    cand_res: Vec<Residue>,
    aligner_scratch: AlignerScratch,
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

/// Strictly $O(L)$-memory exact 7-mer anchor-diagonal consensus identity check for giant
/// cryo-EM chains (`max_len > 2048`), avoiding quadratic `AlignerScratch::trace` allocations (`INV-1`).
fn passes_giant_chain_7mer_identity(canon_a: &[Residue], canon_b: &[Residue]) -> bool {
    let min_len = canon_a.len().min(canon_b.len());
    if min_len < 7 {
        return false;
    }
    let mut index_a: Vec<(u64, u32)> = Vec::with_capacity(canon_a.len().saturating_sub(6));
    for (pos, win) in canon_a.windows(7).enumerate() {
        if let Ok(p32) = u32::try_from(pos) {
            index_a.push((pack_7mer(win), p32));
        }
    }
    index_a.sort_unstable();

    let mut diag_votes: BTreeMap<isize, usize> = BTreeMap::new();
    for (pos_b, win) in canon_b.windows(7).enumerate() {
        let key = pack_7mer(win);
        let lo = index_a.partition_point(|&(k, _)| k < key);
        for &(k, pos_a) in index_a[lo..].iter().take(4) {
            if k != key {
                break;
            }
            let pos_a_i = isize::try_from(pos_a).unwrap_or(0);
            let pos_b_i = isize::try_from(pos_b).unwrap_or(0);
            *diag_votes.entry(pos_b_i - pos_a_i).or_insert(0) += 1;
        }
    }
    let mut top_diags: Vec<(usize, isize)> = diag_votes
        .into_iter()
        .map(|(diag, votes)| (votes, diag))
        .collect();
    top_diags.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    top_diags.truncate(4);

    let mut covered_a = vec![false; canon_a.len()];
    let mut matched_a = vec![false; canon_a.len()];
    for &(_, diag) in &top_diags {
        let (a_start, b_start) = if diag >= 0 {
            (0usize, usize::try_from(diag).unwrap_or(0))
        } else {
            (usize::try_from(-diag).unwrap_or(0), 0usize)
        };
        if a_start >= canon_a.len() || b_start >= canon_b.len() {
            continue;
        }
        let overlap = (canon_a.len() - a_start).min(canon_b.len() - b_start);
        for offset in 0..overlap {
            let ia = a_start + offset;
            let ib = b_start + offset;
            if canon_a[ia] == canon_b[ib] {
                covered_a[ia] = true;
                matched_a[ia] = true;
            } else if !covered_a[ia] {
                let left_ok = offset >= 1 && canon_a[ia - 1] == canon_b[ib - 1];
                let right_ok = offset + 1 < overlap && canon_a[ia + 1] == canon_b[ib + 1];
                if left_ok && right_ok {
                    covered_a[ia] = true;
                }
            }
        }
    }
    let aligned_cols = covered_a.iter().filter(|&&b| b).count();
    let matches = matched_a.iter().filter(|&&b| b).count();
    aligned_cols.saturating_mul(100) >= min_len.saturating_mul(75)
        && matches.saturating_mul(100) >= aligned_cols.saturating_mul(90)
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
    let Some(aln) = align_query_to_centroid_with_options(
        canon_a,
        canon_b,
        90,
        CompositionBiasMode::Disabled,
        ScoringMode::StandardBlosum62,
        None,
        scratch,
    ) else {
        return false;
    };
    aln.pct_id_aligned >= 90 && aln.aligned_cols().saturating_mul(100) >= min_len.saturating_mul(75)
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
    if !unpack_p3d_chain_into(p3d, cid_a, entry_a.span_len, &mut ctx.seed_res)
        || !unpack_p3d_chain_into(p3d, cid_b, entry_b.span_len, &mut ctx.cand_res)
    {
        return false;
    }
    sequences_share_homologous_entity(&ctx.seed_res, &ctx.cand_res, &mut ctx.aligner_scratch)
}

/// Candidate chain node participating in Stage-5 physical connectivity validation (`INV-2`).
pub(crate) struct EntityCandidateChains<'a> {
    pub(crate) entity_idx: usize,
    pub(crate) required_copies: usize,
    pub(crate) chains: Vec<(&'a str, Option<P3dChainId>)>,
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
        for &(pdb_chain, cid_opt) in ent.chains.iter().take(MAX_ENTITY_CONTACT_CHAINS) {
            if let Some(cid) = cid_opt
                && let Some(atoms) = load_state0_atoms_cached(p3d, cid, atoms_cache)
            {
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
