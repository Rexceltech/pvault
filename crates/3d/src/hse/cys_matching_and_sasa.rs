//! Exact Connected-Component Disulfide Graph Matching (`|V| <= 12` Exact Bitmask DP +
//! `|V| > 12` Augmenting-Path Fallback) and All-Atom Shrake–Rupley (1973) $S_\gamma$ Solvent-Accessible
//! Surface Area Burial (`pvault_3d::hse::cys_matching_and_sasa`).

use super::cys_metal::{
    DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A, DisulfideCandidateGeom, DisulfideEvidenceKind,
    IndexedCys, effective_cys_metal_sep,
};
use super::dto::{
    DISULFIDE_CA_CUTOFF_A, DISULFIDE_CB_CUTOFF_A, DISULFIDE_CB_NERF_MAX_A,
    DISULFIDE_CB_SHORT_SEP_MAX_A, DISULFIDE_SG_CA_MAX_A, DISULFIDE_SG_CB_MAX_A, DISULFIDE_SG_MAX_A,
    DISULFIDE_SG_MIN_A, HseSapInput,
};
use crate::math::{dist_sq, dot, is_finite_xyz, sub};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use crate::sidechain::{AtomElement, reconstruct_modeled_residue_heavy_atoms};
use crate::state3di::{CA_BLOCK_LEN, CaBlockAabb, resolve_residue_cb};
use core::f32::consts::PI;
use pvault_core::types::{PolymerGapRun, Residue};
use std::sync::OnceLock;

/// Minimum all-atom Shrake–Rupley (1973) $S_\gamma$ solvent-accessible surface area (`10.0 Å²`,
/// Bondi 1964 vdW radii, $1.40\text{ \AA}$ water probe, 92-point Fibonacci sphere; Marino &
/// Gladyshev 2010 *J. Mol. Biol.* 404:902–916) required to classify an unpaired cysteine with
/// reconstructed `SG` as `ExposedFreeThiol` rather than `BuriedFreeThiol`.
pub const CYS_EXPOSED_SG_SASA_MIN_A2: f32 = 10.0;

/// Maximum non-covalent (`|j - i| >= 2`) backbone heavy-atom (`N, CA, C, O, CB`) contact count
/// within $5.5\text{ \AA}$ of $C_\beta$ permitted to classify a backbone-only (`SG`-absent)
/// unpaired cysteine as `ExposedFreeThiol`.
pub const CYS_EXPOSED_BACKBONE_CB_CONTACTS_55A_MAX: u8 = 22;

/// Canonical covalent disulfide $S_\gamma - S_\gamma$ equilibrium bond length (`2.033 Å`,
/// Petersen et al. 1999 *Protein Eng.* 12:535–548).
pub const DISULFIDE_SG_IDEAL_A: f32 = 2.033;

/// Canonical covalent disulfide mean $C_\beta - C_\beta$ separation (`3.80 Å`,
/// Petersen et al. 1999 *Protein Eng.* 12:535–548).
pub const DISULFIDE_CB_IDEAL_A: f32 = 3.80;

/// Physical lower bound (`1.50 Å`) on reconstructed covalent $S_\gamma - S_\gamma$ distance below
/// [`DISULFIDE_SG_MIN_A`] (`1.70 Å`), covering Petersen et al. (1999) $2.033 \pm 0.05\text{ \AA}$
/// minus realistic experimental/AFDB coordinate uncertainty and ideal-angle `NeRF` `CA–CB–SG` /
/// virtual `CA–CB` reconstruction deviations (`~0.5 Å`), while strictly rejecting severe nuclear/steric
/// overlaps (`< 1.50 Å`). Note: `.p3d` stores 16-bit `QuantizedAngle(i16)` torsions (`~7.9e-5 Å`
/// max single-`SG` quantization shift), so deviations in `[1.50, 1.70) Å` arise from unmodeled
/// sidechain bond-angle residuals or structural strain rather than `chi_1` quantization.
pub const DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A: f32 = 1.50;

/// Minimum non-clashing $C_\alpha - C_\alpha$ separation (`3.00 Å`) required for inward `SG` fallback.
pub const DISULFIDE_FALLBACK_MIN_CA_A: f32 = 3.00;

/// Minimum non-clashing $C_\beta - C_\beta$ separation (`2.50 Å`) required for inward `SG` fallback.
pub const DISULFIDE_FALLBACK_MIN_CB_A: f32 = 2.50;

#[derive(Copy, Clone)]
enum SgDisulfideCheck {
    DirectVerified(f32),
    QuantizedFallback(f32),
    Rejected,
}

#[inline]
fn evaluate_sg_disulfide_distance(
    sg_a: [f32; 3],
    sg_b: [f32; 3],
    ca_sq: f32,
    cb_sq: f32,
) -> SgDisulfideCheck {
    if ca_sq > DISULFIDE_SG_CA_MAX_A * DISULFIDE_SG_CA_MAX_A
        || cb_sq > DISULFIDE_SG_CB_MAX_A * DISULFIDE_SG_CB_MAX_A
    {
        return SgDisulfideCheck::Rejected;
    }
    let sg_sq = dist_sq(sg_a, sg_b);
    let min_fb_sq = DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A * DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A;
    let max_fb_sq = DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A * DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A;
    if !sg_sq.is_finite() || !(min_fb_sq..=max_fb_sq).contains(&sg_sq) {
        return SgDisulfideCheck::Rejected;
    }
    let min_dir_sq = DISULFIDE_SG_MIN_A * DISULFIDE_SG_MIN_A;
    let max_dir_sq = DISULFIDE_SG_MAX_A * DISULFIDE_SG_MAX_A;
    if (min_dir_sq..=max_dir_sq).contains(&sg_sq) {
        return SgDisulfideCheck::DirectVerified(sg_sq.sqrt());
    }
    if sg_sq < min_dir_sq
        && (ca_sq < DISULFIDE_FALLBACK_MIN_CA_A * DISULFIDE_FALLBACK_MIN_CA_A
            || cb_sq < DISULFIDE_FALLBACK_MIN_CB_A * DISULFIDE_FALLBACK_MIN_CB_A)
    {
        return SgDisulfideCheck::Rejected;
    }
    SgDisulfideCheck::QuantizedFallback(sg_sq.sqrt())
}

/// Evaluates whether two cysteines form a covalent intra-chain disulfide bridge, returning a typed
/// [`DisulfideCandidateGeom`] (`INV-T1-1`, `INV-A2-1`, `INV-A2-2`).
#[inline]
pub(super) fn evaluate_disulfide_pair_candidate(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    a: IndexedCys,
    b: IndexedCys,
) -> Option<DisulfideCandidateGeom> {
    if a.atom_idx == b.atom_idx {
        return None;
    }
    let (i, j) = if a.atom_idx <= b.atom_idx {
        (a.atom_idx, b.atom_idx)
    } else {
        (b.atom_idx, a.atom_idx)
    };
    let sep = effective_cys_metal_sep(atoms, gap_runs, i, j);
    if sep < 2 {
        return None;
    }
    let cb_i = resolve_residue_cb(&atoms[i]);
    let cb_j = resolve_residue_cb(&atoms[j]);
    let d_ca = sub(atoms[j].ca, atoms[i].ca);
    let ca_sq = dot(d_ca, d_ca);
    let d_cb = sub(cb_j, cb_i);
    let cb_sq = dot(d_cb, d_cb);
    if !ca_sq.is_finite() || !cb_sq.is_finite() {
        return None;
    }

    let fallback_sg_dist = if let (Some(sg_a), Some(sg_b)) = (a.sg, b.sg) {
        match evaluate_sg_disulfide_distance(sg_a, sg_b, ca_sq, cb_sq) {
            SgDisulfideCheck::DirectVerified(sg_dist) => {
                return Some(DisulfideCandidateGeom {
                    rank_dist_a: sg_dist,
                    cb_dist_a: cb_sq.sqrt(),
                    ca_dist_a: ca_sq.sqrt(),
                    sg_dist_a: Some(sg_dist),
                    evidence: DisulfideEvidenceKind::SgHeavyAtomVerified,
                });
            }
            SgDisulfideCheck::QuantizedFallback(sg_dist) => Some(sg_dist),
            SgDisulfideCheck::Rejected => return None,
        }
    } else {
        None
    };

    if ca_sq > DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A
        || cb_sq > DISULFIDE_CB_NERF_MAX_A * DISULFIDE_CB_NERF_MAX_A
        || (sep <= 3 && cb_sq > DISULFIDE_CB_SHORT_SEP_MAX_A * DISULFIDE_CB_SHORT_SEP_MAX_A)
    {
        return None;
    }
    let cb_dist = cb_sq.sqrt();
    let ca_dist = ca_sq.sqrt();
    let proj_i = dot(d_ca, sub(cb_i, atoms[i].ca));
    let proj_j = dot(d_ca, sub(cb_j, atoms[j].ca));
    let convergent = proj_i > 0.0 && proj_j < 0.0;
    let non_divergent = cb_dist <= ca_dist + 0.01 || (cb_dist < ca_dist + 0.30 && convergent);
    if !non_divergent {
        return None;
    }
    let passes_cb_gate = if sep <= 3 {
        cb_dist <= DISULFIDE_CB_SHORT_SEP_MAX_A
    } else if cb_dist <= 4.05 {
        true
    } else {
        cb_dist <= DISULFIDE_CB_CUTOFF_A && convergent
    };
    if !passes_cb_gate {
        return None;
    }
    let (rank_dist_a, evidence) = match fallback_sg_dist {
        Some(sg_dist) => (
            sg_dist,
            DisulfideEvidenceKind::CbConvergentQuantizedSgFallback,
        ),
        None => (cb_dist, DisulfideEvidenceKind::CbConvergentNoSg),
    };
    Some(DisulfideCandidateGeom {
        rank_dist_a,
        cb_dist_a: cb_dist,
        ca_dist_a: ca_dist,
        sg_dist_a: fallback_sg_dist,
        evidence,
    })
}

/// Maximum connected-component vertex count solved by exact bitmask dynamic programming
/// (`2^12 = 4,096` states, `< 20 us` worst case even on adversarial `K_12`).
pub(super) const MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES: usize = 12;

/// Penalty offset (milli-Angstroms) added to non-`SgHeavyAtomVerified` fallback disulfide edges
/// so exact `SG`-verified covalent bonds strictly outrank fallback candidates in tie/total-cost order.
const FALLBACK_DISULFIDE_COST_OFFSET_MILLI_A: u32 = 10_000;

/// Shrake & Rupley (1973) water probe radius (`1.40 Å`).
const WATER_PROBE_RADIUS_A: f32 = 1.40;
/// `SG` expanded test sphere radius (`r_S + r_probe = 1.80 + 1.40 = 3.20 Å`, Bondi 1964).
const SG_TEST_SPHERE_RADIUS_A: f32 = AtomElement::Sulfur.vdw_radius() + WATER_PROBE_RADIUS_A;
/// Surface area of the `SG` expanded test sphere ($4 \pi (3.20)^2 \approx 128.6796\text{ \AA}^2$).
const SG_TEST_SPHERE_AREA_A2: f32 = 4.0 * PI * SG_TEST_SPHERE_RADIUS_A * SG_TEST_SPHERE_RADIUS_A;
/// Fibonacci golden-spiral sphere quadrature sample count (Shrake & Rupley 1973 canonical 92 pts).
const SHRAKE_RUPLEY_POINT_COUNT: usize = 92;
/// Triangle-inequality-sound $C_\alpha\text{–}C_\alpha$ neighbor search cutoff (`16.50 Å`)
/// covering $d(C_\alpha, S_\gamma) \le 2.81 + 3.20 + 3.20 + \max\text{ sidechain reach } 7.35 \approx 16.56\text{ \AA}$.
const SG_SASA_NEIGHBOR_CA_CUTOFF_SQ: f32 = 16.50 * 16.50;
/// FMA ULP safety slack on `CaBlockAabb` distance checks (`INV-L9-CABLOCK-EXACT-3`).
const CA_BLOCK_ULP_SLACK_SQ: f32 = 1e-3;
/// Backbone-only $C_\beta$ heavy-atom contact radius (`5.50 Å`) when `SG` is unavailable.
const BACKBONE_CB_CONTACT_CUTOFF_SQ: f32 = 5.50 * 5.50;
/// $C_\alpha\text{–}C_\alpha$ prefilter radius (`10.50 Å`) for `5.50 Å` $C_\beta$ backbone contact counting.
const BACKBONE_CB_PREFILTER_CA_SQ: f32 = 10.50 * 10.50;

/// Deterministic candidate disulfide edge with canonical ascending atom indices (`atom_i < atom_j`).
#[derive(Copy, Clone, Debug)]
pub(super) struct DisulfideCandidateEdge {
    pub(super) atom_i: usize,
    pub(super) atom_j: usize,
    pub(super) cost_milli_a: u32,
    pub(super) geom: DisulfideCandidateGeom,
}

/// Computes deterministic integer milli-Angstrom deviation cost from canonical Petersen et al. (1999)
/// disulfide equilibrium geometry (`SG-SG = 2.033 Å`, `CB-CB = 3.80 Å`).
#[inline]
#[must_use]
pub(super) fn disulfide_candidate_cost_milli_a(geom: DisulfideCandidateGeom) -> u32 {
    let raw = match (geom.evidence, geom.sg_dist_a) {
        (DisulfideEvidenceKind::SgHeavyAtomVerified, Some(sg_dist)) => {
            ((sg_dist - DISULFIDE_SG_IDEAL_A).abs() * 1000.0).round()
        }
        _ => ((geom.cb_dist_a - DISULFIDE_CB_IDEAL_A).abs() * 1000.0).round(),
    };
    let clamped = if raw.is_finite() {
        raw.clamp(0.0, 9_999.0)
    } else {
        9_999.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped deviation is explicitly bounded to finite [0.0, 9_999.0]"
    )]
    let dev = clamped as u32;
    match geom.evidence {
        DisulfideEvidenceKind::SgHeavyAtomVerified => dev,
        DisulfideEvidenceKind::CbConvergentQuantizedSgFallback
        | DisulfideEvidenceKind::CbConvergentNoSg => {
            FALLBACK_DISULFIDE_COST_OFFSET_MILLI_A.saturating_add(dev)
        }
    }
}

#[derive(Copy, Clone)]
struct DpEntry {
    pairs: u8,
    total_cost: u32,
    /// `u8::MAX` means the lowest set vertex `u = mask.trailing_zeros()` is unmatched;
    /// otherwise `paired_with` is the local vertex `v > u` matched to `u`.
    paired_with: u8,
}

impl DpEntry {
    const ZERO: Self = Self {
        pairs: 0,
        total_cost: 0,
        paired_with: u8::MAX,
    };
}

/// Evaluates bottom-up exact maximum-cardinality, minimum-total-cost, lexicographically-canonical
/// matching on a connected component of size `k <= MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES`.
fn fill_exact_disulfide_dp(
    k: usize,
    adj: &[Option<usize>],
    comp_edges: &[DisulfideCandidateEdge],
    dp: &mut [DpEntry],
) {
    let total_states = 1usize << k;
    dp[0] = DpEntry::ZERO;
    for mask in 1..total_states {
        let u = mask.trailing_zeros() as usize;
        let bit_u = 1usize << u;
        let without_u = mask ^ bit_u;

        let mut best_pairs = 0u8;
        let mut best_cost = u32::MAX;
        let mut best_partner = u8::MAX;
        let mut found_pair = false;

        // Try matching `u` with `v` in ascending order `u + 1..k` first so equal `(pairs, total_cost)`
        // ties break strictly toward the lexicographically smallest sorted pair list.
        for v in (u + 1)..k {
            let bit_v = 1usize << v;
            if (mask & bit_v) == 0 {
                continue;
            }
            let Some(edge_idx) = adj[u * k + v] else {
                continue;
            };
            let sub = dp[without_u ^ bit_v];
            let cand_pairs = sub.pairs.saturating_add(1);
            let cand_cost = sub
                .total_cost
                .saturating_add(comp_edges[edge_idx].cost_milli_a);
            if !found_pair
                || cand_pairs > best_pairs
                || (cand_pairs == best_pairs && cand_cost < best_cost)
            {
                best_pairs = cand_pairs;
                best_cost = cand_cost;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "v < k <= MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES (12) fits in u8"
                )]
                {
                    best_partner = v as u8;
                }
                found_pair = true;
            }
        }

        // Leaving `u` unmatched wins strictly only when it improves `(pairs, Reverse(total_cost))`.
        let skip_sub = dp[without_u];
        if !found_pair
            || skip_sub.pairs > best_pairs
            || (skip_sub.pairs == best_pairs && skip_sub.total_cost < best_cost)
        {
            best_pairs = skip_sub.pairs;
            best_cost = skip_sub.total_cost;
            best_partner = u8::MAX;
        }

        dp[mask] = DpEntry {
            pairs: best_pairs,
            total_cost: best_cost,
            paired_with: best_partner,
        };
    }
}

fn reconstruct_exact_dp_edges(
    k: usize,
    adj: &[Option<usize>],
    comp_edges: &[DisulfideCandidateEdge],
    dp: &[DpEntry],
    out: &mut Vec<DisulfideCandidateEdge>,
) {
    let mut mask = (1usize << k) - 1;
    while mask != 0 {
        let u = mask.trailing_zeros() as usize;
        let entry = dp[mask];
        mask ^= 1usize << u;
        if entry.paired_with != u8::MAX {
            let v = usize::from(entry.paired_with);
            mask ^= 1usize << v;
            if let Some(edge_idx) = adj[u * k + v] {
                out.push(comp_edges[edge_idx]);
            }
        }
    }
}

fn solve_component_exact_dp(
    k: usize,
    comp_edges: &[DisulfideCandidateEdge],
    comp_local_pairs: &[(usize, usize)],
    out: &mut Vec<DisulfideCandidateEdge>,
) {
    let mut adj: [Option<usize>;
        MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES * MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES] =
        [None; MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES * MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES];
    for (edge_idx, &(u, v)) in comp_local_pairs.iter().enumerate() {
        let slot_uv = &mut adj[u * k + v];
        let replace = slot_uv
            .is_none_or(|prev| comp_edges[edge_idx].cost_milli_a < comp_edges[prev].cost_milli_a);
        if replace {
            *slot_uv = Some(edge_idx);
            adj[v * k + u] = Some(edge_idx);
        }
    }
    if k <= 6 {
        let mut stack_dp = [DpEntry::ZERO; 64];
        fill_exact_disulfide_dp(k, &adj[..k * k], comp_edges, &mut stack_dp[..(1usize << k)]);
        reconstruct_exact_dp_edges(
            k,
            &adj[..k * k],
            comp_edges,
            &stack_dp[..(1usize << k)],
            out,
        );
    } else {
        let mut heap_dp = vec![DpEntry::ZERO; 1usize << k];
        fill_exact_disulfide_dp(k, &adj[..k * k], comp_edges, &mut heap_dp);
        reconstruct_exact_dp_edges(k, &adj[..k * k], comp_edges, &heap_dp, out);
    }
}

fn try_bfs_augment_from(
    root: usize,
    adj: &[Vec<(usize, usize)>],
    matched: &mut [Option<(usize, usize)>],
) -> bool {
    let n = adj.len();
    let mut visited_even = vec![false; n];
    // For each reached odd node `b`, stores `(prev_even_node, edge_idx_prev_to_b)`.
    let mut parent_odd: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut queue = Vec::with_capacity(n);
    visited_even[root] = true;
    queue.push(root);
    let mut head = 0usize;
    let mut found_end: Option<(usize, usize, usize)> = None;

    while head < queue.len() && found_end.is_none() {
        let even_u = queue[head];
        head += 1;
        for &(nbr_v, edge_idx) in &adj[even_u] {
            // Maintain strict `EVEN ∩ ODD = ∅` disjointness on general (possibly non-bipartite)
            // graphs so backtracking strictly decreases BFS depth by 2 per step and never cycles
            // or corrupts matching symmetry on odd cycles (`INV-W3-2`).
            if visited_even[nbr_v] || parent_odd[nbr_v].is_some() {
                continue;
            }
            if let Some((next_even, _)) = matched[nbr_v] {
                if !visited_even[next_even] && parent_odd[next_even].is_none() {
                    parent_odd[nbr_v] = Some((even_u, edge_idx));
                    visited_even[next_even] = true;
                    queue.push(next_even);
                }
            } else {
                found_end = Some((even_u, nbr_v, edge_idx));
                break;
            }
        }
    }

    let Some((mut cur_even, mut cur_free, mut edge_to_free)) = found_end else {
        return false;
    };
    loop {
        let prev_match = matched[cur_even];
        matched[cur_even] = Some((cur_free, edge_to_free));
        matched[cur_free] = Some((cur_even, edge_to_free));
        let Some((prev_odd, _)) = prev_match else {
            break;
        };
        let Some((next_even, next_edge)) = parent_odd[prev_odd] else {
            break;
        };
        cur_free = prev_odd;
        cur_even = next_even;
        edge_to_free = next_edge;
    }
    true
}

/// Deterministic canonical greedy + iterative alternating-path augmentation fallback for synthetic
/// components with `|V| > 12`, avoiding exponential DP while recovering maximum cardinality on
/// arbitrary-length path/tree conflicts.
fn solve_component_large_augmenting(
    num_nodes: usize,
    comp_edges: &[DisulfideCandidateEdge],
    comp_local_pairs: &[(usize, usize)],
    out: &mut Vec<DisulfideCandidateEdge>,
) {
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_nodes];
    for (edge_idx, &(node_u, node_v)) in comp_local_pairs.iter().enumerate() {
        adj[node_u].push((node_v, edge_idx));
        adj[node_v].push((node_u, edge_idx));
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable_by_key(|&(nbr, edge_idx)| (comp_edges[edge_idx].cost_milli_a, nbr));
    }

    let mut order: Vec<usize> = (0..comp_edges.len()).collect();
    order.sort_unstable_by_key(|&idx| {
        let (node_u, node_v) = comp_local_pairs[idx];
        (comp_edges[idx].cost_milli_a, node_u, node_v)
    });

    let mut matched: Vec<Option<(usize, usize)>> = vec![None; num_nodes];
    for edge_idx in order {
        let (node_u, node_v) = comp_local_pairs[edge_idx];
        if matched[node_u].is_none() && matched[node_v].is_none() {
            matched[node_u] = Some((node_v, edge_idx));
            matched[node_v] = Some((node_u, edge_idx));
        }
    }

    loop {
        let mut augmented = false;
        for v_start in 0..num_nodes {
            if matched[v_start].is_none() && try_bfs_augment_from(v_start, &adj, &mut matched) {
                augmented = true;
            }
        }
        if !augmented {
            break;
        }
    }

    for (node_u, partner) in matched.iter().enumerate() {
        if let Some((node_v, edge_idx)) = *partner
            && node_u < node_v
        {
            out.push(comp_edges[edge_idx]);
        }
    }
}

/// Computes the globally optimal, permutation-invariant, maximum-cardinality / minimum-total-cost
/// disulfide matching over `edges` by decomposing into connected components (`|V| <= 12` exact
/// bitmask DP, `|V| > 12` canonical greedy + length-3 augmenting-path fallback).
#[must_use]
pub(super) fn solve_optimal_disulfide_matching(
    edges: &[DisulfideCandidateEdge],
) -> Vec<DisulfideCandidateEdge> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut verts: Vec<usize> = Vec::with_capacity(edges.len() * 2);
    for e in edges {
        verts.push(e.atom_i);
        verts.push(e.atom_j);
    }
    verts.sort_unstable();
    verts.dedup();
    let n_verts = verts.len();

    let mut incident: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_verts];
    for (edge_idx, e) in edges.iter().enumerate() {
        let Ok(u) = verts.binary_search(&e.atom_i) else {
            continue;
        };
        let Ok(v) = verts.binary_search(&e.atom_j) else {
            continue;
        };
        let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
        incident[lo].push((hi, edge_idx));
        incident[hi].push((lo, edge_idx));
    }

    let mut visited = vec![false; n_verts];
    let mut queue = Vec::new();
    let mut comp_verts = Vec::new();
    let mut comp_edges = Vec::new();
    let mut comp_local_pairs = Vec::new();
    let mut selected = Vec::new();

    for start in 0..n_verts {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        comp_verts.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            comp_verts.push(u);
            for &(v, _) in &incident[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        comp_verts.sort_unstable();
        let k = comp_verts.len();
        if k < 2 {
            continue;
        }
        comp_edges.clear();
        comp_local_pairs.clear();
        for (local_u, &global_u) in comp_verts.iter().enumerate() {
            for &(global_v, edge_idx) in &incident[global_u] {
                if global_u < global_v
                    && let Ok(local_v) = comp_verts.binary_search(&global_v)
                {
                    comp_edges.push(edges[edge_idx]);
                    comp_local_pairs.push((local_u, local_v));
                }
            }
        }
        if k == 2 {
            if let Some(&best) = comp_edges
                .iter()
                .min_by_key(|e| (e.cost_milli_a, e.atom_i, e.atom_j))
            {
                selected.push(best);
            }
        } else if k <= MAX_EXACT_DP_DISULFIDE_COMPONENT_NODES {
            solve_component_exact_dp(k, &comp_edges, &comp_local_pairs, &mut selected);
        } else {
            solve_component_large_augmenting(k, &comp_edges, &comp_local_pairs, &mut selected);
        }
    }

    selected.sort_by_key(|e| (e.cost_milli_a, e.atom_i, e.atom_j));
    selected
}

/// Returns the cached 92-point golden-spiral Fibonacci unit sphere (Shrake & Rupley 1973).
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Fibonacci index m in 0..92 and count 92 are exact in IEEE-754 f32 mantissa"
)]
fn shrake_rupley_unit_points() -> &'static [[f32; 3]; SHRAKE_RUPLEY_POINT_COUNT] {
    static POINTS: OnceLock<[[f32; 3]; SHRAKE_RUPLEY_POINT_COUNT]> = OnceLock::new();
    POINTS.get_or_init(|| {
        let mut pts = [[0.0f32; 3]; SHRAKE_RUPLEY_POINT_COUNT];
        let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
        let inv_n = 1.0 / (SHRAKE_RUPLEY_POINT_COUNT as f32);
        for (m, slot) in pts.iter_mut().enumerate() {
            let mf = m as f32;
            let z = 1.0 - 2.0 * (mf + 0.5) * inv_n;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let (sin_phi, cos_phi) = (golden_angle * mf).sin_cos();
            *slot = [r * cos_phi, r * sin_phi, z];
        }
        pts
    })
}

#[inline]
fn push_sg_occluder_if_reachable(
    sg: [f32; 3],
    pos: [f32; 3],
    vdw_radius: f32,
    occluders: &mut Vec<([f32; 3], f32)>,
) {
    if !is_finite_xyz(pos) {
        return;
    }
    let occ_r = vdw_radius + WATER_PROBE_RADIUS_A;
    let reach = SG_TEST_SPHERE_RADIUS_A + occ_r;
    if dist_sq(sg, pos) < reach * reach {
        occluders.push((pos, occ_r * occ_r));
    }
}

#[derive(Copy, Clone)]
struct SgSasaQuery {
    cys_idx: usize,
    ca_i: [f32; 3],
    sg: [f32; 3],
}

fn collect_neighbor_sg_occluders(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    chi_frame: &AnchoredTorsionFrame,
    query: SgSasaQuery,
    j_range: core::ops::Range<usize>,
    occluders: &mut Vec<([f32; 3], f32)>,
) {
    let n_atoms = input.atoms.len();
    for j in j_range {
        if j == query.cys_idx {
            continue;
        }
        let ca_j = input.atoms[j].ca;
        if !is_finite_xyz(ca_j) || dist_sq(query.ca_i, ca_j) > SG_SASA_NEIGHBOR_CA_CUTOFF_SQ {
            continue;
        }
        let nbr_res = input
            .native_residues
            .and_then(|native| native.get(j).copied())
            .unwrap_or(seq[j]);
        let all_atoms = reconstruct_modeled_residue_heavy_atoms(
            nbr_res,
            0,
            &input.atoms[j],
            chi_frame,
            n_atoms,
            j,
        );
        for atom in all_atoms.atom_slice() {
            push_sg_occluder_if_reachable(query.sg, atom.pos, atom.vdw_radius, occluders);
        }
    }
}

/// Computes the all-atom Shrake–Rupley (1973) solvent-accessible surface area (in square Angstroms)
/// of cysteine `cys_idx`'s reconstructed $S_\gamma$ atom using Bondi (1964) van der Waals radii,
/// a $1.40\text{ \AA}$ water probe, 92 Fibonacci sphere quadrature points, explicit self-residue
/// `N/CA/C/O/CB` occluders (excluding `SG` itself), and `CaBlockAabb`-pruned neighbor scanning
/// within $16.50\text{ \AA}$ $C_\alpha$ distance (`native_residues`-keyed for mutated templates).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "exposed_pts <= 92 and SHRAKE_RUPLEY_POINT_COUNT == 92 are exact in IEEE-754 f32 mantissa"
)]
pub(super) fn compute_cys_sg_sasa_a2(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    chi_frame: &AnchoredTorsionFrame,
    cys_idx: usize,
    sg: [f32; 3],
    ca_blocks: Option<&[CaBlockAabb]>,
) -> f32 {
    let len = input.atoms.len().min(seq.len());
    if cys_idx >= len || !is_finite_xyz(sg) || !is_finite_xyz(input.atoms[cys_idx].ca) {
        return 0.0;
    }
    let query = SgSasaQuery {
        cys_idx,
        ca_i: input.atoms[cys_idx].ca,
        sg,
    };
    let mut occluders: Vec<([f32; 3], f32)> = Vec::with_capacity(64);

    // Self-residue heavy atoms (`N, CA, C, O, CB`) occlude behind the Cbeta-Sgamma bond; exclude `SG` itself.
    let self_bb = &input.atoms[cys_idx];
    push_sg_occluder_if_reachable(
        sg,
        self_bb.n,
        AtomElement::Nitrogen.vdw_radius(),
        &mut occluders,
    );
    push_sg_occluder_if_reachable(
        sg,
        self_bb.ca,
        AtomElement::Carbon.vdw_radius(),
        &mut occluders,
    );
    push_sg_occluder_if_reachable(
        sg,
        self_bb.c,
        AtomElement::Carbon.vdw_radius(),
        &mut occluders,
    );
    push_sg_occluder_if_reachable(
        sg,
        self_bb.o,
        AtomElement::Oxygen.vdw_radius(),
        &mut occluders,
    );
    let self_cb = resolve_residue_cb(self_bb);
    push_sg_occluder_if_reachable(
        sg,
        self_cb,
        AtomElement::Carbon.vdw_radius(),
        &mut occluders,
    );

    if let Some(blocks) = ca_blocks {
        for (b, blk) in blocks.iter().enumerate() {
            if blk.min_dist_sq_to_point(query.ca_i)
                > SG_SASA_NEIGHBOR_CA_CUTOFF_SQ + CA_BLOCK_ULP_SLACK_SQ
            {
                continue;
            }
            let j_start = b * CA_BLOCK_LEN;
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(len);
            collect_neighbor_sg_occluders(
                input,
                seq,
                chi_frame,
                query,
                j_start..j_end,
                &mut occluders,
            );
        }
    } else {
        collect_neighbor_sg_occluders(input, seq, chi_frame, query, 0..len, &mut occluders);
    }

    let unit_pts = shrake_rupley_unit_points();
    let mut exposed_pts = 0u32;
    for &u in unit_pts {
        let p = [
            SG_TEST_SPHERE_RADIUS_A.mul_add(u[0], sg[0]),
            SG_TEST_SPHERE_RADIUS_A.mul_add(u[1], sg[1]),
            SG_TEST_SPHERE_RADIUS_A.mul_add(u[2], sg[2]),
        ];
        let buried = occluders
            .iter()
            .any(|&(center, occ_r_sq)| dist_sq(p, center) < occ_r_sq);
        if !buried {
            exposed_pts += 1;
        }
    }
    SG_TEST_SPHERE_AREA_A2 * (exposed_pts as f32) / (SHRAKE_RUPLEY_POINT_COUNT as f32)
}

/// Backbone-only fallback burial counter: counts non-self backbone heavy atoms (`N, CA, C, O, CB`)
/// within $5.50\text{ \AA}$ of cysteine `cys_idx`'s $C_\beta$ position when `SG` is unavailable.
#[must_use]
pub(super) fn count_backbone_cb_contacts_55a(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    cys_idx: usize,
) -> u8 {
    let len = atoms.len().min(seq.len());
    if cys_idx >= len {
        return 0;
    }
    let ca_i = atoms[cys_idx].ca;
    let cb_i = resolve_residue_cb(&atoms[cys_idx]);
    if !is_finite_xyz(ca_i) || !is_finite_xyz(cb_i) {
        return u8::MAX;
    }
    let mut contacts = 0u8;
    for j in 0..len {
        if j.abs_diff(cys_idx) <= 1 {
            continue;
        }
        let bb = &atoms[j];
        if !is_finite_xyz(bb.ca) || dist_sq(ca_i, bb.ca) > BACKBONE_CB_PREFILTER_CA_SQ {
            continue;
        }
        for pos in [bb.n, bb.ca, bb.c, bb.o] {
            if is_finite_xyz(pos) && dist_sq(cb_i, pos) <= BACKBONE_CB_CONTACT_CUTOFF_SQ {
                contacts = contacts.saturating_add(1);
            }
        }
        if seq[j] != Residue::G
            && is_finite_xyz(bb.cb)
            && dist_sq(bb.cb, bb.ca) >= 0.25
            && dist_sq(cb_i, bb.cb) <= BACKBONE_CB_CONTACT_CUTOFF_SQ
        {
            contacts = contacts.saturating_add(1);
        }
    }
    contacts
}
