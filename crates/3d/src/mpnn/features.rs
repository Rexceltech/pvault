//! Canonical Dauparas et al. (2022) `ProteinFeatures` Backbone Geometry & Graph Featurization
//! (`pvault_3d::mpnn::features`).
//!
//! Computes:
//! * Exact Dauparas virtual $C_\beta$ (`-0.58273431*a + 0.56802827*b - 0.54067466*c + Ca`),
//! * Exact `CaBlockAabb`-pruned deterministic $k$-NN (`k_eff = min(k_neighbors, L)`),
//! * Exact 25 atom-pair Gaussian RBFs (`D_min = 2.0`, `D_max = 22.0`, `D_sigma = 20.0 / num_rbf`),
//! * Hoisted `PositionalEncodings` + `edge_embedding[:, 0..P]` lookup table,
//! * Fail-closed `PolymerGapRun` additive canonical indexing and contiguous multimer `+100` jumps.

use crate::math::{cross, dist_sq, sub};
use crate::mpnn::format::{MAX_MPNN_K_NEIGHBORS, MAX_MPNN_MAX_REL_POS, MpnnWeightsView};
use crate::mpnn::kernel::{
    MpnnScratch, PackedWeights, add_and_layer_norm_in_place, exp_neg_f32, matmul_nt_packed,
};
use crate::mpnn::{
    MEMBRANE_INTERFACE_FLANK_RESIDUES, MembraneResidueLabel, MpnnBackboneInput, MpnnInputError,
};
use crate::nerf::{BackboneResidueAtoms, canonicalize_polymer_gap_runs};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use core::cmp::Ordering;
use pvault_core::biophysics::{
    TopologySpanKind, compute_soluble_core_crop_with_anchors, count_tm_helices_19,
};
use pvault_core::types::{PolypeptideSlice, Residue};
use std::collections::BinaryHeap;

/// Residue tile width for L2-cache-resident edge-feature projection (`B_q <= 16`).
pub(crate) const EDGE_FEATURE_TILE_RESIDUES: usize = 16;

/// Exact Dauparas et al. (2022) `ProteinFeatures` virtual $C_\beta$ coordinate.
#[inline]
#[must_use]
pub fn dauparas_virtual_cb(atom: &BackboneResidueAtoms) -> [f32; 3] {
    let b = sub(atom.ca, atom.n);
    let c = sub(atom.c, atom.ca);
    let a = cross(b, c);
    [
        (-0.582_734_3_f32).mul_add(
            a[0],
            0.568_028_3_f32.mul_add(b[0], (-0.540_674_7_f32).mul_add(c[0], atom.ca[0])),
        ),
        (-0.582_734_3_f32).mul_add(
            a[1],
            0.568_028_3_f32.mul_add(b[1], (-0.540_674_7_f32).mul_add(c[1], atom.ca[1])),
        ),
        (-0.582_734_3_f32).mul_add(
            a[2],
            0.568_028_3_f32.mul_add(b[2], (-0.540_674_7_f32).mul_add(c[2], atom.ca[2])),
        ),
    ]
}

#[inline]
fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// Validates backbone coordinates, chain contiguity, and gap bounds, writing overflow-proof
/// `i64` `residue_idx` and resolved `chain_ids` into reusable scratch buffers.
pub(crate) fn validate_and_build_indices(
    input: &MpnnBackboneInput<'_>,
    residue_idx_out: &mut Vec<i64>,
    chain_out: &mut Vec<u16>,
) -> Result<(), MpnnInputError> {
    let len = input.atoms.len();
    if len == 0 {
        return Err(MpnnInputError::EmptyBackbone);
    }
    if let Some(labels) = input.membrane_labels
        && labels.len() != len
    {
        return Err(MpnnInputError::LengthMismatch {
            field: "membrane_labels",
            expected: len,
            actual: labels.len(),
        });
    }
    for (i, atom) in input.atoms.iter().enumerate() {
        if !(is_finite_xyz(atom.n)
            && is_finite_xyz(atom.ca)
            && is_finite_xyz(atom.c)
            && is_finite_xyz(atom.o))
        {
            return Err(MpnnInputError::NonFiniteCoordinate { residue_idx: i });
        }
    }

    chain_out.clear();
    chain_out.reserve(len);
    if let Some(cids) = input.chain_ids {
        if cids.len() != len {
            return Err(MpnnInputError::LengthMismatch {
                field: "chain_ids",
                expected: len,
                actual: cids.len(),
            });
        }
        // Fail-closed contiguity check: each chain ID must occupy a single contiguous run.
        let mut closed_chains: Vec<u16> = Vec::new();
        let mut active = cids[0];
        for (i, &cid) in cids.iter().enumerate().skip(1) {
            if cid != active {
                closed_chains.push(active);
                if closed_chains.contains(&cid) {
                    return Err(MpnnInputError::ChainOrderInvalid {
                        residue_idx: i,
                        chain_id: cid,
                    });
                }
                active = cid;
            }
        }
        chain_out.extend_from_slice(cids);
    } else {
        chain_out.resize(len, 0);
    }

    // Fail-closed gap validation BEFORE canonical additive coalescing.
    for run in input.gap_runs {
        let idx = usize::from(run.atom_idx);
        if idx == 0 || idx >= len {
            return Err(MpnnInputError::GapRunOutOfBounds {
                atom_idx: run.atom_idx,
                len,
            });
        }
    }
    let canonical_gaps = canonicalize_polymer_gap_runs(input.gap_runs, len);

    residue_idx_out.clear();
    residue_idx_out.reserve(len);
    let mut cur_idx: i64 = 0;
    let mut gap_cursor: usize = 0;
    residue_idx_out.push(0);
    for r in 1..len {
        let chain_changed = chain_out[r] != chain_out[r - 1];
        let mut extra_gap: i64 = 0;
        while gap_cursor < canonical_gaps.len()
            && usize::from(canonical_gaps[gap_cursor].atom_idx) == r
        {
            extra_gap += i64::from(canonical_gaps[gap_cursor].missing_residues);
            gap_cursor += 1;
        }
        if chain_changed {
            // Dauparas tied_featurize applies +100 per chain transition and marks same_chain=0.
            cur_idx += 101;
        } else {
            cur_idx += 1 + extra_gap;
        }
        residue_idx_out.push(cur_idx);
    }
    Ok(())
}

/// Ordered candidate entry for deterministic max-heap top-k nearest-neighbor selection.
#[derive(Copy, Clone, Debug)]
struct KnnCandidate {
    dist_sq: f32,
    idx: u32,
}

impl PartialEq for KnnCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.dist_sq.to_bits() == other.dist_sq.to_bits()
    }
}

impl Eq for KnnCandidate {}

impl PartialOrd for KnnCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KnnCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist_sq
            .total_cmp(&other.dist_sq)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// Computes exact deterministic $k$-NN (`k_eff = min(k_neighbors, L)`) using 16-residue
/// `CaBlockAabb` pruning for `L >= 48` and `L > k_eff`, breaking equal distances by smaller index
/// and matching `torch.topk(..., largest=False)` bit-for-bit.
pub(crate) fn compute_knn_edges(
    atoms: &[BackboneResidueAtoms],
    k_neighbors: usize,
    edge_idx_out: &mut Vec<u32>,
) -> usize {
    let len = atoms.len();
    let k_eff = k_neighbors.min(len);
    edge_idx_out.clear();
    edge_idx_out.resize(len * k_eff, 0);

    let use_aabb = len > k_eff && len >= CA_BLOCK_MIN_CHAIN_LEN;
    let blocks = use_aabb.then(|| CaBlockAabb::from_points_with(atoms, |a| a.ca));
    let mut heap: BinaryHeap<KnnCandidate> = BinaryHeap::with_capacity(k_eff + 1);
    let mut sorted_buf: Vec<KnnCandidate> = Vec::with_capacity(k_eff);

    for (i, atom_i) in atoms.iter().enumerate() {
        let ca_i = atom_i.ca;
        heap.clear();
        if let Some(aabb_blocks) = blocks.as_deref() {
            for (b_idx, block) in aabb_blocks.iter().enumerate() {
                if heap.len() == k_eff
                    && let Some(worst) = heap.peek()
                {
                    let min_d2 = block.min_dist_sq_to_point(ca_i);
                    // 1e-5 relative+absolute safety margin prevents 1-ULP FMA boundary pruning.
                    if min_d2 > worst.dist_sq.mul_add(1.0 + 1e-5, 1e-5) {
                        continue;
                    }
                }
                let start = b_idx * CA_BLOCK_LEN;
                let end = (start + CA_BLOCK_LEN).min(len);
                for (j, atom_j) in atoms[start..end].iter().enumerate() {
                    let global_j = start + j;
                    let d2 = if global_j == i {
                        0.0
                    } else {
                        dist_sq(ca_i, atom_j.ca)
                    };
                    push_knn_candidate(&mut heap, k_eff, d2, global_j);
                }
            }
        } else {
            for (j, atom_j) in atoms.iter().enumerate() {
                let d2 = if j == i {
                    0.0
                } else {
                    dist_sq(ca_i, atom_j.ca)
                };
                push_knn_candidate(&mut heap, k_eff, d2, j);
            }
        }
        sorted_buf.clear();
        sorted_buf.extend(heap.drain());
        sorted_buf.sort_unstable();
        let row = &mut edge_idx_out[i * k_eff..(i + 1) * k_eff];
        for (dst, cand) in row.iter_mut().zip(&sorted_buf) {
            *dst = cand.idx;
        }
    }
    k_eff
}

#[inline]
fn push_knn_candidate(heap: &mut BinaryHeap<KnnCandidate>, k_eff: usize, d2: f32, j: usize) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Protein sequence indices are bounded far below u32::MAX"
    )]
    let cand = KnnCandidate {
        dist_sq: d2,
        idx: j as u32,
    };
    if heap.len() < k_eff {
        heap.push(cand);
    } else if let Some(mut worst) = heap.peek_mut()
        && cand < *worst
    {
        *worst = cand;
    }
}

/// Precomputes `pos_lut[bucket][0..D] = edge_embedding[:, 0..P] * (pos_linear[:, bucket] + pos_bias)`
/// for all `2 * max_rel_pos + 2` buckets once per forward pass.
pub(crate) fn precompute_pos_emb_lut(weights: &MpnnWeightsView<'_>, lut_out: &mut Vec<f32>) {
    let cfg = weights.config();
    let buckets = cfg.pos_bucket_count();
    let p = cfg.pos_emb_dim;
    let d = cfg.hidden_dim;
    let pos_b = weights.pos_linear.bias.unwrap_or(&[]);

    let mut e_pos_all = vec![0.0_f32; buckets * p];
    for bucket in 0..buckets {
        let row_dst = &mut e_pos_all[bucket * p..(bucket + 1) * p];
        for (row, dst) in row_dst.iter_mut().enumerate() {
            let bias_val = pos_b.get(row).copied().unwrap_or(0.0);
            *dst = weights.pos_linear.weight_at(row, bucket) + bias_val;
        }
    }

    lut_out.clear();
    lut_out.resize(buckets * d, 0.0);
    matmul_nt_packed(
        &e_pos_all,
        PackedWeights::col_block(&weights.edge_embedding, 0, p),
        None,
        lut_out,
        buckets,
        false,
    );
}

/// Computes the 25 exact Dauparas `ProteinFeatures` atom-pair distances (`sqrt(d^2 + 1e-6)`)
/// between residue `i` and neighbor `j`, evaluating `sqrt` in 8-wide SIMD chunks (`3 x 8 + 1`).
#[inline]
fn pair_25_distances(
    a_i: &BackboneResidueAtoms,
    cb_i: [f32; 3],
    a_j: &BackboneResidueAtoms,
    cb_j: [f32; 3],
) -> [f32; 25] {
    let mut d = [
        dist_sq(a_i.ca, a_j.ca), // 0: Ca-Ca
        dist_sq(a_i.n, a_j.n),   // 1: N-N
        dist_sq(a_i.c, a_j.c),   // 2: C-C
        dist_sq(a_i.o, a_j.o),   // 3: O-O
        dist_sq(cb_i, cb_j),     // 4: Cb-Cb
        dist_sq(a_i.ca, a_j.n),  // 5: Ca-N
        dist_sq(a_i.ca, a_j.c),  // 6: Ca-C
        dist_sq(a_i.ca, a_j.o),  // 7: Ca-O
        dist_sq(a_i.ca, cb_j),   // 8: Ca-Cb
        dist_sq(a_i.n, a_j.c),   // 9: N-C
        dist_sq(a_i.n, a_j.o),   // 10: N-O
        dist_sq(a_i.n, cb_j),    // 11: N-Cb
        dist_sq(cb_i, a_j.c),    // 12: Cb-C
        dist_sq(cb_i, a_j.o),    // 13: Cb-O
        dist_sq(a_i.o, a_j.c),   // 14: O-C
        dist_sq(a_i.n, a_j.ca),  // 15: N-Ca
        dist_sq(a_i.c, a_j.ca),  // 16: C-Ca
        dist_sq(a_i.o, a_j.ca),  // 17: O-Ca
        dist_sq(cb_i, a_j.ca),   // 18: Cb-Ca
        dist_sq(a_i.c, a_j.n),   // 19: C-N
        dist_sq(a_i.o, a_j.n),   // 20: O-N
        dist_sq(cb_i, a_j.n),    // 21: Cb-N
        dist_sq(a_i.c, cb_j),    // 22: C-Cb
        dist_sq(a_i.o, cb_j),    // 23: O-Cb
        dist_sq(a_i.c, a_j.o),   // 24: C-O
    ];
    let (chunks, rem) = d.as_chunks_mut::<8>();
    for chunk in chunks {
        for v in chunk.iter_mut() {
            *v = (*v + 1e-6_f32).sqrt();
        }
    }
    for v in rem {
        *v = (*v + 1e-6_f32).sqrt();
    }
    d
}

/// Reusable, weight-independent backbone geometry extracted once in 1T for multi-checkpoint
/// `PVMPNN01` scoring (`v_48_002` + `v_48_020`, `SolubleMPNN`, Wave 2 `MembraneMPNN` node labels,
/// and Wave 3 multimer `chain_ids`; `INV-MPNN-SITE-GATE-MULTINOISE-1`).
///
/// Stores compact 25-pair distances (`<= 9.83 MiB` at `L = 2,048, K = 48`) instead of materialized
/// RBF expansions (`157.3 MiB`), remaining compatible with any `num_rbf`, `hidden_dim`, and layer
/// count sharing `(k_neighbors, max_rel_pos)`.
#[derive(Clone, Debug)]
pub struct PreparedBackboneFeatures {
    pub(crate) len: usize,
    pub(crate) k_neighbors: usize,
    pub(crate) k_eff: usize,
    pub(crate) max_rel_pos: usize,
    pub(crate) residue_idx: Vec<i64>,
    pub(crate) chain_ids: Vec<u16>,
    pub(crate) edge_idx: Vec<u32>,
    pub(crate) pos_buckets: Vec<u16>,
    pub(crate) pair_25_dist: Vec<f32>,
    pub(crate) membrane_labels: Option<Vec<MembraneResidueLabel>>,
}

impl PreparedBackboneFeatures {
    /// Number of backbone residues (`L >= 1`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` iff `self.len() == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Requested $k$-NN degree (`1..=MAX_MPNN_K_NEIGHBORS`).
    #[inline]
    #[must_use]
    pub const fn k_neighbors(&self) -> usize {
        self.k_neighbors
    }

    /// Effective neighbor count per residue (`min(k_neighbors, L)`).
    #[inline]
    #[must_use]
    pub const fn k_eff(&self) -> usize {
        self.k_eff
    }

    /// Clipped relative-position radius (`1..=MAX_MPNN_MAX_REL_POS`).
    #[inline]
    #[must_use]
    pub const fn max_rel_pos(&self) -> usize {
        self.max_rel_pos
    }

    /// Canonical gap- and chain-jump-aware polymer residue indices (`len == L`).
    #[inline]
    #[must_use]
    pub fn residue_idx(&self) -> &[i64] {
        &self.residue_idx
    }

    /// Contiguous per-residue chain IDs (`len == L`).
    #[inline]
    #[must_use]
    pub fn chain_ids(&self) -> &[u16] {
        &self.chain_ids
    }

    /// Flat `[L * k_eff]` deterministic $k$-NN neighbor indices.
    #[inline]
    #[must_use]
    pub fn edge_idx(&self) -> &[u32] {
        &self.edge_idx
    }

    /// Flat `[L * k_eff]` precomputed positional buckets in `0..=2 * max_rel_pos + 1`.
    #[inline]
    #[must_use]
    pub fn pos_buckets(&self) -> &[u16] {
        &self.pos_buckets
    }

    /// Flat `[L * k_eff * 25]` exact Dauparas 25 atom-pair distances ($\sqrt{d^2 + 10^{-6}}$).
    #[inline]
    #[must_use]
    pub fn pair_25_dist(&self) -> &[f32] {
        &self.pair_25_dist
    }

    /// Optional per-residue membrane environment labels (`len == L`, `None` on non-TM chains).
    #[inline]
    #[must_use]
    pub fn membrane_labels(&self) -> Option<&[MembraneResidueLabel]> {
        self.membrane_labels.as_deref()
    }
}

/// Canonical Single Source of Truth constructing per-atom 3-class [`MembraneResidueLabel`]s
/// (`0 = Soluble`, `1 = Interface`, `2 = Buried`) for Dauparas et al. (2025) `MembraneMPNN`
/// (`INV-MPNN-MEMBRANE-1`).
///
/// 1. Fast-exits `None` with zero heap allocations (`~1 µs`) whenever `count_tm_helices_19 == 0`.
/// 2. Labels `MEMBRANE_INTERFACE_FLANK_RESIDUES = 4` residues flanking each Hessa et al. (2007)
///    transmembrane $\alpha$-helix cap as [`MembraneResidueLabel::Interface`] (`~5.5–6.0 Å`
///    phospholipid headgroup zone; White & Wimley 1999; Lomize et al. 2012), then labels every
///    TM helix span as [`MembraneResidueLabel::Buried`] (`Buried > Interface > Soluble`).
/// 3. Projects onto `0..n_atoms` via `ref_to_atom` and activates **iff** at least one modeled 3D
///    atom is [`MembraneResidueLabel::Buried`] (preventing soluble ectodomain/kinase crystals of
///    single-pass TM receptors from misrouting into all-`Soluble` `MembraneMPNN`).
#[must_use]
pub fn build_atom_membrane_labels(
    ref_residues: &[Residue],
    ref_to_atom: &[Option<usize>],
    n_atoms: usize,
) -> Option<Vec<MembraneResidueLabel>> {
    if ref_residues.is_empty() || n_atoms == 0 {
        return None;
    }
    let slice = PolypeptideSlice::full_length(ref_residues);
    if count_tm_helices_19(slice) == 0 {
        return None;
    }
    let crop = compute_soluble_core_crop_with_anchors(slice, &[]);
    let seq_len = ref_residues.len();
    let mut seq_labels = vec![MembraneResidueLabel::Soluble; seq_len];
    let mut any_seq_tm = false;

    // Pass 1: mark ±4 aa juxtamembrane headgroup interface flanks around every TM helix cap.
    for ts in &crop.topology_spans {
        if ts.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        let s0 = usize::from(ts.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(ts.span.end_1based()).min(seq_len);
        if e0 <= s0 {
            continue;
        }
        any_seq_tm = true;
        let n_flank_start = s0.saturating_sub(MEMBRANE_INTERFACE_FLANK_RESIDUES);
        seq_labels[n_flank_start..s0].fill(MembraneResidueLabel::Interface);
        let c_flank_end = e0
            .saturating_add(MEMBRANE_INTERFACE_FLANK_RESIDUES)
            .min(seq_len);
        seq_labels[e0..c_flank_end].fill(MembraneResidueLabel::Interface);
    }
    if !any_seq_tm {
        return None;
    }

    // Pass 2: mark TM helix cores as Buried (strictly overriding Interface on short < 8 aa loops).
    for ts in &crop.topology_spans {
        if ts.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        let s0 = usize::from(ts.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(ts.span.end_1based()).min(seq_len);
        if e0 > s0 {
            seq_labels[s0..e0].fill(MembraneResidueLabel::Buried);
        }
    }

    // Pass 3: project onto model atoms with Buried > Interface > Soluble precedence; require >= 1 Buried atom.
    let mut atom_labels = vec![MembraneResidueLabel::Soluble; n_atoms];
    let mut any_buried_atom = false;
    for (r_idx, &label) in seq_labels.iter().enumerate() {
        if label == MembraneResidueLabel::Soluble {
            continue;
        }
        if let Some(atom_idx) = ref_to_atom.get(r_idx).copied().flatten()
            && atom_idx < n_atoms
        {
            atom_labels[atom_idx] = atom_labels[atom_idx].join(label);
            if label == MembraneResidueLabel::Buried {
                any_buried_atom = true;
            }
        }
    }
    any_buried_atom.then_some(atom_labels)
}

/// Constructs per-atom 3-class [`MembraneResidueLabel`]s (`0 = Soluble`, `1 = Interface`,
/// `2 = Buried`) directly from a 3D [`crate::membrane_slab::MembraneSlabResult`]
/// (`Buried` within `|z - z_center| <= half_thickness_a`, `Interface` within the `±4.0 Å`
/// headgroup zone, `Soluble` outside; `None` on `Soluble` chains or zero buried atoms;
/// `RM-165` / `RM-177` / `INV-3D-MEMBRANE-SLAB-1`).
#[must_use]
pub fn build_atom_membrane_labels_from_slab(
    atoms: &[BackboneResidueAtoms],
    slab: &crate::membrane_slab::MembraneSlabResult,
) -> Option<Vec<MembraneResidueLabel>> {
    slab.to_atom_membrane_labels(atoms)
}

#[inline]
fn compute_pos_bucket(
    res_q: i64,
    chain_q: u16,
    res_j: i64,
    chain_j: u16,
    max_rel: i64,
    inter_chain_bucket: usize,
) -> usize {
    if chain_q == chain_j {
        let clamped = (res_q - res_j).clamp(-max_rel, max_rel);
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "clamped + max_rel is strictly in [0, 2 * max_rel_pos] <= 2048"
        )]
        let b = (clamped + max_rel) as usize;
        b
    } else {
        inter_chain_bucket
    }
}

/// Validates `input` and `(k_neighbors, max_rel_pos)` bounds, then extracts weight-independent
/// $k$-NN edges, positional buckets, and 25 atom-pair distances once in 1T for shared reuse
/// across multiple `PVMPNN01` checkpoints (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
pub fn prepare_backbone_features(
    input: &MpnnBackboneInput<'_>,
    k_neighbors: usize,
    max_rel_pos: usize,
    scratch: &mut MpnnScratch,
) -> Result<PreparedBackboneFeatures, MpnnInputError> {
    let max_k = usize::from(MAX_MPNN_K_NEIGHBORS);
    if k_neighbors == 0 || k_neighbors > max_k {
        return Err(MpnnInputError::InvalidGeometryParam {
            field: "k_neighbors",
            value: k_neighbors,
            max: max_k,
        });
    }
    let max_rel_cap = usize::from(MAX_MPNN_MAX_REL_POS);
    if max_rel_pos == 0 || max_rel_pos > max_rel_cap {
        return Err(MpnnInputError::InvalidGeometryParam {
            field: "max_rel_pos",
            value: max_rel_pos,
            max: max_rel_cap,
        });
    }

    let mut residue_idx = Vec::new();
    let mut chain_ids = Vec::new();
    validate_and_build_indices(input, &mut residue_idx, &mut chain_ids)?;
    let len = input.atoms.len();

    let mut edge_idx = Vec::new();
    let k_eff = compute_knn_edges(input.atoms, k_neighbors, &mut edge_idx);

    scratch.cb.clear();
    scratch
        .cb
        .extend(input.atoms.iter().map(dauparas_virtual_cb));

    #[expect(
        clippy::cast_possible_wrap,
        reason = "max_rel_pos <= MAX_MPNN_MAX_REL_POS (1024) fits losslessly in i64"
    )]
    let max_rel_i64 = max_rel_pos as i64;
    let inter_chain_bucket = 2 * max_rel_pos + 1;

    let total_edges = len * k_eff;
    let mut pos_buckets = Vec::with_capacity(total_edges);
    let mut pair_25_dist = Vec::with_capacity(total_edges * 25);

    for (q, a_q) in input.atoms.iter().enumerate() {
        let cb_q = scratch.cb[q];
        let res_q = residue_idx[q];
        let chain_q = chain_ids[q];
        for &nbr_u32 in &edge_idx[q * k_eff..(q + 1) * k_eff] {
            let j = nbr_u32 as usize;
            let bucket = compute_pos_bucket(
                res_q,
                chain_q,
                residue_idx[j],
                chain_ids[j],
                max_rel_i64,
                inter_chain_bucket,
            );
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bucket <= 2 * MAX_MPNN_MAX_REL_POS + 1 = 2049 fits losslessly in u16"
            )]
            pos_buckets.push(bucket as u16);
            let dists = pair_25_distances(a_q, cb_q, &input.atoms[j], scratch.cb[j]);
            pair_25_dist.extend_from_slice(&dists);
        }
    }

    Ok(PreparedBackboneFeatures {
        len,
        k_neighbors,
        k_eff,
        max_rel_pos,
        residue_idx,
        chain_ids,
        edge_idx,
        pos_buckets,
        pair_25_dist,
        membrane_labels: input.membrane_labels.map(<[MembraneResidueLabel]>::to_vec),
    })
}

#[inline]
fn expand_pair_25_rbf(
    dists: &[f32; 25],
    inv_sigma: f32,
    rbf_neg_mu_inv_sigma: &[f32],
    dst: &mut [f32],
) {
    let num_rbf = rbf_neg_mu_inv_sigma.len();
    let (nm_chunks, nm_rem) = rbf_neg_mu_inv_sigma.as_chunks::<8>();
    for (pair_idx, &dist_val) in dists.iter().enumerate() {
        let scaled_d = dist_val * inv_sigma;
        let pair_dst = &mut dst[pair_idx * num_rbf..(pair_idx + 1) * num_rbf];
        let (out_chunks, out_rem) = pair_dst.as_chunks_mut::<8>();
        let n8 = out_chunks.len().min(nm_chunks.len());
        for (oc, nmc) in out_chunks[..n8].iter_mut().zip(&nm_chunks[..n8]) {
            for m in 0..8 {
                let z = scaled_d + nmc[m];
                oc[m] = exp_neg_f32(-(z * z));
            }
        }
        for (out_v, &nm) in out_rem.iter_mut().zip(nm_rem) {
            let z = scaled_d + nm;
            *out_v = exp_neg_f32(-(z * z));
        }
    }
}

fn fill_rbf_tile(
    atoms: &[BackboneResidueAtoms],
    edge_idx: &[u32],
    k_eff: usize,
    q_range: core::ops::Range<usize>,
    inv_sigma: f32,
    scratch: &mut MpnnScratch,
) {
    let num_rbf = scratch.rbf_neg_mu_inv_sigma.len();
    let rbf_dim = 25 * num_rbf;
    let q0 = q_range.start;
    for q in q_range {
        let a_q = &atoms[q];
        let cb_q = scratch.cb[q];
        let row_edges = &edge_idx[q * k_eff..(q + 1) * k_eff];
        for (k, &nbr_u32) in row_edges.iter().enumerate() {
            let j = nbr_u32 as usize;
            let dists = pair_25_distances(a_q, cb_q, &atoms[j], scratch.cb[j]);
            let base = ((q - q0) * k_eff + k) * rbf_dim;
            expand_pair_25_rbf(
                &dists,
                inv_sigma,
                &scratch.rbf_neg_mu_inv_sigma,
                &mut scratch.rbf_tile[base..base + rbf_dim],
            );
        }
    }
}

fn fill_rbf_tile_from_prepared(
    pair_25_dist: &[f32],
    k_eff: usize,
    q_range: core::ops::Range<usize>,
    inv_sigma: f32,
    scratch: &mut MpnnScratch,
) {
    let num_rbf = scratch.rbf_neg_mu_inv_sigma.len();
    let rbf_dim = 25 * num_rbf;
    let edge_start = q_range.start * k_eff;
    let edge_count = (q_range.end - q_range.start) * k_eff;
    let dist_chunks = pair_25_dist[edge_start * 25..(edge_start + edge_count) * 25]
        .as_chunks::<25>()
        .0;
    for (local_e, dists) in dist_chunks.iter().enumerate() {
        let base = local_e * rbf_dim;
        expand_pair_25_rbf(
            dists,
            inv_sigma,
            &scratch.rbf_neg_mu_inv_sigma,
            &mut scratch.rbf_tile[base..base + rbf_dim],
        );
    }
}

fn prepare_rbf_grid(num_rbf: usize, scratch: &mut MpnnScratch) -> f32 {
    scratch.rbf_mu.clear();
    scratch.rbf_neg_mu_inv_sigma.clear();
    let denom = (num_rbf - 1) as f32;
    let inv_sigma = (num_rbf as f32) / 20.0_f32;
    for m in 0..num_rbf {
        let mu = 2.0_f32 + (m as f32) * (20.0_f32 / denom);
        scratch.rbf_mu.push(mu);
        scratch.rbf_neg_mu_inv_sigma.push(-mu * inv_sigma);
    }
    inv_sigma
}

/// Evaluates `ProteinFeatures.forward` + `W_e` from pre-extracted [`PreparedBackboneFeatures`]
/// in L2-friendly residue tiles of width `<= 16` (`0.0 ULP` identical to
/// [`extract_initial_edge_embeddings`], zero redundant $k$-NN / $C_\beta$ / 25-pair `sqrt`).
pub(crate) fn extract_initial_edge_embeddings_from_prepared(
    weights: &MpnnWeightsView<'_>,
    prepared: &PreparedBackboneFeatures,
    scratch: &mut MpnnScratch,
    h_e_out: &mut Vec<f32>,
) {
    let cfg = weights.config();
    let len = prepared.len;
    let k_eff = prepared.k_eff;
    let d = cfg.hidden_dim;
    let p = cfg.pos_emb_dim;
    let rbf_dim = 25 * cfg.num_rbf;

    precompute_pos_emb_lut(weights, &mut scratch.pos_lut);
    let inv_sigma = prepare_rbf_grid(cfg.num_rbf, scratch);

    h_e_out.clear();
    h_e_out.resize(len * k_eff * d, 0.0);

    let max_tile_edges = EDGE_FEATURE_TILE_RESIDUES.min(len) * k_eff;
    scratch.rbf_tile.resize(max_tile_edges * rbf_dim, 0.0);
    scratch.tile_a.resize(max_tile_edges * d, 0.0);

    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_FEATURE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        fill_rbf_tile_from_prepared(&prepared.pair_25_dist, k_eff, q0..q1, inv_sigma, scratch);

        let rbf_slice = &scratch.rbf_tile[..tile_edges * rbf_dim];
        let e_slice = &mut scratch.tile_a[..tile_edges * d];
        matmul_nt_packed(
            rbf_slice,
            PackedWeights::col_block(&weights.edge_embedding, p, rbf_dim),
            None,
            e_slice,
            tile_edges,
            false,
        );

        let tile_buckets = &prepared.pos_buckets[q0 * k_eff..q1 * k_eff];
        for (local_e, &bucket_u16) in tile_buckets.iter().enumerate() {
            let bucket = usize::from(bucket_u16);
            let pos_vec = &scratch.pos_lut[bucket * d..(bucket + 1) * d];
            let e_vec = &mut e_slice[local_e * d..(local_e + 1) * d];
            add_and_layer_norm_in_place(e_vec, pos_vec, &weights.norm_edges);
        }

        let h_e_tile = &mut h_e_out[q0 * k_eff * d..q1 * k_eff * d];
        matmul_nt_packed(
            e_slice,
            PackedWeights::full(&weights.w_e),
            weights.w_e.bias,
            h_e_tile,
            tile_edges,
            false,
        );
        q0 = q1;
    }
}

/// Evaluates `ProteinFeatures.forward` + `W_e` in L2-friendly residue tiles of width `<= 16`,
/// writing initial encoded edge representations directly into `h_e_out` (`[L * k_eff * D]`).
pub(crate) fn extract_initial_edge_embeddings(
    weights: &MpnnWeightsView<'_>,
    atoms: &[BackboneResidueAtoms],
    edge_idx: &[u32],
    k_eff: usize,
    scratch: &mut MpnnScratch,
    h_e_out: &mut Vec<f32>,
) {
    let cfg = weights.config();
    let len = atoms.len();
    let d = cfg.hidden_dim;
    let p = cfg.pos_emb_dim;
    let rbf_dim = 25 * cfg.num_rbf;
    let max_rel = i64::from(weights.header().max_rel_pos);
    let inter_chain_bucket = 2 * cfg.max_rel_pos + 1;

    scratch.cb.clear();
    scratch.cb.extend(atoms.iter().map(dauparas_virtual_cb));
    precompute_pos_emb_lut(weights, &mut scratch.pos_lut);
    let inv_sigma = prepare_rbf_grid(cfg.num_rbf, scratch);

    h_e_out.clear();
    h_e_out.resize(len * k_eff * d, 0.0);

    let max_tile_edges = EDGE_FEATURE_TILE_RESIDUES.min(len) * k_eff;
    scratch.rbf_tile.resize(max_tile_edges * rbf_dim, 0.0);
    scratch.tile_a.resize(max_tile_edges * d, 0.0);

    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_FEATURE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        fill_rbf_tile(atoms, edge_idx, k_eff, q0..q1, inv_sigma, scratch);

        let rbf_slice = &scratch.rbf_tile[..tile_edges * rbf_dim];
        let e_slice = &mut scratch.tile_a[..tile_edges * d];
        matmul_nt_packed(
            rbf_slice,
            PackedWeights::col_block(&weights.edge_embedding, p, rbf_dim),
            None,
            e_slice,
            tile_edges,
            false,
        );

        for q in q0..q1 {
            let res_q = scratch.residue_idx[q];
            let chain_q = scratch.chain_ids[q];
            let row_edges = &edge_idx[q * k_eff..(q + 1) * k_eff];
            for (k, &nbr_u32) in row_edges.iter().enumerate() {
                let j = nbr_u32 as usize;
                let bucket = compute_pos_bucket(
                    res_q,
                    chain_q,
                    scratch.residue_idx[j],
                    scratch.chain_ids[j],
                    max_rel,
                    inter_chain_bucket,
                );
                let pos_vec = &scratch.pos_lut[bucket * d..(bucket + 1) * d];
                let e_vec =
                    &mut e_slice[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
                add_and_layer_norm_in_place(e_vec, pos_vec, &weights.norm_edges);
            }
        }

        let h_e_tile = &mut h_e_out[q0 * k_eff * d..q1 * k_eff * d];
        matmul_nt_packed(
            e_slice,
            PackedWeights::full(&weights.w_e),
            weights.w_e.bias,
            h_e_tile,
            tile_edges,
            false,
        );
        q0 = q1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::{PolymerGapRun, synthesize_ideal_backbone};
    use pvault_core::types::Residue;

    fn brute_force_knn(atoms: &[BackboneResidueAtoms], k_neighbors: usize) -> Vec<u32> {
        let len = atoms.len();
        let k_eff = k_neighbors.min(len);
        let mut out = Vec::with_capacity(len * k_eff);
        for (i, ai) in atoms.iter().enumerate() {
            let mut cands: Vec<KnnCandidate> = atoms
                .iter()
                .enumerate()
                .map(|(j, aj)| KnnCandidate {
                    dist_sq: if i == j { 0.0 } else { dist_sq(ai.ca, aj.ca) },
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "test chain length < 1000"
                    )]
                    idx: j as u32,
                })
                .collect();
            cands.sort_unstable();
            out.extend(cands.iter().take(k_eff).map(|c| c.idx));
        }
        out
    }

    #[test]
    fn aabb_knn_is_bit_exact_with_brute_force() {
        for len in [1usize, 12, 48, 80, 150] {
            let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
            let angles: Vec<(f32, f32, f32)> = (0..len)
                .map(|i| {
                    let phi = -1.05 + (i as f32 * 0.13).sin() * 0.4;
                    let psi = -0.78 + (i as f32 * 0.17).cos() * 0.4;
                    (phi, psi, core::f32::consts::PI)
                })
                .collect();
            let atoms = synthesize_ideal_backbone(&seq, &angles);
            let mut aabb_edges = Vec::new();
            let k_eff = compute_knn_edges(&atoms, 48, &mut aabb_edges);
            assert_eq!(k_eff, len.min(48));
            assert_eq!(aabb_edges, brute_force_knn(&atoms, 48));
        }
    }

    #[test]
    fn indices_enforce_additive_gaps_and_fail_closed_validation() {
        let seq = [Residue::A; 6];
        let angles = [(-1.05_f32, -0.78, core::f32::consts::PI); 6];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let mut res_idx = Vec::new();
        let mut chains = Vec::new();

        // Duplicate gap runs at atom_idx=2 coalesce additively: 3 + 5 = 8.
        let dup_gaps = [
            PolymerGapRun {
                atom_idx: 2,
                missing_residues: 3,
            },
            PolymerGapRun {
                atom_idx: 2,
                missing_residues: 5,
            },
        ];
        let inp = MpnnBackboneInput::single_chain(&atoms).with_gap_runs(&dup_gaps);
        validate_and_build_indices(&inp, &mut res_idx, &mut chains).expect("valid");
        assert_eq!(res_idx, vec![0, 1, 10, 11, 12, 13]);

        // Gap at atom_idx=0 fails closed.
        let bad_zero = [PolymerGapRun {
            atom_idx: 0,
            missing_residues: 2,
        }];
        assert_eq!(
            validate_and_build_indices(
                &MpnnBackboneInput::single_chain(&atoms).with_gap_runs(&bad_zero),
                &mut res_idx,
                &mut chains
            ),
            Err(MpnnInputError::GapRunOutOfBounds {
                atom_idx: 0,
                len: 6
            })
        );

        // Non-contiguous chain_ids fail closed.
        let bad_chains = [0u16, 0, 1, 1, 0, 0];
        assert_eq!(
            validate_and_build_indices(
                &MpnnBackboneInput::single_chain(&atoms).with_chain_ids(&bad_chains),
                &mut res_idx,
                &mut chains
            ),
            Err(MpnnInputError::ChainOrderInvalid {
                residue_idx: 4,
                chain_id: 0
            })
        );

        // Mismatched membrane_labels slice length fails closed.
        let bad_labels = [MembraneResidueLabel::Buried; 4];
        assert_eq!(
            validate_and_build_indices(
                &MpnnBackboneInput::single_chain(&atoms).with_membrane_labels(&bad_labels),
                &mut res_idx,
                &mut chains
            ),
            Err(MpnnInputError::LengthMismatch {
                field: "membrane_labels",
                expected: 6,
                actual: 4,
            })
        );
    }

    #[test]
    fn build_atom_membrane_labels_precedence_and_unmodeled_gate() {
        let parse =
            |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
        // 1. Soluble globular sequence -> None (zero-alloc fast path).
        let soluble = parse("MKDKEEEKKKAAADDDQQRREEKKGGSSDDKKRRQQEEAA");
        let id_map: Vec<Option<usize>> = (0..soluble.len()).map(Some).collect();
        assert!(build_atom_membrane_labels(&soluble, &id_map, soluble.len()).is_none());

        // 2. Single-pass TM protein with soluble flanks -> Buried core + ±4 aa Interface flanks.
        let single_tm = parse("MKDKEEEKKKAAADDDQQRRIILLVVFFLLIIVVLLIIVVFFLLIIVVGGSSDDKKRRQQEEAA");
        let full_map: Vec<Option<usize>> = (0..single_tm.len()).map(Some).collect();
        let labels =
            build_atom_membrane_labels(&single_tm, &full_map, single_tm.len()).expect("tm labels");
        let first_buried = labels
            .iter()
            .position(|&l| l == MembraneResidueLabel::Buried)
            .expect("buried core");
        let last_buried = labels
            .iter()
            .rposition(|&l| l == MembraneResidueLabel::Buried)
            .expect("last buried");
        assert!(last_buried >= first_buried + 15);
        for &flank in
            &labels[first_buried.saturating_sub(MEMBRANE_INTERFACE_FLANK_RESIDUES)..first_buried]
        {
            assert_eq!(flank, MembraneResidueLabel::Interface);
        }
        for &flank in &labels[last_buried + 1
            ..(last_buried + 1 + MEMBRANE_INTERFACE_FLANK_RESIDUES).min(labels.len())]
        {
            assert_eq!(flank, MembraneResidueLabel::Interface);
        }
        assert_eq!(labels[0], MembraneResidueLabel::Soluble);
        assert_eq!(*labels.last().expect("last"), MembraneResidueLabel::Soluble);

        // 3. Unmodeled-TM gate: crystal covering only soluble N-terminal ectodomain (zero Buried
        //    mapped atoms) MUST return None so it stays on ProteinMPNN.
        let mut ectodomain_only = vec![None; single_tm.len()];
        for (i, slot) in ectodomain_only.iter_mut().enumerate().take(first_buried) {
            *slot = Some(i);
        }
        assert!(build_atom_membrane_labels(&single_tm, &ectodomain_only, first_buried).is_none());

        // 4. Short inter-helix loop (< 8 aa): Buried overrides Interface on adjacent TM cores.
        let two_tm = parse(
            "MKDKEEEKKKIILLVVFFLLIIVVLLIIVVFFLLIIVVKKRRIILLVVFFLLIIVVLLIIVVFFLLIIVVDDKKRRQQEE",
        );
        let two_map: Vec<Option<usize>> = (0..two_tm.len()).map(Some).collect();
        let two_labels =
            build_atom_membrane_labels(&two_tm, &two_map, two_tm.len()).expect("two tm");
        let n_buried = two_labels
            .iter()
            .filter(|&&l| l == MembraneResidueLabel::Buried)
            .count();
        assert!(
            n_buried >= 35,
            "expected two buried TM cores, got {n_buried}"
        );
    }
}
