//! `RM-161` Fold-Pure `State3Di` Structural-Homolog Shallow-MSA Augmentation
//! (`pvault_query::reader::structural_msa_aug`, `INV-3DI-STRUCTURAL-MSA-AUG-1`).
//!
//! Strictly triggers only when sequence-only evolutionary depth remains genuinely shallow
//! (`eff_neff < 30.0`, after excised-domain containment and optional `pfam_a` fallback) AND
//! high-confidence query 3D evidence (`>= 50%` modeled, `>= 25` residues, experimental or
//! projected `mean pLDDT >= 50`) is available. Retrieves fold-pure structural homologs from
//! `structures.p3d` via `State3Di-v2` Syncmer/k-mer prefiltering, Stage-2 joint `1D + 3Di` DP,
//! and Stage-3 Kabsch `TM-score >= 0.50` + superposition-free `lDDT >= 0.40` + canonical AA
//! entropy (`>= 0.50 bits`, `INV-W4C-POLYALA-ENTROPY-4`) + Szymkiewicz–Simpson `< 80%`
//! containment-redundancy / self-hit exclusion.

use crate::reader::conservation::compute_ekeberg_weights_and_neff;
use crate::reader::epistasis_pool::{
    POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT, POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN,
    POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN,
};
use crate::reader::p3d_backbone::{BackboneResolvePolicy, resolve_p3d_backbone_with_policy};
use crate::reader::search_3di::{Stage2MsaAugSpec, collect_stage2_3di_candidates_for_msa_aug};
use pvault_3d::metrics::{
    LddtInclusionRadius, compute_ca_lddt_normalized, compute_kabsch_tm_score_normalized,
};
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun};
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::search::Joint3DiAlignment;
use pvault_core::types::{
    ByteExtent, Construct, FrameProjection, ModelAtom, P3dChainId, RawConformationEntry, Residue,
    State3Di, decode_predicted_plddt_q,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use rayon::prelude::*;
use std::borrow::Cow;

/// Canonical Wootton–Federhen Shannon entropy floor (`0.50 bits`, `INV-W4C-POLYALA-ENTROPY-4`)
/// rejecting poly-`ALA` and homopolymer cryo-EM backbone traces before structural MSA admission.
pub const STRUCTURAL_ROW_MIN_SHANNON_ENTROPY_BITS: f64 = 0.50;

/// Minimum non-self structural homolog count (`2`) required to rescue a zero-sequence orphan
/// (`plans.is_empty() && first_env_cid.is_none()`) into an augmented epistasis table.
pub const STRUCTURAL_ORPHAN_MIN_HOMOLOG_ROWS: usize = 2;

/// Configuration for `RM-161` `State3Di` structural-homolog shallow-MSA augmentation
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StructuralMsaAugConfig {
    /// Sequence-only `Neff` ceiling (`30.0`) strictly below which `RM-161` may activate.
    pub shallow_neff_floor: f32,
    /// Minimum anchor-projected `mean pLDDT` (`50`, decoded via `decode_predicted_plddt_q`)
    /// required on predicted query structures.
    pub min_query_plddt: u8,
    /// Minimum absolute modeled 3D residues (`25`) required on the anchor projection.
    pub min_modeled_residues: usize,
    /// Exact Kabsch `TM-score` floor (`0.50`, Xu & Zhang 2010) normalized by modeled query length.
    pub min_tm_score: f32,
    /// Superposition-free $C_\alpha$ `lDDT` floor (`0.40`, Mariani et al. 2013).
    pub min_lddt: f32,
    /// Maximum Stage-2 traced, protein-deduplicated candidates evaluated in Stage 3 (`96`).
    pub max_stage2_candidates: usize,
    /// Maximum non-redundant structural homolog rows appended to the MSA (`128`).
    pub max_augmented_rows: usize,
    /// Maximum query length (`2,048 aa`) eligible for structural augmentation (`<= 8.25 MiB`).
    pub max_query_len: usize,
    /// Maximum Stage-2 joint `1D + 3Di` Karlin–Altschul E-value (`10.0`,
    /// `INV-3DI-ZERO-VEP-DRIFT-5`).
    ///
    /// Calibrated real-decoy `State3Di-v2` E-values at `structures.p3d` scale (`1.3M` chains /
    /// `380M` residues) map genuine twilight-zone structural homologs (`TM >= 0.50 && lDDT >= 0.40`)
    /// into `[1e-6, 10.0]` (`max_e_value = 1e-3` would drop ~80% of valid shallow-MSA templates
    /// before Stage-3 exact Kabsch `TM-score >= 0.50` + `lDDT >= 0.40` verification). Keeping the
    /// Stage-2 recruitment gate at `10.0` matches Foldseek's default pre-superposition cutoff
    /// while Stage 3 enforces strict geometric fold purity.
    pub max_e_value: f64,
}

impl Default for StructuralMsaAugConfig {
    fn default() -> Self {
        Self {
            shallow_neff_floor: 30.0,
            min_query_plddt: 50,
            min_modeled_residues: 25,
            min_tm_score: 0.50,
            min_lddt: 0.40,
            max_stage2_candidates: 96,
            max_augmented_rows: 128,
            max_query_len: 2_048,
            max_e_value: 10.0,
        }
    }
}

/// Borrowed or owned query 3D backbone coordinates and quality provenance feeding `RM-161`.
#[derive(Clone, Debug)]
pub struct Query3dStructureEvidence<'a> {
    pub residues: Cow<'a, [Residue]>,
    pub atoms0: Cow<'a, [BackboneResidueAtoms]>,
    pub gap_runs: Cow<'a, [PolymerGapRun]>,
    pub quality_q: Cow<'a, [u8]>,
    pub is_experimental: bool,
    pub precomputed_3di: Option<Cow<'a, [State3Di]>>,
}

/// Closed 2-variant source of query 3D evidence enabling zero-cost lazy `.p3d` resolution on
/// deep families (`eff_neff >= 30.0`, `INV-3DI-STRUCTURAL-MSA-AUG-1`).
#[derive(Clone, Debug)]
pub enum Query3dEvidenceSource<'a> {
    /// Caller already resolved a 3D backbone (e.g., standalone `.pdb`, `dms_scoring`, `PrecomputedCluster3d`).
    Precomputed(Query3dStructureEvidence<'a>),
    /// Resolve lazily from `p3d` **only** if sequence-only `eff_neff < config.shallow_neff_floor`.
    LazyResolveFromP3d,
}

/// Input bundle for conditional `RM-161` `State3Di` structural-homolog shallow-MSA augmentation.
pub struct StructuralMsaAugInput<'a, S: VaultStorage> {
    pub p3d: &'a StructureVaultReader<S>,
    pub query_3d: Query3dEvidenceSource<'a>,
    pub config: StructuralMsaAugConfig,
}

/// Closed outcome ADT of conditional `RM-161` structural-homolog MSA augmentation
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum StructuralAugmentationOutcome {
    #[default]
    NotRequested,
    SkippedAlreadyDeep {
        pre_neff: f32,
    },
    SkippedTenantFiltered,
    SkippedQueryTooLong {
        query_len: usize,
    },
    SkippedInsufficient3dQuery,
    NoFoldPureHomologsFound,
    Augmented {
        pre_neff: f32,
        post_neff: f32,
        added_rows: usize,
        mean_tm_score: f32,
    },
}

impl StructuralAugmentationOutcome {
    /// Returns the number of non-redundant structural homolog rows appended (`0` on abstention).
    #[inline]
    #[must_use]
    pub const fn added_rows(self) -> usize {
        match self {
            Self::Augmented { added_rows, .. } => added_rows,
            Self::NotRequested
            | Self::SkippedAlreadyDeep { .. }
            | Self::SkippedTenantFiltered
            | Self::SkippedQueryTooLong { .. }
            | Self::SkippedInsufficient3dQuery
            | Self::NoFoldPureHomologsFound => 0,
        }
    }
}

/// Verified non-redundant structural homolog rows projected onto `anchor_residues` (`0..20` AA,
/// `20` = gap) with strictly monotonic per-row TM-score downweighting multipliers in `[0.20, 0.50]`.
#[derive(Clone, Debug, Default)]
pub struct AugmentedStructuralRows {
    pub flat_aa: Vec<u8>,
    pub n_rows: usize,
    pub weight_multipliers: Vec<f32>,
    pub tm_scores: Vec<f32>,
    pub lddts: Vec<f32>,
}

/// Result of [`retrieve_structural_msa_homologs`].
#[derive(Clone, Debug)]
pub struct StructuralMsaRetrievalResult {
    pub rows: AugmentedStructuralRows,
    pub outcome: StructuralAugmentationOutcome,
    /// Optional anchor-aligned $C_\alpha$ coordinates derived from the validated query 3D evidence
    /// (reusable by `VaultService` to avoid a duplicate `.p3d` lookup on shallow families).
    pub resolved_3d_ca_coords: Option<Vec<Option<[f32; 3]>>>,
}

/// Conservative engineering linear `TM-score -> weight multiplier` discount in `[0.20, 0.50]`
/// (`0.20` at `TM = 0.50`, `0.50` at `TM = 1.00`, fail-closed `0.20` on non-finite input).
///
/// This is a locally tuned conservative down-weighting heuristic (not a peer-reviewed thermodynamic
/// or phylogenetic weight) ensuring remote 3D structural analogs (`TM >= 0.50`) augment shallow
/// sequence pools without outweighing direct sequence homologs (`1.0`) in downstream DCA/epistasis
/// site-frequency estimates.
#[inline]
#[must_use]
pub fn structural_row_weight_multiplier(tm_score: f32) -> f32 {
    if !tm_score.is_finite() {
        return 0.20;
    }
    (0.20 + 0.60 * (tm_score - 0.50)).clamp(0.20, 0.50)
}

/// Computes canonical Wootton–Federhen Shannon entropy (bits) over canonical amino-acid bytes
/// (`0..20`; bytes `>= FLAT_MSA_GAP_BYTE` ignored), returning `(canonical_count, entropy_bits)`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence lengths <= 16384 fit losslessly in f64"
)]
pub fn canonical_aa_count_and_shannon_entropy(row: &[u8]) -> (usize, f64) {
    let mut counts = [0u32; 20];
    let mut n = 0usize;
    for &b in row {
        if b < FLAT_MSA_GAP_BYTE {
            counts[usize::from(b)] += 1;
            n += 1;
        }
    }
    if n == 0 {
        return (0, 0.0);
    }
    let inv_n = 1.0 / (n as f64);
    let mut entropy = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = f64::from(c) * inv_n;
            entropy -= p * p.log2();
        }
    }
    (n, entropy.max(0.0))
}

/// Szymkiewicz–Simpson overlap-coefficient containment identity gate (`matches / min(u_cand, u_r) >= 0.80`,
/// exact integer form `matches * 5 >= min(u_cand, u_r) * 4`).
///
/// Strict mathematical superset of Ekeberg `80%` Jaccard (`union >= max(u_cand, u_r) >= min(u_cand, u_r)`),
/// rejecting full-length AND truncated `50%..79%`-coverage `>= 80%`-ID PDB self-hits and existing
/// sequence-homolog copies while avoiding tiny-overlap false rejections.
#[inline]
#[must_use]
pub fn row_fails_containment_redundancy_gate(
    cand: &[u8],
    u_cand: usize,
    existing: &[u8],
    u_existing: usize,
) -> bool {
    let denom = u_cand.min(u_existing);
    if denom == 0 {
        return false;
    }
    let mut matches = 0usize;
    for (&a, &b) in cand.iter().zip(existing.iter()) {
        if a < FLAT_MSA_GAP_BYTE && a == b {
            matches += 1;
        }
    }
    matches.saturating_mul(5) >= denom.saturating_mul(4)
}

#[inline]
fn atom_ca_is_finite(atom: &BackboneResidueAtoms) -> bool {
    atom.ca.iter().all(|c| c.is_finite())
}

struct ProjectedQuery3d {
    query_3di: Vec<State3Di>,
    dense_atoms: Vec<BackboneResidueAtoms>,
    anchor_to_dense: Vec<Option<u16>>,
    resolved_ca_coords: Vec<Option<[f32; 3]>>,
    projected_modeled_count: usize,
}

fn validate_and_project_query_3d(
    anchor_residues: &[Residue],
    ev: &Query3dStructureEvidence<'_>,
    config: &StructuralMsaAugConfig,
) -> Option<ProjectedQuery3d> {
    let n_ev = ev.residues.len();
    if n_ev == 0 || ev.atoms0.len() != n_ev {
        return None;
    }
    if !crate::reader::p3d_backbone::is_valid_p3d_quality_track(
        ev.is_experimental,
        ev.quality_q.len(),
        n_ev,
    ) {
        return None;
    }

    let states_3di_cow: Cow<'_, [State3Di]> = match ev.precomputed_3di.as_deref() {
        Some(pre) if pre.len() == n_ev => Cow::Borrowed(pre),
        _ => Cow::Owned(extract_3di_sequence_with_gaps(&ev.atoms0, &ev.gap_runs)),
    };
    if states_3di_cow.len() != n_ev {
        return None;
    }

    let anchor_len = anchor_residues.len();
    let exact_frame = ev.residues.as_ref() == anchor_residues;
    let proj_opt = (!exact_frame)
        .then(|| FrameProjection::<Construct, ModelAtom>::build(anchor_residues, &ev.residues));

    let mut query_3di = vec![State3Di::Unknown; anchor_len];
    let mut dense_atoms = Vec::with_capacity(anchor_len.min(n_ev));
    let mut anchor_to_dense = vec![None; anchor_len];
    let mut resolved_ca_coords = vec![None; anchor_len];
    let mut plddt_sum = 0u64;
    let mut plddt_count = 0u64;

    for q_idx in 0..anchor_len {
        let model_idx = if exact_frame {
            Some(q_idx)
        } else {
            proj_opt
                .as_ref()
                .and_then(|p| p.project_raw_0based(q_idx))
                .map(pvault_core::types::Pos0::as_usize)
        };
        let Some(m_idx) = model_idx.filter(|&i| i < n_ev) else {
            continue;
        };
        let atom = ev.atoms0[m_idx];
        if !atom_ca_is_finite(&atom) {
            continue;
        }
        let Ok(dense_idx) = u16::try_from(dense_atoms.len()) else {
            return None;
        };
        dense_atoms.push(atom);
        anchor_to_dense[q_idx] = Some(dense_idx);
        resolved_ca_coords[q_idx] = Some(atom.ca);
        query_3di[q_idx] = states_3di_cow[m_idx];
        if !ev.is_experimental
            && let Some(&raw_q) = ev.quality_q.get(m_idx)
            && let Some(p_u8) = decode_predicted_plddt_q(raw_q)
        {
            plddt_sum += u64::from(p_u8);
            plddt_count += 1;
        }
    }

    let projected_modeled_count = dense_atoms.len();
    if projected_modeled_count < config.min_modeled_residues
        || projected_modeled_count.saturating_mul(2) < anchor_len
    {
        return None;
    }
    if !ev.is_experimental {
        if plddt_count == 0 {
            return None;
        }
        if plddt_sum < u64::from(config.min_query_plddt).saturating_mul(plddt_count) {
            return None;
        }
    }

    Some(ProjectedQuery3d {
        query_3di,
        dense_atoms,
        anchor_to_dense,
        resolved_ca_coords,
        projected_modeled_count,
    })
}

/// Lazily resolves a validated [`Query3dStructureEvidence`] for `anchor_residues` from `p3d`
/// (exact `SeqHash64` join first, then `.p1d` homology fallback + excised-domain sub-domain
/// slicing on `<= 128 aa` queries), enforcing the `RM-161` `anchor_residues.len() <= max_residues`
/// DP memory ceiling upfront.
#[must_use]
pub fn resolve_p3d_query_3d_evidence<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    anchor_residues: &[Residue],
    max_residues: usize,
) -> Option<Query3dStructureEvidence<'static>> {
    if anchor_residues.is_empty() || anchor_residues.len() > max_residues {
        return None;
    }
    let resolved = resolve_p3d_backbone_with_policy(
        p3d,
        anchor_residues,
        max_residues,
        BackboneResolvePolicy::STRUCTURAL_MSA_AUG,
    )?;
    Some(Query3dStructureEvidence {
        residues: Cow::Owned(resolved.residues),
        atoms0: Cow::Owned(resolved.atoms0),
        gap_runs: Cow::Owned(resolved.gap_runs),
        quality_q: Cow::Owned(resolved.quality_q),
        is_experimental: resolved.is_experimental,
        precomputed_3di: resolved.precomputed_3di.map(Cow::Owned),
    })
}

struct PreFilteredStructuralCandidate {
    c_idx: usize,
    chain_id: u32,
    cid: P3dChainId,
    aln: Joint3DiAlignment,
    t_res: Vec<Residue>,
    projected_aa: Vec<u8>,
}

struct VerifiedStructuralCandidate {
    chain_id: u32,
    tm_score: f32,
    lddt: f32,
    dp_score: i32,
    projected_aa: Vec<u8>,
}

/// Phase 3a zero-3D pre-filter: checks canonical AA coverage, Wootton–Federhen Shannon entropy
/// (`>= 0.50 bits`, `INV-W4C-POLYALA-ENTROPY-4`), modeled-pair upper bound, and Szymkiewicz–Simpson
/// `< 80%` containment redundancy against `anchor_residues` and `existing_flat_msa` BEFORE paying
/// Section-5 conformation prefetch, `NeRF` backbone reconstruction, Kabsch TM-score, or $C_\alpha$ lDDT.
fn prefilter_stage3_candidates_by_sequence_and_redundancy<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    anchor_residues: &[Residue],
    existing_flat_msa: &[u8],
    existing_n_rows: usize,
    stage2_hits: Vec<(usize, Joint3DiAlignment)>,
    proj: &ProjectedQuery3d,
    min_query_cov_pct: u8,
) -> Vec<PreFilteredStructuralCandidate> {
    let l_cols = anchor_residues.len();
    let anchor_row: Vec<u8> = anchor_residues
        .iter()
        .map(|r| {
            let b = r.as_u8();
            if b < FLAT_MSA_GAP_BYTE {
                b
            } else {
                FLAT_MSA_GAP_BYTE
            }
        })
        .collect();
    let u_anchor = anchor_row
        .iter()
        .filter(|&&b| b < FLAT_MSA_GAP_BYTE)
        .count();

    let safe_existing_rows = existing_n_rows.min(existing_flat_msa.len() / l_cols);
    let mut existing_u_counts = Vec::with_capacity(safe_existing_rows);
    for r in 0..safe_existing_rows {
        let row = &existing_flat_msa[r * l_cols..(r + 1) * l_cols];
        existing_u_counts.push(row.iter().filter(|&&b| b < FLAT_MSA_GAP_BYTE).count());
    }

    let min_abs_pairs = 25usize.min(proj.projected_modeled_count);
    let cov_num = usize::from(min_query_cov_pct);
    let mut survivors = Vec::new();

    for (c_idx, aln) in stage2_hits {
        let Ok(chain_ord) = u32::try_from(c_idx) else {
            continue;
        };
        let Some(cid) = P3dChainId::new(chain_ord) else {
            continue;
        };
        let Ok(t_res) = p3d.unpack_chain_residues(cid) else {
            continue;
        };

        let mut projected_aa = vec![FLAT_MSA_GAP_BYTE; l_cols];
        let mut modeled_aligned_upper = 0usize;
        for &(qp, tp) in &aln.aligned_pairs {
            let q_idx = usize::from(qp);
            let t_idx = usize::from(tp);
            if q_idx >= l_cols || t_idx >= t_res.len() {
                continue;
            }
            let res_byte = t_res[t_idx].as_u8();
            if res_byte < FLAT_MSA_GAP_BYTE {
                projected_aa[q_idx] = res_byte;
            }
            if proj.anchor_to_dense[q_idx].is_some() {
                modeled_aligned_upper += 1;
            }
        }

        // Sound upper bound: finite-Ca filtering in Phase 3b can only keep <= modeled_aligned_upper.
        if modeled_aligned_upper < min_abs_pairs
            || modeled_aligned_upper.saturating_mul(100)
                < proj.projected_modeled_count.saturating_mul(cov_num)
        {
            continue;
        }

        // Canonical AA coverage & Wootton–Federhen Shannon entropy gate (`INV-W4C-POLYALA-ENTROPY-4`).
        let (u_cand, entropy_bits) = canonical_aa_count_and_shannon_entropy(&projected_aa);
        if u_cand < min_abs_pairs
            || u_cand.saturating_mul(100) < proj.projected_modeled_count.saturating_mul(cov_num)
            || !entropy_bits.is_finite()
            || entropy_bits < STRUCTURAL_ROW_MIN_SHANNON_ENTROPY_BITS
        {
            continue;
        }

        if row_fails_containment_redundancy_gate(&projected_aa, u_cand, &anchor_row, u_anchor) {
            continue;
        }
        let redundant_with_seq = (0..safe_existing_rows).any(|r| {
            let row = &existing_flat_msa[r * l_cols..(r + 1) * l_cols];
            row_fails_containment_redundancy_gate(&projected_aa, u_cand, row, existing_u_counts[r])
        });
        if redundant_with_seq {
            continue;
        }

        survivors.push(PreFilteredStructuralCandidate {
            c_idx,
            chain_id: chain_ord,
            cid,
            aln,
            t_res,
            projected_aa,
        });
    }
    survivors
}

fn evaluate_stage3_candidate<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    cand: PreFilteredStructuralCandidate,
    proj: &ProjectedQuery3d,
    min_query_cov_pct: u8,
    config: &StructuralMsaAugConfig,
) -> Option<VerifiedStructuralCandidate> {
    let (t_frame, _, _) = p3d.load_state0_frame(cand.cid).ok()?;
    if cand.t_res.len() != t_frame.len() {
        return None;
    }
    let t_atoms = t_frame.reconstruct_full(&cand.t_res).ok()?;
    if t_atoms.len() != cand.t_res.len() {
        return None;
    }

    let anchor_len = proj.anchor_to_dense.len();
    let mut paired_q = Vec::with_capacity(cand.aln.aligned_pairs.len());
    let mut paired_t = Vec::with_capacity(cand.aln.aligned_pairs.len());
    let mut dense_pairs = Vec::with_capacity(cand.aln.aligned_pairs.len());

    for &(qp, tp) in &cand.aln.aligned_pairs {
        let q_idx = usize::from(qp);
        let t_idx = usize::from(tp);
        if q_idx >= anchor_len || t_idx >= cand.t_res.len() {
            continue;
        }
        if let Some(dense_qp) = proj.anchor_to_dense[q_idx]
            && let Some(&ta) = t_atoms.get(t_idx)
            && atom_ca_is_finite(&ta)
        {
            paired_q.push(proj.dense_atoms[usize::from(dense_qp)]);
            paired_t.push(ta);
            dense_pairs.push((dense_qp, tp));
        }
    }

    let min_abs_pairs = 25usize.min(proj.projected_modeled_count);
    let cov_num = usize::from(min_query_cov_pct);
    if paired_q.len() < min_abs_pairs
        || paired_q.len().saturating_mul(100) < proj.projected_modeled_count.saturating_mul(cov_num)
    {
        return None;
    }

    let tm_res =
        compute_kabsch_tm_score_normalized(&paired_q, &paired_t, proj.projected_modeled_count);
    if !tm_res.tm_score.is_finite() || tm_res.tm_score < config.min_tm_score {
        return None;
    }
    let lddt_res = compute_ca_lddt_normalized(
        &proj.dense_atoms,
        &t_atoms,
        &dense_pairs,
        LddtInclusionRadius::default(),
    );
    if !lddt_res.global_lddt.is_finite() || lddt_res.global_lddt < config.min_lddt {
        return None;
    }

    Some(VerifiedStructuralCandidate {
        chain_id: cand.chain_id,
        tm_score: tm_res.tm_score,
        lddt: lddt_res.global_lddt,
        dp_score: cand.aln.score,
        projected_aa: cand.projected_aa,
    })
}

fn collect_verified_structural_rows(
    verified: Vec<VerifiedStructuralCandidate>,
    max_rows: usize,
) -> AugmentedStructuralRows {
    let mut out = AugmentedStructuralRows::default();
    for cand in verified.into_iter().take(max_rows) {
        out.flat_aa.extend_from_slice(&cand.projected_aa);
        out.weight_multipliers
            .push(structural_row_weight_multiplier(cand.tm_score));
        out.tm_scores.push(cand.tm_score);
        out.lddts.push(cand.lddt);
        out.n_rows += 1;
    }
    out
}

fn prefetch_and_verify_stage3_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    survivors: Vec<PreFilteredStructuralCandidate>,
    proj: &ProjectedQuery3d,
    min_query_cov_pct: u8,
    config: &StructuralMsaAugConfig,
) -> Vec<VerifiedStructuralCandidate> {
    if survivors.is_empty() {
        return Vec::new();
    }
    // Offset-sorted batched Section 5 prefetch strictly for Phase 3a non-redundant survivors.
    let view = p3d.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let mut prefetch_extents: Vec<ByteExtent> = survivors
        .iter()
        .filter_map(|cand| {
            confs
                .get(chains.get(cand.c_idx)?.first_conf_id as usize)
                .and_then(RawConformationEntry::frame_extent)
        })
        .collect();
    prefetch_extents.sort_unstable_by_key(|ext| ext.offset);
    let _ = p3d.storage().fetch_extents(&prefetch_extents);

    let mut verified: Vec<VerifiedStructuralCandidate> = survivors
        .into_par_iter()
        .filter_map(|cand| evaluate_stage3_candidate(p3d, cand, proj, min_query_cov_pct, config))
        .collect();

    // Strict deterministic total ordering before capping (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
    verified.sort_unstable_by(|a, b| {
        b.tm_score
            .total_cmp(&a.tm_score)
            .then_with(|| b.lddt.total_cmp(&a.lddt))
            .then_with(|| b.dp_score.cmp(&a.dp_score))
            .then_with(|| a.chain_id.cmp(&b.chain_id))
    });
    verified
}

/// Computes the genuine post-augmentation Ekeberg-reweighted effective depth (`post_neff`)
/// matching `epistasis_pool.rs` bit-for-bit (`INV-3DI-STRUCTURAL-MSA-AUG-1`):
/// - When `existing_flat_msa` supplies `valid_existing_rows > 0` full-width rows, merges those
///   sequence rows (multiplier `1.0`) with `rows.flat_aa` (per-row `rows.weight_multipliers[r]`)
///   and evaluates [`compute_ekeberg_weights_and_neff`].
/// - When `valid_existing_rows == 0 && pre_neff == 0.0` (true zero-sequence orphan), pins encoded
///   `anchor_residues` as row `0` (multiplier `1.0`) ahead of `rows.flat_aa` before Ekeberg
///   reweighting, matching `epistasis_pool.rs` and guaranteeing physically valid `post_neff >= 1.0`.
/// - When `valid_existing_rows == 0 && pre_neff > 0.0` (caller supplied precomputed `pre_neff`
///   without raw sequence rows), evaluates Ekeberg weights over `rows.flat_aa` scaled by
///   `rows.weight_multipliers` and adds `pre_neff`.
#[must_use]
fn compute_augmented_effective_neff(
    anchor_residues: &[Residue],
    existing_flat_msa: &[u8],
    existing_n_rows: usize,
    pre_neff: f32,
    rows: &AugmentedStructuralRows,
) -> f32 {
    let anchor_len = anchor_residues.len();
    if anchor_len == 0 || rows.n_rows == 0 {
        return pre_neff;
    }
    let valid_existing_rows = existing_n_rows.min(existing_flat_msa.len() / anchor_len);
    let struct_rows = rows.n_rows.min(rows.flat_aa.len() / anchor_len);
    if struct_rows == 0 {
        return pre_neff;
    }
    let struct_bytes = &rows.flat_aa[..struct_rows * anchor_len];

    if valid_existing_rows > 0 {
        let total_rows = valid_existing_rows + struct_rows;
        let mut combined = Vec::with_capacity(total_rows * anchor_len);
        combined.extend_from_slice(&existing_flat_msa[..valid_existing_rows * anchor_len]);
        combined.extend_from_slice(struct_bytes);
        let ekeberg = compute_ekeberg_weights_and_neff(&combined, total_rows, anchor_len);
        let mut total_neff = 0.0f32;
        for (r, &w_ek) in ekeberg.weights.iter().enumerate() {
            let mult = if r < valid_existing_rows {
                1.0
            } else {
                rows.weight_multipliers
                    .get(r - valid_existing_rows)
                    .copied()
                    .unwrap_or(0.20)
            };
            total_neff += w_ek * mult;
        }
        return total_neff;
    }

    if pre_neff == 0.0 {
        let total_rows = 1 + struct_rows;
        let mut combined = Vec::with_capacity(total_rows * anchor_len);
        combined.extend(
            anchor_residues
                .iter()
                .map(|r| r.as_u8().min(FLAT_MSA_GAP_BYTE)),
        );
        combined.extend_from_slice(struct_bytes);
        let ekeberg = compute_ekeberg_weights_and_neff(&combined, total_rows, anchor_len);
        let mut total_neff = 0.0f32;
        for (r, &w_ek) in ekeberg.weights.iter().enumerate() {
            let mult = if r == 0 {
                1.0
            } else {
                rows.weight_multipliers.get(r - 1).copied().unwrap_or(0.20)
            };
            total_neff += w_ek * mult;
        }
        return total_neff;
    }

    let ekeberg = compute_ekeberg_weights_and_neff(struct_bytes, struct_rows, anchor_len);
    let struct_neff: f32 = ekeberg
        .weights
        .iter()
        .enumerate()
        .map(|(r, &w_ek)| w_ek * rows.weight_multipliers.get(r).copied().unwrap_or(0.20))
        .sum();
    pre_neff + struct_neff
}

#[must_use]
fn build_augmented_outcome(
    anchor_residues: &[Residue],
    existing_flat_msa: &[u8],
    existing_n_rows: usize,
    pre_neff: f32,
    rows: &AugmentedStructuralRows,
) -> StructuralAugmentationOutcome {
    if rows.n_rows == 0 {
        return StructuralAugmentationOutcome::NoFoldPureHomologsFound;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "rows.n_rows <= max_augmented_rows (128) fits losslessly in f32"
    )]
    let mean_tm = rows.tm_scores.iter().copied().sum::<f32>() / (rows.n_rows as f32);
    let post_neff = compute_augmented_effective_neff(
        anchor_residues,
        existing_flat_msa,
        existing_n_rows,
        pre_neff,
        rows,
    );
    StructuralAugmentationOutcome::Augmented {
        pre_neff,
        post_neff,
        added_rows: rows.n_rows,
        mean_tm_score: mean_tm,
    }
}

fn abstained_retrieval(outcome: StructuralAugmentationOutcome) -> StructuralMsaRetrievalResult {
    StructuralMsaRetrievalResult {
        rows: AugmentedStructuralRows::default(),
        outcome,
        resolved_3d_ca_coords: None,
    }
}

/// Retrieves fold-pure, non-redundant structural homolog rows from `input.p3d` strictly for
/// genuinely shallow (`pre_neff < config.shallow_neff_floor`), non-tenant-filtered families
/// (`INV-3DI-STRUCTURAL-MSA-AUG-1`).
#[must_use]
pub fn retrieve_structural_msa_homologs<S: VaultStorage>(
    anchor_residues: &[Residue],
    existing_flat_msa: &[u8],
    existing_n_rows: usize,
    pre_neff: f32,
    is_tenant_filtered: bool,
    input: &StructuralMsaAugInput<'_, S>,
) -> StructuralMsaRetrievalResult {
    let config = &input.config;
    if is_tenant_filtered {
        return abstained_retrieval(StructuralAugmentationOutcome::SkippedTenantFiltered);
    }
    if !pre_neff.is_finite() || pre_neff < 0.0 || pre_neff >= config.shallow_neff_floor {
        return abstained_retrieval(StructuralAugmentationOutcome::SkippedAlreadyDeep { pre_neff });
    }
    let anchor_len = anchor_residues.len();
    if anchor_len == 0 || anchor_len > config.max_query_len {
        return abstained_retrieval(StructuralAugmentationOutcome::SkippedQueryTooLong {
            query_len: anchor_len,
        });
    }

    let resolved_owned: Option<Query3dStructureEvidence<'static>> = match &input.query_3d {
        Query3dEvidenceSource::Precomputed(_) => None,
        Query3dEvidenceSource::LazyResolveFromP3d => {
            resolve_p3d_query_3d_evidence(input.p3d, anchor_residues, config.max_query_len)
        }
    };
    let ev_ref: Option<&Query3dStructureEvidence<'_>> = match &input.query_3d {
        Query3dEvidenceSource::Precomputed(ev) => Some(ev),
        Query3dEvidenceSource::LazyResolveFromP3d => resolved_owned.as_ref(),
    };
    let Some(proj) =
        ev_ref.and_then(|ev| validate_and_project_query_3d(anchor_residues, ev, config))
    else {
        return abstained_retrieval(StructuralAugmentationOutcome::SkippedInsufficient3dQuery);
    };

    let is_excised = anchor_len <= POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN;
    let min_query_cov_pct = if is_excised {
        POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT
    } else {
        50
    };
    let max_len_override = is_excised.then_some(POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN);
    let stage2_hits = collect_stage2_3di_candidates_for_msa_aug(
        input.p3d,
        &Stage2MsaAugSpec {
            query_aa: anchor_residues,
            query_3di: &proj.query_3di,
            min_query_cov_pct,
            max_e_value: config.max_e_value,
            max_len_override,
            stage2_cap: config.max_stage2_candidates,
        },
    );
    if stage2_hits.is_empty() {
        return StructuralMsaRetrievalResult {
            rows: AugmentedStructuralRows::default(),
            outcome: StructuralAugmentationOutcome::NoFoldPureHomologsFound,
            resolved_3d_ca_coords: Some(proj.resolved_ca_coords),
        };
    }

    let survivors = prefilter_stage3_candidates_by_sequence_and_redundancy(
        input.p3d,
        anchor_residues,
        existing_flat_msa,
        existing_n_rows,
        stage2_hits,
        &proj,
        min_query_cov_pct,
    );
    if survivors.is_empty() {
        return StructuralMsaRetrievalResult {
            rows: AugmentedStructuralRows::default(),
            outcome: StructuralAugmentationOutcome::NoFoldPureHomologsFound,
            resolved_3d_ca_coords: Some(proj.resolved_ca_coords),
        };
    }

    let verified = prefetch_and_verify_stage3_candidates(
        input.p3d,
        survivors,
        &proj,
        min_query_cov_pct,
        config,
    );
    let rows = collect_verified_structural_rows(verified, config.max_augmented_rows);
    let outcome = build_augmented_outcome(
        anchor_residues,
        existing_flat_msa,
        existing_n_rows,
        pre_neff,
        &rows,
    );
    StructuralMsaRetrievalResult {
        rows,
        outcome,
        resolved_3d_ca_coords: Some(proj.resolved_ca_coords),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;

    fn residues_from_str(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    /// Generates an idealized 3D alpha-helical backbone of `n` residues with realistic geometry.
    fn synthetic_helix_atoms(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
        synthesize_ideal_backbone(residues, &angles)
    }

    struct SyntheticP3dChain<'a> {
        accession: &'a str,
        seq: &'a str,
        atoms: Vec<BackboneResidueAtoms>,
        source: StructureSource,
        quality_q: Vec<u8>,
    }

    fn build_synthetic_p3d(
        chains: &[SyntheticP3dChain<'_>],
    ) -> anyhow::Result<(tempfile::TempDir, StructureVaultReader<LocalP3dMmapStorage>)> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test_rm161.p3d");
        let mut writer = StructureVaultWriter::new();
        for c in chains {
            let res = residues_from_str(c.seq);
            let mut frame = AnchoredTorsionFrame::from_cartesian(&res, &c.atoms, None)?;
            frame.quality_q.clone_from(&c.quality_q);
            let states_3di = extract_3di_sequence_with_gaps(&c.atoms, &[]);
            writer.add_chain(P3dChainInput {
                accession: c.accession.to_owned(),
                secondary_accession: None,
                description: format!("synthetic {}", c.accession),
                tax_id: TaxId::new(9606),
                residues: res.clone(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?)
                    .ok_or_else(|| anyhow::anyhow!("invalid span"))?,
                resolution: None,
                source: c.source,
                col0_quality_q: c.quality_q.first().copied().unwrap_or(90),
                col1_worst_quality_q: c.quality_q.iter().copied().min().unwrap_or(90),
                states_3di,
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        writer.finish(&path)?;
        let reader = StructureVaultReader::open(LocalP3dMmapStorage::open(&path)?)?;
        Ok((dir, reader))
    }

    #[test]
    fn test_rm161_weight_multiplier_entropy_and_containment_gate() {
        // Monotonicity & fail-closed bounds of structural_row_weight_multiplier.
        assert!((structural_row_weight_multiplier(0.50) - 0.20).abs() < 1e-6);
        assert!((structural_row_weight_multiplier(0.75) - 0.35).abs() < 1e-6);
        assert!((structural_row_weight_multiplier(1.00) - 0.50).abs() < 1e-6);
        assert!((structural_row_weight_multiplier(f32::NAN) - 0.20).abs() < 1e-6);

        // Poly-ALA fails Shannon entropy gate (`H == 0.0 < 0.50 bits`), diverse AA passes.
        let poly_ala = vec![Residue::A.as_u8(); 60];
        let (cnt_a, h_a) = canonical_aa_count_and_shannon_entropy(&poly_ala);
        assert_eq!(cnt_a, 60);
        assert!(h_a < STRUCTURAL_ROW_MIN_SHANNON_ENTROPY_BITS);

        let diverse: Vec<u8> = (0u8..60).map(|i| i % 20).collect();
        let (cnt_d, h_d) = canonical_aa_count_and_shannon_entropy(&diverse);
        assert_eq!(cnt_d, 60);
        assert!(h_d > 4.0);

        // Szymkiewicz–Simpson containment gate rejects truncated 60/100 100%-ID self-hit,
        // while admitting a 60/100 35%-ID remote structural homolog.
        let anchor: Vec<u8> = (0u8..100).map(|i| i % 20).collect();
        let mut trunc_self = vec![FLAT_MSA_GAP_BYTE; 100];
        trunc_self[..60].copy_from_slice(&anchor[..60]);
        assert!(row_fails_containment_redundancy_gate(
            &trunc_self,
            60,
            &anchor,
            100
        ));

        let mut remote_homolog = vec![FLAT_MSA_GAP_BYTE; 100];
        for i in 0..60 {
            remote_homolog[i] = if i < 20 {
                anchor[i]
            } else {
                (anchor[i] + 7) % 20
            };
        }
        assert!(!row_fails_containment_redundancy_gate(
            &remote_homolog,
            60,
            &anchor,
            100
        ));
    }

    #[test]
    fn test_rm161_nmr_quality_plddt_sentinel_fractional_coverage_and_3di_parity() {
        let cfg = StructuralMsaAugConfig::default();
        let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG"; // 50 aa
        let anchor = residues_from_str(seq);
        let atoms = synthetic_helix_atoms(&anchor);

        // 1. Solution NMR (`is_experimental && quality_q.is_empty()`) MUST be accepted.
        let nmr_ev = Query3dStructureEvidence {
            residues: Cow::Borrowed(&anchor),
            atoms0: Cow::Borrowed(&atoms),
            gap_runs: Cow::Borrowed(&[]),
            quality_q: Cow::Borrowed(&[]),
            is_experimental: true,
            precomputed_3di: Some(Cow::Borrowed(&[State3Di::ALL[0]; 10])), // mismatched length -> safe fallback!
        };
        let proj = validate_and_project_query_3d(&anchor, &nmr_ev, &cfg).expect(
            "Solution NMR empty quality_q and mismatched precomputed_3di fallback must pass",
        );
        assert_eq!(proj.projected_modeled_count, 50);

        // 2. Unannotated predicted (`!is_experimental && quality_q.is_empty()`) MUST fail closed.
        let bad_pred = Query3dStructureEvidence {
            is_experimental: false,
            ..nmr_ev.clone()
        };
        assert!(validate_and_project_query_3d(&anchor, &bad_pred, &cfg).is_none());

        // 3. Malformed non-empty quality_q length mismatch MUST fail closed.
        let bad_q = Query3dStructureEvidence {
            quality_q: Cow::Owned(vec![90u8; 10]),
            ..nmr_ev.clone()
        };
        assert!(validate_and_project_query_3d(&anchor, &bad_q, &cfg).is_none());

        // 4. All-sentinel (`255`) predicted pLDDT or low projected pLDDT (`35`) MUST fail closed.
        let sentinel_pred = Query3dStructureEvidence {
            quality_q: Cow::Owned(vec![255u8; 50]),
            is_experimental: false,
            ..nmr_ev.clone()
        };
        assert!(validate_and_project_query_3d(&anchor, &sentinel_pred, &cfg).is_none());

        let low_plddt = Query3dStructureEvidence {
            quality_q: Cow::Owned(vec![35u8; 50]),
            is_experimental: false,
            ..nmr_ev.clone()
        };
        assert!(validate_and_project_query_3d(&anchor, &low_plddt, &cfg).is_none());

        // 5. Fractional `< 50%` anchor coverage (50-aa template vs 200-aa anchor) MUST fail closed.
        let long_anchor = residues_from_str(&seq.repeat(4));
        assert!(validate_and_project_query_3d(&long_anchor, &nmr_ev, &cfg).is_none());
    }

    #[test]
    fn test_rm161_deep_short_circuit_self_hit_polyala_and_remote_homolog_admission()
    -> anyhow::Result<()> {
        let query_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG"; // 50 aa
        let remote_seq = "LRSVYVTNKKDITFLKTHYTRKMDDRIGMIDIQTPVLTRIGNGTRENMTQ"; // ~36% ID, identical 3D fold!
        let poly_ala_seq = "A".repeat(50);
        let trunc_self_seq = &query_seq[..36]; // 72% cov, 100% ID truncated self-hit!

        let anchor = residues_from_str(query_seq);
        let atoms50 = synthetic_helix_atoms(&anchor);
        let atoms36 = atoms50[..36].to_vec();
        let (_dir, p3d) = build_synthetic_p3d(&[
            SyntheticP3dChain {
                accession: "SELF_FULL",
                seq: query_seq,
                atoms: atoms50.clone(),
                source: StructureSource::WwPdb,
                quality_q: Vec::new(),
            },
            SyntheticP3dChain {
                accession: "SELF_TRUNC",
                seq: trunc_self_seq,
                atoms: atoms36,
                source: StructureSource::WwPdb,
                quality_q: Vec::new(),
            },
            SyntheticP3dChain {
                accession: "POLY_ALA",
                seq: &poly_ala_seq,
                atoms: atoms50.clone(),
                source: StructureSource::WwPdb,
                quality_q: Vec::new(),
            },
            SyntheticP3dChain {
                accession: "REMOTE_FOLD",
                seq: remote_seq,
                atoms: atoms50.clone(),
                source: StructureSource::WwPdb,
                quality_q: Vec::new(),
            },
        ])?;
        let ev = Query3dStructureEvidence {
            residues: Cow::Borrowed(&anchor),
            atoms0: Cow::Borrowed(&atoms50),
            gap_runs: Cow::Borrowed(&[]),
            quality_q: Cow::Borrowed(&[]),
            is_experimental: true,
            precomputed_3di: None,
        };
        let input = StructuralMsaAugInput {
            p3d: &p3d,
            query_3d: Query3dEvidenceSource::Precomputed(ev),
            config: StructuralMsaAugConfig::default(),
        };

        // 1. Deep family (`pre_neff >= 30.0`) and non-finite/negative Neff fail closed immediately.
        for bad_neff in [45.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let res = retrieve_structural_msa_homologs(&anchor, &[], 0, bad_neff, false, &input);
            assert!(matches!(
                res.outcome,
                StructuralAugmentationOutcome::SkippedAlreadyDeep { .. }
            ));
            assert_eq!(res.rows.n_rows, 0);
        }

        // 1b. Malformed truncated `existing_flat_msa` with `existing_n_rows > 0` must never panic.
        let trunc_buf = retrieve_structural_msa_homologs(&anchor, &[0u8; 7], 5, 2.0, false, &input);
        assert_eq!(trunc_buf.rows.n_rows, 1);

        // 2. Tenant-filtered query abstains cleanly.
        let tenant = retrieve_structural_msa_homologs(&anchor, &[], 0, 5.0, true, &input);
        assert_eq!(
            tenant.outcome,
            StructuralAugmentationOutcome::SkippedTenantFiltered
        );

        // 3. Shallow family (`pre_neff = 2.0`): SELF_FULL, SELF_TRUNC, and POLY_ALA are all
        //    rejected; ONLY REMOTE_FOLD survives with TM >= 0.50, lDDT >= 0.40, and mult in [0.20, 0.50].
        let shallow = retrieve_structural_msa_homologs(&anchor, &[], 0, 2.0, false, &input);
        assert_eq!(shallow.rows.n_rows, 1);
        assert!(matches!(
            shallow.outcome,
            StructuralAugmentationOutcome::Augmented {
                added_rows: 1,
                pre_neff,
                post_neff,
                ..
            } if post_neff > pre_neff + 0.19
        ));
        assert!(shallow.rows.tm_scores[0] >= 0.50);
        assert!(shallow.rows.lddts[0] >= 0.40);
        assert!((0.20..=0.50).contains(&shallow.rows.weight_multipliers[0]));
        assert!(shallow.resolved_3d_ca_coords.is_some());

        // 4. When REMOTE_FOLD is already present in `existing_flat_msa`, Phase 3a pre-filters all
        //    candidates out with zero Stage-3 work while still returning `resolved_3d_ca_coords`.
        let remote_bytes: Vec<u8> = residues_from_str(remote_seq)
            .iter()
            .map(|r| r.as_u8())
            .collect();
        let all_redundant =
            retrieve_structural_msa_homologs(&anchor, &remote_bytes, 1, 2.0, false, &input);
        assert_eq!(all_redundant.rows.n_rows, 0);
        assert_eq!(
            all_redundant.outcome,
            StructuralAugmentationOutcome::NoFoldPureHomologsFound
        );
        assert!(all_redundant.resolved_3d_ca_coords.is_some());
        Ok(())
    }

    #[test]
    fn test_structural_msa_aug_post_neff_seeded_and_orphan_parity() -> anyhow::Result<()> {
        let query_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
        let remote_seq = "LRSVYVTNKKDITFLKTHYTRKMDDRIGMIDIQTPVLTRIGNGTRENMTQ";
        let anchor = residues_from_str(query_seq);
        let atoms50 = synthetic_helix_atoms(&anchor);
        let (_dir, p3d) = build_synthetic_p3d(&[SyntheticP3dChain {
            accession: "REMOTE_FOLD",
            seq: remote_seq,
            atoms: atoms50.clone(),
            source: StructureSource::WwPdb,
            quality_q: Vec::new(),
        }])?;
        let ev = Query3dStructureEvidence {
            residues: Cow::Borrowed(&anchor),
            atoms0: Cow::Borrowed(&atoms50),
            gap_runs: Cow::Borrowed(&[]),
            quality_q: Cow::Borrowed(&[]),
            is_experimental: true,
            precomputed_3di: None,
        };
        let input = StructuralMsaAugInput {
            p3d: &p3d,
            query_3d: Query3dEvidenceSource::Precomputed(ev),
            config: StructuralMsaAugConfig::default(),
        };

        let anchor_bytes: Vec<u8> = anchor
            .iter()
            .map(|r| r.as_u8().min(FLAT_MSA_GAP_BYTE))
            .collect();
        let seeded =
            retrieve_structural_msa_homologs(&anchor, &anchor_bytes, 1, 1.0, false, &input);
        let orphan = retrieve_structural_msa_homologs(&anchor, &[], 0, 0.0, false, &input);
        match (seeded.outcome, orphan.outcome) {
            (
                StructuralAugmentationOutcome::Augmented {
                    post_neff: seeded_post,
                    ..
                },
                StructuralAugmentationOutcome::Augmented {
                    post_neff: orphan_post,
                    ..
                },
            ) => {
                let expected = 1.0 + seeded.rows.weight_multipliers[0];
                assert!(
                    (seeded_post - expected).abs() < 1e-5,
                    "seeded post_neff ({seeded_post}) must match exact Ekeberg weighted sum ({expected})"
                );
                assert!(
                    (seeded_post - orphan_post).abs() < 1e-6,
                    "zero-sequence orphan must pin anchor_residues as row 0 ({seeded_post} vs {orphan_post})"
                );
            }
            other => panic!("expected Augmented for seeded & orphan, got {other:?}"),
        }
        Ok(())
    }
}
