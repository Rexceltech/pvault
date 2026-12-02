//! 3D Feature Extraction (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`) & Deterministic `RM-177` 3D Slab
//! Supervision (`SilverSlab3d`) with Strict Chimeric `ExactAccession` Projection & `slab_observed`
//! Parity (`pvault_topo_train::features_3d`).

use crate::crf_labels::Span1Based;
use crate::types::{NO_AFDB_PLDDT_SENTINEL, STRUCT_3D_CHANNELS, SlabSourceKind};
use crate::uniprot_tsv::normalize_accession_stem;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{
    PerResidue3dQuality, compute_experimental_bfactor_z_scores, compute_hse_up_counts,
};
use pvault_3d::membrane_slab::{MembraneSlabClass, MembraneSlabInput, detect_membrane_slab};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::signal_peptide_cleavage_pos;
use pvault_core::types::{
    P3dChainId, PolypeptideSlice, RawRefSeqSegment, RefSegmentTarget, Residue, SecondaryStructure,
    SeqHash64, StructureSource, canonicalize_polymer_gap_runs, polymer_offset_0based_slice,
    polymer_sep_slice,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::format::{CrossTableJoinKey, ResolvedP3dChain};
use pvault_storage::p3d::reader::StructureVaultReader;
use serde::{Deserialize, Serialize};

/// HSE-up normalization denominator (`min(hse_up, 32) / 32.0`).
pub const HSE_UP_NORM_DENOM: f32 = 32.0;

/// Minimum residue identity (`99%`) required for full-length AFDB 3D input features.
const MIN_AFDB_3D_FEATURE_ID_PCT: usize = 99;

/// Minimum aligned residue identity (`90%`) required to accept a `PDB100` / `AFDB` chain for slab projection.
const MIN_SLAB_ALIGN_ID_PCT: usize = 90;

/// Minimum structured observed residues for `SilverSlab3d` admission when modeled coverage `< 50%`.
pub const MIN_SILVER_SLAB_OBSERVED_AA: usize = 100;

/// Calibrated confidence/margin thresholds governing `LabelSourceTier::SilverSlab3d` admission.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlabConfidenceGate {
    /// Minimum winning `slab_energy` (`kcal/mol`) for `AlphaTm` `SilverSlab3d` (`PDB100` or `AFDB`).
    pub min_alpha_slab_energy: f32,
    /// Minimum winning `slab_energy` (`kcal/mol`) for `BetaOmp` `SilverSlab3d`.
    pub min_beta_slab_energy: f32,
    /// Minimum mean AFDB `pLDDT` required when using an `AFDB` chain for `SilverSlab3d`.
    pub min_afdb_slab_mean_plddt: u8,
}

impl Default for SlabConfidenceGate {
    #[inline]
    fn default() -> Self {
        Self {
            min_alpha_slab_energy: 12.0,
            min_beta_slab_energy: 18.0,
            min_afdb_slab_mean_plddt: 70,
        }
    }
}

/// Full-length AFDB 3D input feature block (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
#[derive(Clone, Debug)]
pub struct Afdb3dFeatures {
    /// Flattened `[seq_len * 6]` channels: `[dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col]`.
    pub struct_3d: Vec<f32>,
    /// Per-residue `has_3d_col` flags (`len == seq_len`).
    pub has_3d_col: Vec<bool>,
    /// Mean AFDB pLDDT (`0..=100`).
    pub mean_plddt: u8,
}

/// Projected `RM-177` 3D membrane-slab evaluation on a single commercial-clean `.p3d` chain.
#[derive(Clone, Debug)]
pub struct ProjectedChainSlab {
    pub chain_id: P3dChainId,
    pub source: SlabSourceKind,
    pub class: MembraneSlabClass,
    pub slab_energy: f32,
    pub half_thickness_a: f32,
    pub mean_plddt: Option<u8>,
    /// Target-mapped 1-based canonical spans on the full precursor sequence (`sorted`).
    pub spans: Vec<Span1Based>,
    /// Per-precursor-residue `slab_observed` mask matching `detect_membrane_slab` observability.
    pub slab_observed: Vec<bool>,
    /// Count of precursor positions where `slab_observed[pos0] == true`.
    pub slab_observed_count: usize,
    /// Count of aligned target-accession modeled residues (before `sp_cleavage_end0` masking).
    pub modeled_target_residues: usize,
}

/// Full 3D evaluation bundle for a single precursor protein across `AFDB` and `PDB100`.
#[derive(Clone, Debug, Default)]
pub struct Protein3dEval {
    /// Strict full-length AFDB 3D input features (`None` when unavailable; NEVER from `PDB100`).
    pub afdb_features: Option<Afdb3dFeatures>,
    /// Best verified `PDB100` (`CC0-1.0`) `RM-177` slab evaluation (for audit & `SilverSlab3d`).
    pub pdb_slab: Option<ProjectedChainSlab>,
    /// Best verified `AFDB` (`CC-BY-4.0`) `RM-177` slab evaluation (for audit & `SilverSlab3d`).
    pub afdb_slab: Option<ProjectedChainSlab>,
    /// Diagnostic counter: non-zero if a candidate AFDB chain had `span_start > 0` (always rejected for features).
    pub rejected_truncated_afdb: bool,
}

/// Returns `true` iff `source` is a commercial-clean AFDB source (`CC-BY-4.0`, `INV-TOPO-LICENSE-CLEAN-1`).
#[inline]
#[must_use]
pub const fn is_commercial_afdb(source: StructureSource) -> bool {
    matches!(
        source,
        StructureSource::AfdbSwissProt | StructureSource::AfdbProteome
    )
}

/// Returns `true` iff `source` is commercial-clean experimental `wwPDB` (`CC0-1.0`).
#[inline]
#[must_use]
pub const fn is_commercial_pdb(source: StructureSource) -> bool {
    matches!(source, StructureSource::WwPdb)
}

/// Collects deduplicated candidate `.p3d` chain IDs for `(accession, entry_name, seq_hash64)`.
#[must_use]
pub fn collect_candidate_p3d_chains<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    accession: &str,
    entry_name: &str,
    seq_hash: SeqHash64,
) -> Vec<P3dChainId> {
    let mut out = Vec::new();
    let mut push_unique = |cid: P3dChainId| {
        if !out.contains(&cid) {
            out.push(cid);
        }
    };
    for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
        push_unique(cid);
    }
    if !accession.is_empty() {
        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(accession)) {
            push_unique(cid);
        }
    }
    if !entry_name.is_empty() && entry_name != accession {
        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(entry_name)) {
            push_unique(cid);
        }
    }
    let view = p3d.index_view();
    if view.has_ref_seq_sub_arena() && !accession.is_empty() {
        for raw_cid in view.chain_ids_for_ref_accession(accession) {
            if let Some(cid) = P3dChainId::new(raw_cid) {
                push_unique(cid);
            }
        }
    }
    out
}

/// Collects and ranks commercial-clean `AFDB` candidate `.p3d` chains deterministically by
/// `(mean_plddt DESC, span_len DESC, chain_id ASC)`.
fn rank_afdb_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    candidates: &[P3dChainId],
) -> Vec<(u8, u16, u32, P3dChainId)> {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let mut afdb_cands: Vec<(u8, u16, u32, P3dChainId)> = Vec::new();
    for &cid in candidates {
        let c_idx = cid.get() as usize;
        let Some(entry) = view.chain_entry(cid) else {
            continue;
        };
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        if is_commercial_afdb(src) {
            let mean_p = soa.predicted_mean_plddt_at(c_idx).unwrap_or(0);
            afdb_cands.push((mean_p, entry.span_len, cid.get(), cid));
        }
    }
    afdb_cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    afdb_cands
}

/// Extracts strictly full-length commercial-clean `AFDB` 6-channel 3D input features
/// (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`, NEVER `PDB100`) without running `RM-177` slab detection.
#[must_use]
pub fn extract_best_afdb_3d_features<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    accession: &str,
    entry_name: &str,
    precursor: &[Residue],
    seq_hash: SeqHash64,
) -> Option<Afdb3dFeatures> {
    let candidates = collect_candidate_p3d_chains(p3d, accession, entry_name, seq_hash);
    if candidates.is_empty() {
        return None;
    }
    let afdb_cands = rank_afdb_candidates(p3d, &candidates);
    for &(_, _, _, cid) in afdb_cands.iter().take(4) {
        let Ok(chain) = p3d.load_chain(cid) else {
            continue;
        };
        if !is_commercial_afdb(chain.source) || chain.span.start().as_usize() > 0 {
            continue;
        }
        let Ok(atoms) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if let Some(feats) = extract_strict_full_length_afdb_features(&chain, &atoms, precursor) {
            return Some(feats);
        }
    }
    None
}

/// Evaluates full-length `AFDB` 3D features (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`) and `RM-177` 3D
/// membrane slabs over both `PDB100` and `AFDB` for a single precursor sequence.
#[must_use]
pub fn evaluate_protein_3d<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    accession: &str,
    entry_name: &str,
    precursor: &[Residue],
    seq_hash: SeqHash64,
) -> Protein3dEval {
    let mut eval = Protein3dEval::default();
    let candidates = collect_candidate_p3d_chains(p3d, accession, entry_name, seq_hash);
    if candidates.is_empty() {
        return eval;
    }

    let view = p3d.index_view();
    let soa = view.soa_3d();
    let norm_acc = normalize_accession_stem(accession);
    let afdb_cands = rank_afdb_candidates(p3d, &candidates);

    let mut pdb_cands: Vec<(u16, u16, u8, u32, P3dChainId)> = Vec::new();
    for cid in candidates {
        let c_idx = cid.get() as usize;
        let Some(_entry) = view.chain_entry(cid) else {
            continue;
        };
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        if is_commercial_pdb(src) {
            let eff_len =
                view.effective_target_atom_len(cid, RefSegmentTarget::ExactAccession(&norm_acc));
            if eff_len == 0 {
                continue;
            }
            let res_h = soa.resolution_hundredths_at(c_idx);
            let res_key = if res_h == 0 { u16::MAX } else { res_h };
            let mean_b = soa.mean_plddt_q(c_idx);
            let b_key = if mean_b == 0 { u8::MAX } else { mean_b };
            pdb_cands.push((eff_len, res_key, b_key, cid.get(), cid));
        }
    }

    // Best PDB100: highest target-modeled length, lowest resolution, lowest mean B, lowest chain_id.
    pdb_cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    for &(_, _, _, cid) in afdb_cands.iter().take(4) {
        let Ok(chain) = p3d.load_chain(cid) else {
            continue;
        };
        if !is_commercial_afdb(chain.source) {
            continue;
        }
        let Ok(atoms) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if eval.afdb_features.is_none() {
            if chain.span.start().as_usize() > 0 {
                eval.rejected_truncated_afdb = true;
            } else if let Some(feats) =
                extract_strict_full_length_afdb_features(&chain, &atoms, precursor)
            {
                eval.afdb_features = Some(feats);
            }
        }
        if eval.afdb_slab.is_none()
            && let Some(slab) =
                evaluate_chain_slab(&chain, &atoms, &norm_acc, precursor, SlabSourceKind::Afdb)
        {
            eval.afdb_slab = Some(slab);
        }
        if eval.afdb_features.is_some() && eval.afdb_slab.is_some() {
            break;
        }
    }

    for &(_, _, _, _, cid) in pdb_cands.iter().take(6) {
        let Ok(chain) = p3d.load_chain(cid) else {
            continue;
        };
        if !is_commercial_pdb(chain.source) {
            continue;
        }
        let Ok(atoms) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if let Some(slab) =
            evaluate_chain_slab(&chain, &atoms, &norm_acc, precursor, SlabSourceKind::Pdb100)
        {
            eval.pdb_slab = Some(slab);
            break;
        }
    }

    eval
}

/// Strictly enforces `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`:
/// extracts 6 per-residue 3D input channels ONLY from a full-length, gap-free `AFDB` chain with
/// `span_start == 0`, `atoms.len() == precursor.len()`, and `>= 99%` exact residue identity.
#[must_use]
pub fn extract_strict_full_length_afdb_features(
    chain: &ResolvedP3dChain,
    atoms: &[BackboneResidueAtoms],
    precursor: &[Residue],
) -> Option<Afdb3dFeatures> {
    if !is_commercial_afdb(chain.source) {
        return None;
    }
    let len = precursor.len();
    if len == 0
        || chain.span.start().as_usize() != 0
        || !chain.ensemble.state0.gap_runs.is_empty()
        || chain.residues.len() != len
        || atoms.len() != len
    {
        return None;
    }
    let matches = chain
        .residues
        .iter()
        .zip(precursor.iter())
        .filter(|&(a, b)| a == b)
        .count();
    if matches.saturating_mul(100) < len.saturating_mul(MIN_AFDB_3D_FEATURE_ID_PCT) {
        return None;
    }

    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, None, &[]);
    let hse_up = compute_hse_up_counts(atoms);
    let quality = chain.quality_track();
    let plddt_slice = match quality {
        PerResidue3dQuality::PredictedPlddt(q) if q.len() >= len => Some(q),
        _ => None,
    };

    let mut struct_3d = vec![0.0f32; len * STRUCT_3D_CHANNELS];
    let mut has_3d_col = vec![false; len];
    let mut plddt_sum = 0u64;
    let mut plddt_cnt = 0u64;

    for i in 0..len {
        let ca = atoms[i].ca;
        if !(ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite()) {
            continue;
        }
        let ss = dssp
            .states
            .get(i)
            .copied()
            .unwrap_or(SecondaryStructure::Loop);
        let (h, e, c) = match ss {
            SecondaryStructure::Helix => (1.0f32, 0.0f32, 0.0f32),
            SecondaryStructure::Sheet => (0.0f32, 1.0f32, 0.0f32),
            SecondaryStructure::Loop | SecondaryStructure::Turn => (0.0f32, 0.0f32, 1.0f32),
        };
        let hse_val = f32::from(hse_up.get(i).copied().unwrap_or(0).min(32)) / HSE_UP_NORM_DENOM;
        let raw_plddt = plddt_slice
            .map_or(chain.mean_plddt.unwrap_or(0), |s| s[i])
            .min(100);
        let plddt_norm = f32::from(raw_plddt) / 100.0;
        plddt_sum += u64::from(raw_plddt);
        plddt_cnt += 1;

        let base = i * STRUCT_3D_CHANNELS;
        struct_3d[base] = h;
        struct_3d[base + 1] = e;
        struct_3d[base + 2] = c;
        struct_3d[base + 3] = hse_val;
        struct_3d[base + 4] = plddt_norm;
        struct_3d[base + 5] = 1.0;
        has_3d_col[i] = true;
    }

    let mean_plddt = plddt_sum.checked_div(plddt_cnt).map_or_else(
        || chain.mean_plddt.unwrap_or(NO_AFDB_PLDDT_SENTINEL),
        |avg| u8::try_from(avg).unwrap_or(100),
    );
    Some(Afdb3dFeatures {
        struct_3d,
        has_3d_col,
        mean_plddt,
    })
}

/// Evaluates `pvault-3d::membrane_slab::detect_membrane_slab` on a commercial-clean `.p3d` chain
/// and projects all detected spans and `slab_observed` observability onto the full-length precursor.
#[must_use]
pub fn evaluate_chain_slab(
    chain: &ResolvedP3dChain,
    atoms: &[BackboneResidueAtoms],
    norm_acc: &str,
    precursor: &[Residue],
    source_kind: SlabSourceKind,
) -> Option<ProjectedChainSlab> {
    let n = atoms.len().min(chain.residues.len());
    if n == 0 || precursor.is_empty() {
        return None;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(&chain.ensemble.state0.gap_runs, n);
    let atom_to_precursor =
        build_atom_to_precursor_map(chain, &canon_gaps, n, norm_acc, precursor)?;

    let quality = chain.quality_track();
    let dssp = compute_dssp_secondary_structure_with_gaps(&atoms[..n], None, &canon_gaps);
    let hse_up = compute_hse_up_counts(&atoms[..n]);
    let raw = detect_membrane_slab(&MembraneSlabInput {
        atoms: &atoms[..n],
        residues: &chain.residues[..n],
        gap_runs: &canon_gaps,
        quality,
        dssp_states: Some(&dssp.states),
        hse_up: Some(&hse_up),
    });

    // Compute exact `detect_membrane_slab` structured mask (`is_finite_xyz && is_globular_structured_at`).
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    // Exact Branch A `sp_cleavage_end0` parity with `detect_membrane_slab` on both AFDB and PDB100.
    let sp_cleavage_end0 = if raw.class == MembraneSlabClass::BetaOmp {
        0usize
    } else {
        signal_peptide_cleavage_pos(PolypeptideSlice::full_length(&chain.residues[..n]))
            .map_or(0usize, |p| usize::from(p).min(n))
    };

    let mut slab_observed = vec![false; precursor.len()];
    let mut modeled_target_residues = 0usize;
    for (a_idx, &mapped_opt) in atom_to_precursor.iter().enumerate() {
        let Some((pos0, _seg_id)) = mapped_opt else {
            continue;
        };
        modeled_target_residues += 1;
        let ca = atoms[a_idx].ca;
        let finite = ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite();
        let structured = finite && quality.is_globular_structured_at(exp_z.as_deref(), a_idx);
        if structured && a_idx >= sp_cleavage_end0 {
            slab_observed[pos0] = true;
        }
    }
    let slab_observed_count = slab_observed.iter().filter(|&&v| v).count();

    let spans = project_target_spans_without_seams(&raw.spans, &atom_to_precursor, n);

    // Guard against chimeric soluble fusion partners yielding 0 surviving target-mapped spans.
    let effective_class = if raw.class != MembraneSlabClass::Soluble && spans.is_empty() {
        MembraneSlabClass::Soluble
    } else {
        raw.class
    };

    Some(ProjectedChainSlab {
        chain_id: chain.chain_id,
        source: source_kind,
        class: effective_class,
        slab_energy: if raw.slab_energy.is_finite() {
            raw.slab_energy
        } else {
            0.0
        },
        half_thickness_a: if raw.half_thickness_a.is_finite() {
            raw.half_thickness_a
        } else {
            0.0
        },
        mean_plddt: chain.mean_plddt,
        spans,
        slab_observed,
        slab_observed_count,
        modeled_target_residues,
    })
}

fn project_target_spans_without_seams(
    raw_spans: &[pvault_3d::membrane_slab::MembraneSlabSpan],
    atom_to_precursor: &[Option<(usize, usize)>],
    n: usize,
) -> Vec<Span1Based> {
    let mut spans = Vec::new();
    for sp in raw_spans {
        let a_start = usize::from(sp.start_1based.saturating_sub(1));
        let a_end = usize::from(sp.end_1based).min(n);
        if a_start >= a_end {
            continue;
        }
        let mut min_pos0 = usize::MAX;
        let mut max_pos0 = 0usize;
        let mut seg_id_expected: Option<usize> = None;
        let mut crosses_foreign_or_seam = false;

        for &mapped_opt in &atom_to_precursor[a_start..a_end] {
            let Some((pos0, seg_id)) = mapped_opt else {
                crosses_foreign_or_seam = true;
                break;
            };
            match seg_id_expected {
                None => seg_id_expected = Some(seg_id),
                Some(prev) if prev != seg_id => {
                    crosses_foreign_or_seam = true;
                    break;
                }
                Some(_) => {}
            }
            min_pos0 = min_pos0.min(pos0);
            max_pos0 = max_pos0.max(pos0);
        }
        if crosses_foreign_or_seam || min_pos0 > max_pos0 {
            continue;
        }
        let (Ok(s1), Ok(e1)) = (u16::try_from(min_pos0 + 1), u16::try_from(max_pos0 + 1)) else {
            continue;
        };
        spans.push(Span1Based {
            start_1based: s1,
            end_1based: e1,
        });
    }
    spans.sort_by_key(|s| (s.start_1based, s.end_1based));
    spans
}

/// Maps each 0-based model atom `a_idx in 0..n` to `Option<(precursor_pos0, segment_ordinal)>`,
/// strictly enforcing `RefSegmentTarget::ExactAccession(norm_acc)` on chimeric chains and verifying
/// `>= 90%` aligned residue identity against `precursor`.
fn build_atom_to_precursor_map(
    chain: &ResolvedP3dChain,
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    n: usize,
    norm_acc: &str,
    precursor: &[Residue],
) -> Option<Vec<Option<(usize, usize)>>> {
    let mut map = vec![None; n];
    let mut aligned_cnt = 0usize;
    let mut match_cnt = 0usize;

    if chain.ref_segments.is_empty() {
        let span_start = chain.span.start().as_usize();
        for (a_idx, slot) in map.iter_mut().enumerate() {
            let poly_off = polymer_offset_0based_slice(canon_gaps, a_idx);
            let pos0 = span_start.checked_add(poly_off)?;
            if pos0 >= precursor.len() {
                continue;
            }
            *slot = Some((pos0, 0));
            aligned_cnt += 1;
            if chain.residues[a_idx] == precursor[pos0] {
                match_cnt += 1;
            }
        }
    } else {
        let target_acc = RawRefSeqSegment::encode_ref_accession(norm_acc)?;
        for (seg_ord, seg) in chain.ref_segments.iter().enumerate() {
            if seg.ref_accession != target_acc {
                continue;
            }
            let a_start = usize::from(seg.chain_atom_start).min(n);
            let a_end = usize::from(seg.chain_atom_end).min(n);
            let ref_start0 = usize::from(seg.ref_start_1based.saturating_sub(1));
            for (rel, slot) in map[a_start..a_end].iter_mut().enumerate() {
                let a_idx = a_start + rel;
                let delta = polymer_sep_slice(canon_gaps, a_start, a_idx);
                let Some(pos0) = ref_start0.checked_add(delta) else {
                    continue;
                };
                if pos0 >= precursor.len() {
                    continue;
                }
                *slot = Some((pos0, seg_ord));
                aligned_cnt += 1;
                if chain.residues[a_idx] == precursor[pos0] {
                    match_cnt += 1;
                }
            }
        }
    }

    if aligned_cnt == 0 {
        return None;
    }
    if match_cnt.saturating_mul(100) < aligned_cnt.saturating_mul(MIN_SLAB_ALIGN_ID_PCT) {
        return None;
    }
    Some(map)
}

/// Checks whether a projected `RM-177` slab passes calibrated confidence & modeled-coverage gates
/// for `LabelSourceTier::SilverSlab3d` admission.
#[must_use]
pub fn passes_silver_slab_gate(
    slab: &ProjectedChainSlab,
    seq_len: usize,
    gate: &SlabConfidenceGate,
) -> bool {
    if slab.spans.is_empty() {
        return false;
    }
    let energy_ok = match slab.class {
        MembraneSlabClass::AlphaTm => slab.slab_energy >= gate.min_alpha_slab_energy,
        MembraneSlabClass::BetaOmp => slab.slab_energy >= gate.min_beta_slab_energy,
        MembraneSlabClass::Soluble => false,
    };
    if !energy_ok {
        return false;
    }
    if slab.source == SlabSourceKind::Afdb
        && slab
            .mean_plddt
            .is_none_or(|p| p < gate.min_afdb_slab_mean_plddt)
    {
        return false;
    }
    slab.slab_observed_count.saturating_mul(2) >= seq_len
        || slab.slab_observed_count >= MIN_SILVER_SLAB_OBSERVED_AA
}
