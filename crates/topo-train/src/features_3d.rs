//! 3D Feature Extraction (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`) & Deterministic `RM-177` 3D Slab
//! Supervision (`SilverSlab3d`) with Strict Chimeric `ExactAccession` Projection & `slab_observed`
//! Parity (`pvault_topo_train::features_3d`).

use crate::crf_labels::Span1Based;
use crate::types::{
    NO_AFDB_PLDDT_SENTINEL, STRUCT_3D_CHANNELS_V1, STRUCT_3D_CHANNELS_V2, SlabSourceKind,
};
use crate::uniprot_tsv::normalize_accession_stem;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{
    PerResidue3dQuality, compute_experimental_bfactor_z_scores, compute_hse_up_counts,
};
use pvault_3d::math::dist_sq;
use pvault_3d::membrane_slab::{
    MembraneSlabClass, MembraneSlabInput, MembraneSlabResult, detect_membrane_slab,
};
use pvault_3d::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use pvault_core::biophysics::signal_peptide_cleavage_pos;
use pvault_core::types::{
    P3dChainId, PolymerGapRun, PolypeptideSlice, RawRefSeqSegment, RefSegmentTarget, Residue,
    SecondaryStructure, SeqHash64, State3Di, StructureSource, canonicalize_polymer_gap_runs,
    has_gap_run_at_slice, polymer_offset_0based_slice, polymer_sep_slice,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::format::{CrossTableJoinKey, ResolvedP3dChain};
use pvault_storage::p3d::reader::StructureVaultReader;
use serde::{Deserialize, Serialize};

/// HSE-up normalization denominator (`min(hse_up, 32) / 32.0`).
pub const HSE_UP_NORM_DENOM: f32 = 32.0;

/// Flanking membrane-interface band width (`15.0 Å`) outside `[-h, +h]` used for von Heijne (1986)
/// positive-inside `Arg + Lys` canonicalization of `slab_z_signed_norm` (`ch7`).
pub const POSITIVE_INSIDE_FLANK_BAND_A: f64 = 15.0;

/// Normalized `|z_rel| / h` saturation cap (`2.5`) for `slab_z_abs_norm` (`ch6`).
const SLAB_Z_ABS_CAP_MULT: f64 = 2.5;

/// `RM-177` dimensionless slab orientation score normalization scale (`30.0`) for
/// `slab_alpha_conf` (`ch8`) and `slab_beta_conf` (`ch9`).
const SLAB_SCORE_CONF_SCALE: f64 = 30.0;

/// Minimum structured `DSSP::Sheet` residues required by `RM-177` `detect_beta_omp_slab`.
pub const MIN_BETA_BARREL_SHEET_AA: usize = 48;

/// Minimum traversing β-strands required by `RM-177` `detect_beta_omp_slab`.
const MIN_BETA_BARREL_STRANDS: usize = 7;

/// Minimum residue identity (`99%`) required for full-length AFDB 3D input features.
const MIN_AFDB_3D_FEATURE_ID_PCT: usize = 99;

/// Minimum aligned residue identity (`90%`) required to accept a `PDB100` / `AFDB` chain for slab projection.
const MIN_SLAB_ALIGN_ID_PCT: usize = 90;

/// Minimum structured observed residues for `SilverSlab3d` admission when modeled coverage `< 50%`.
pub const MIN_SILVER_SLAB_OBSERVED_AA: usize = 100;

/// Calibrated confidence/margin thresholds governing `LabelSourceTier::SilverSlab3d` admission.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlabConfidenceGate {
    /// Minimum winning dimensionless `slab_orientation_score` for `AlphaTm` `SilverSlab3d` (`PDB100` or `AFDB`).
    pub min_alpha_slab_score: f32,
    /// Minimum winning dimensionless `slab_orientation_score` for `BetaOmp` `SilverSlab3d`.
    pub min_beta_slab_score: f32,
    /// Minimum mean AFDB `pLDDT` required when using an `AFDB` chain for `SilverSlab3d`.
    pub min_afdb_slab_mean_plddt: u8,
}

impl Default for SlabConfidenceGate {
    #[inline]
    fn default() -> Self {
        Self {
            min_alpha_slab_score: 12.0,
            min_beta_slab_score: 18.0,
            min_afdb_slab_mean_plddt: 70,
        }
    }
}

/// Full-length AFDB 6-channel 3D input feature block (`PVTSHD01` / `PVTSHD03`,
/// `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
#[derive(Clone, Debug)]
pub struct Afdb3dFeatures {
    /// Flattened `[seq_len * 6]` channels: `[dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col]`.
    pub struct_3d: Vec<f32>,
    /// Per-residue `has_3d_col` flags (`len == seq_len`).
    pub has_3d_col: Vec<bool>,
    /// Per-residue `State3Di-v2` structural alphabet from `structures.p3d` (`len == seq_len`;
    /// `State3Di::Unknown` when `has_3d_col[i] == false` or unmodeled).
    pub states_3di: Vec<State3Di>,
    /// Mean AFDB pLDDT (`0..=100`).
    pub mean_plddt: u8,
}

/// Full-length AFDB 10-channel 3D input feature block (`PVTSHD02`, `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`,
/// `INV-TOPO-PVTSHD02-SLAB-CHANNELS-1`).
#[derive(Clone, Debug)]
pub struct Afdb3dFeaturesV2 {
    /// Flattened `[seq_len * 10]` channels:
    /// `[dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col,
    ///   slab_z_abs_norm, slab_z_signed_norm, slab_alpha_conf, slab_beta_conf]`.
    pub struct_3d: Vec<f32>,
    /// Per-residue `has_3d_col` flags (`len == seq_len`).
    pub has_3d_col: Vec<bool>,
    /// Per-residue `State3Di-v2` structural alphabet from `structures.p3d` (`len == seq_len`;
    /// `State3Di::Unknown` when `has_3d_col[i] == false` or unmodeled).
    pub states_3di: Vec<State3Di>,
    /// Mean AFDB pLDDT (`0..=100`).
    pub mean_plddt: u8,
    /// `RM-177` membrane-slab class evaluated on this full-length AFDB chain.
    pub slab_class: MembraneSlabClass,
    /// Canonicalized von Heijne (1986) positive-inside sign (`-1.0` or `+1.0`; `+1.0` on tie/Soluble).
    pub positive_inside_sign: f32,
}

impl Afdb3dFeaturesV2 {
    /// Projects the first 6 non-slab channels (`ch0..6`) plus `states_3di` into a `PVTSHD01` /
    /// `PVTSHD03` [`Afdb3dFeatures`] block.
    #[must_use]
    pub fn to_v1(&self) -> Afdb3dFeatures {
        let len = self.has_3d_col.len();
        let mut v1 = Vec::with_capacity(len * STRUCT_3D_CHANNELS_V1);
        for chunk in self.struct_3d.as_chunks::<STRUCT_3D_CHANNELS_V2>().0 {
            v1.extend_from_slice(&chunk[..STRUCT_3D_CHANNELS_V1]);
        }
        Afdb3dFeatures {
            struct_3d: v1,
            has_3d_col: self.has_3d_col.clone(),
            states_3di: self.states_3di.clone(),
            mean_plddt: self.mean_plddt,
        }
    }
}

/// Projected `RM-177` 3D membrane-slab evaluation on a single commercial-clean `.p3d` chain.
#[derive(Clone, Debug)]
pub struct ProjectedChainSlab {
    pub chain_id: P3dChainId,
    pub source: SlabSourceKind,
    pub class: MembraneSlabClass,
    pub slab_orientation_score: f32,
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
    /// Fraction of modeled residues inside `|z_rel| <= half_thickness_a` assigned `DSSP::Helix`.
    pub in_slab_helix_frac: f32,
    /// Fraction of modeled residues inside `|z_rel| <= half_thickness_a` assigned `DSSP::Sheet`.
    pub in_slab_sheet_frac: f32,
}

/// Full 3D evaluation bundle for a single precursor protein across `AFDB` and `PDB100`.
#[derive(Clone, Debug, Default)]
pub struct Protein3dEval {
    /// Strict full-length AFDB 10-channel 3D input features (`None` when unavailable; NEVER from `PDB100`).
    pub afdb_features: Option<Afdb3dFeaturesV2>,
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

/// Extracts strictly full-length commercial-clean `AFDB` 10-channel `PVTSHD02` 3D input features
/// (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`, `INV-TOPO-PVTSHD02-SLAB-CHANNELS-1`, NEVER `PDB100`),
/// running DSSP, HSE-up, and `RM-177` `detect_membrane_slab` in a single pass.
#[must_use]
pub fn extract_best_afdb_3d_features_v2<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    accession: &str,
    entry_name: &str,
    precursor: &[Residue],
    seq_hash: SeqHash64,
) -> Option<Afdb3dFeaturesV2> {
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
        if !is_full_length_afdb_eligible(&chain, &atoms, precursor) {
            continue;
        }
        let dssp = compute_dssp_secondary_structure_with_gaps(&atoms, None, &[]);
        let hse_up = compute_hse_up_counts(&atoms);
        let sp_cleavage_end0 = pvault_core::biophysics::signal_peptide_cleavage_pos(
            pvault_core::types::PolypeptideSlice::full_length(&chain.residues),
        )
        .map(usize::from);
        let raw_slab = detect_membrane_slab(&MembraneSlabInput {
            atoms: &atoms,
            residues: &chain.residues,
            gap_runs: &[],
            quality: chain.quality_track(),
            dssp_states: Some(&dssp.states),
            hse_up: Some(&hse_up),
            sp_cleavage_end0,
        });
        if let Some(feats) = extract_strict_full_length_afdb_features_v2(&AfdbV2FeatureInputs {
            chain: &chain,
            atoms: &atoms,
            precursor,
            dssp_states: &dssp.states,
            hse_up: &hse_up,
            slab: &raw_slab,
        }) {
            return Some(feats);
        }
    }
    None
}

/// Evaluates full-length `AFDB` 10-channel 3D features (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`,
/// `INV-TOPO-PVTSHD02-SLAB-CHANNELS-1`) and `RM-177` 3D membrane slabs over both `PDB100` and
/// `AFDB` for a single precursor sequence, running DSSP/HSE-up/`detect_membrane_slab` at most once
/// per candidate AFDB chain.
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
    let pdb_cands = rank_pdb_candidates(&view, &soa, &candidates, &norm_acc);

    evaluate_afdb_candidates(p3d, &afdb_cands, &norm_acc, precursor, &mut eval);
    evaluate_pdb_candidates(p3d, &pdb_cands, &norm_acc, precursor, &mut eval);
    eval
}

fn rank_pdb_candidates(
    view: &pvault_storage::p3d::format::P3dPinnedIndexView<'_>,
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    candidates: &[P3dChainId],
    norm_acc: &str,
) -> Vec<(u16, u16, u8, u32, P3dChainId)> {
    let mut pdb_cands: Vec<(u16, u16, u8, u32, P3dChainId)> = Vec::new();
    for &cid in candidates {
        let c_idx = cid.get() as usize;
        if view.chain_entry(cid).is_none() {
            continue;
        }
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        if is_commercial_pdb(src) {
            let eff_len =
                view.effective_target_atom_len(cid, RefSegmentTarget::ExactAccession(norm_acc));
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
    pdb_cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    pdb_cands
}

fn evaluate_afdb_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    afdb_cands: &[(u8, u16, u32, P3dChainId)],
    norm_acc: &str,
    precursor: &[Residue],
    eval: &mut Protein3dEval,
) {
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
        let n = atoms.len().min(chain.residues.len());
        if n == 0 || precursor.is_empty() {
            continue;
        }
        let need_feats = eval.afdb_features.is_none();
        let need_slab = eval.afdb_slab.is_none();
        if need_feats && chain.span.start().as_usize() > 0 {
            eval.rejected_truncated_afdb = true;
        }
        let full_len_ok = need_feats && is_full_length_afdb_eligible(&chain, &atoms, precursor);
        let canon_gaps = canonicalize_polymer_gap_runs(&chain.ensemble.state0.gap_runs, n);
        let atom_to_precursor = if need_slab {
            build_atom_to_precursor_map(&chain, &canon_gaps, n, norm_acc, precursor)
        } else {
            None
        };
        if !full_len_ok && atom_to_precursor.is_none() {
            continue;
        }

        // Single-pass DSSP + HSE-up + RM-177 detect_membrane_slab reused for BOTH v2 3D features
        // and SilverSlab3d supervision.
        let dssp = compute_dssp_secondary_structure_with_gaps(&atoms[..n], None, &canon_gaps);
        let hse_up = compute_hse_up_counts(&atoms[..n]);
        let sp_cleavage_end0 = (chain.span.start().as_usize() == 0)
            .then(|| {
                pvault_core::biophysics::signal_peptide_cleavage_pos(
                    pvault_core::types::PolypeptideSlice::full_length(&chain.residues[..n]),
                )
                .map(usize::from)
            })
            .flatten();
        let raw_slab = detect_membrane_slab(&MembraneSlabInput {
            atoms: &atoms[..n],
            residues: &chain.residues[..n],
            gap_runs: &canon_gaps,
            quality: chain.quality_track(),
            dssp_states: Some(&dssp.states),
            hse_up: Some(&hse_up),
            sp_cleavage_end0,
        });

        if full_len_ok
            && let Some(feats) = extract_strict_full_length_afdb_features_v2(&AfdbV2FeatureInputs {
                chain: &chain,
                atoms: &atoms,
                precursor,
                dssp_states: &dssp.states,
                hse_up: &hse_up,
                slab: &raw_slab,
            })
        {
            eval.afdb_features = Some(feats);
        }
        if let Some(atom_map) = atom_to_precursor {
            eval.afdb_slab = Some(project_evaluated_chain_slab(&ChainSlabProjectionInput {
                chain: &chain,
                atoms: &atoms[..n],
                dssp_states: &dssp.states,
                atom_to_precursor: &atom_map,
                precursor_len: precursor.len(),
                source_kind: SlabSourceKind::Afdb,
                raw_slab: &raw_slab,
            }));
        }
        if eval.afdb_features.is_some() && eval.afdb_slab.is_some() {
            break;
        }
    }
}

fn evaluate_pdb_candidates<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    pdb_cands: &[(u16, u16, u8, u32, P3dChainId)],
    norm_acc: &str,
    precursor: &[Residue],
    eval: &mut Protein3dEval,
) {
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
            evaluate_chain_slab(&chain, &atoms, norm_acc, precursor, SlabSourceKind::Pdb100)
        {
            eval.pdb_slab = Some(slab);
            break;
        }
    }
}

/// Returns `true` iff `chain` satisfies all `INV-TOPO-NO-NTERM-3D-SHORTCUT-1` full-length
/// commercial-clean `AFDB` feature eligibility criteria (`span_start == 0`, zero gaps, exact
/// length match, `>= 99%` exact residue identity).
#[must_use]
pub fn is_full_length_afdb_eligible(
    chain: &ResolvedP3dChain,
    atoms: &[BackboneResidueAtoms],
    precursor: &[Residue],
) -> bool {
    if !is_commercial_afdb(chain.source) {
        return false;
    }
    let len = precursor.len();
    if len == 0
        || chain.span.start().as_usize() != 0
        || !chain.ensemble.state0.gap_runs.is_empty()
        || chain.residues.len() != len
        || atoms.len() != len
    {
        return false;
    }
    let matches = chain
        .residues
        .iter()
        .zip(precursor.iter())
        .filter(|&(a, b)| a == b)
        .count();
    matches.saturating_mul(100) >= len.saturating_mul(MIN_AFDB_3D_FEATURE_ID_PCT)
}

/// Returns `true` iff `slab` represents an active membrane slab with strictly finite positive geometry.
#[inline]
#[must_use]
pub fn is_active_finite_slab(slab: &MembraneSlabResult) -> bool {
    slab.class != MembraneSlabClass::Soluble
        && slab.half_thickness_a.is_finite()
        && slab.half_thickness_a > 0.0
        && slab.z_center_a.is_finite()
        && slab.slab_orientation_score.is_finite()
        && slab.normal.iter().all(|v| v.is_finite())
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes the canonicalized von Heijne (1986) positive-inside membrane orientation sign
/// (`-1.0` or `+1.0`) from flanking `Arg + Lys` asymmetry across `[+h, +h + 15 Å]` vs.
/// `[-h - 15 Å, -h]`.
///
/// The returned sign ensures the more `K+R`-positive face maps to `< 0.0` (Inside) and the less
/// positive face maps to `> 0.0` (Outside), making `signed_sign * z_rel` strictly invariant to
/// normal sign flips (`normal -> -normal`) whenever `pos_kr != neg_kr`. On exact tie or `Soluble`
/// / degenerate slab, deterministically returns `+1.0`.
#[must_use]
pub fn compute_positive_inside_sign(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    slab: &MembraneSlabResult,
) -> f64 {
    if !is_active_finite_slab(slab) {
        return 1.0;
    }
    let h = f64::from(slab.half_thickness_a);
    let outer = h + POSITIVE_INSIDE_FLANK_BAND_A;
    let n = atoms.len().min(residues.len());
    let mut pos_kr = 0usize;
    let mut neg_kr = 0usize;
    for i in 0..n {
        if !matches!(residues[i], Residue::K | Residue::R) {
            continue;
        }
        let ca = atoms[i].ca;
        if !(ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite()) {
            continue;
        }
        let z_rel = dot3_f64(
            [f64::from(ca[0]), f64::from(ca[1]), f64::from(ca[2])],
            slab.normal,
        ) - slab.z_center_a;
        if !z_rel.is_finite() {
            continue;
        }
        if z_rel >= h && z_rel <= outer {
            pos_kr += 1;
        } else if z_rel <= -h && z_rel >= -outer {
            neg_kr += 1;
        }
    }
    if pos_kr > neg_kr { -1.0 } else { 1.0 }
}

/// Cohesive input bundle for single-pass [`extract_strict_full_length_afdb_features_v2`].
#[derive(Copy, Clone, Debug)]
pub struct AfdbV2FeatureInputs<'a> {
    pub chain: &'a ResolvedP3dChain,
    pub atoms: &'a [BackboneResidueAtoms],
    pub precursor: &'a [Residue],
    pub dssp_states: &'a [SecondaryStructure],
    pub hse_up: &'a [u8],
    pub slab: &'a MembraneSlabResult,
}

#[derive(Copy, Clone)]
struct V2SlabProjectionParams {
    active: bool,
    normal: [f64; 3],
    z_center_a: f64,
    half_thickness_a: f64,
    signed_sign: f64,
    ch8_const: f32,
    ch9_const: f32,
    slab_class: MembraneSlabClass,
}

impl V2SlabProjectionParams {
    fn from_slab(
        atoms: &[BackboneResidueAtoms],
        residues: &[Residue],
        slab: &MembraneSlabResult,
    ) -> Self {
        let active = is_active_finite_slab(slab);
        if !active {
            return Self {
                active: false,
                normal: [0.0; 3],
                z_center_a: 0.0,
                half_thickness_a: 1.0,
                signed_sign: 1.0,
                ch8_const: 0.0,
                ch9_const: 0.0,
                slab_class: MembraneSlabClass::Soluble,
            };
        }
        let signed_sign = compute_positive_inside_sign(atoms, residues, slab);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "tanh of non-negative finite score/30.0 lies strictly in [0.0, 1.0], fitting cleanly in f32"
        )]
        let slab_conf =
            (f64::from(slab.slab_orientation_score.max(0.0)) / SLAB_SCORE_CONF_SCALE).tanh() as f32;
        let (ch8_const, ch9_const) = match slab.class {
            MembraneSlabClass::AlphaTm => (slab_conf, 0.0),
            MembraneSlabClass::BetaOmp => (0.0, slab_conf),
            MembraneSlabClass::Soluble => (0.0, 0.0),
        };
        Self {
            active: true,
            normal: slab.normal,
            z_center_a: slab.z_center_a,
            half_thickness_a: f64::from(slab.half_thickness_a),
            signed_sign,
            ch8_const,
            ch9_const,
            slab_class: slab.class,
        }
    }

    #[inline]
    fn project_ca(self, ca: [f32; 3]) -> [f32; 4] {
        if !self.active {
            return [0.0; 4];
        }
        let z_rel = dot3_f64(
            [f64::from(ca[0]), f64::from(ca[1]), f64::from(ca[2])],
            self.normal,
        ) - self.z_center_a;
        if !z_rel.is_finite() {
            return [0.0; 4];
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped slab_z_abs_norm in [0.0, 1.0] fits accurately in f32"
        )]
        let z_abs = ((z_rel.abs() / self.half_thickness_a).clamp(0.0, SLAB_Z_ABS_CAP_MULT)
            / SLAB_Z_ABS_CAP_MULT) as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "tanh output lies strictly in [-1.0, 1.0], fitting accurately in f32"
        )]
        let z_signed = ((self.signed_sign * z_rel) / self.half_thickness_a).tanh() as f32;
        [z_abs, z_signed, self.ch8_const, self.ch9_const]
    }
}

/// Strictly enforces `INV-TOPO-NO-NTERM-3D-SHORTCUT-1` & `INV-TOPO-PVTSHD02-SLAB-CHANNELS-1`:
/// extracts all 10 per-residue 3D input channels (`ch0..5` + `RM-177` slab geometry `ch6..9`)
/// ONLY from a full-length, gap-free commercial-clean `AFDB` chain using precomputed DSSP, HSE-up,
/// and `detect_membrane_slab` outputs.
#[must_use]
pub fn extract_strict_full_length_afdb_features_v2(
    inp: &AfdbV2FeatureInputs<'_>,
) -> Option<Afdb3dFeaturesV2> {
    if !is_full_length_afdb_eligible(inp.chain, inp.atoms, inp.precursor) {
        return None;
    }
    let len = inp.precursor.len();
    let quality = inp.chain.quality_track();
    let plddt_slice = match quality {
        PerResidue3dQuality::PredictedPlddt(q) if q.len() >= len => Some(q),
        _ => None,
    };
    let slab_params = V2SlabProjectionParams::from_slab(inp.atoms, &inp.chain.residues, inp.slab);

    let mut struct_3d = vec![0.0f32; len * STRUCT_3D_CHANNELS_V2];
    let mut has_3d_col = vec![false; len];
    let mut states_3di = vec![State3Di::Unknown; len];
    let mut plddt_sum = 0u64;
    let mut plddt_cnt = 0u64;

    for i in 0..len {
        let ca = inp.atoms[i].ca;
        if !(ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite()) {
            continue;
        }
        let ss = inp
            .dssp_states
            .get(i)
            .copied()
            .unwrap_or(SecondaryStructure::Loop);
        let (dh, de, dc) = match ss {
            SecondaryStructure::Helix => (1.0f32, 0.0f32, 0.0f32),
            SecondaryStructure::Sheet => (0.0f32, 1.0f32, 0.0f32),
            SecondaryStructure::Loop | SecondaryStructure::Turn => (0.0f32, 0.0f32, 1.0f32),
        };
        let hse_val =
            f32::from(inp.hse_up.get(i).copied().unwrap_or(0).min(32)) / HSE_UP_NORM_DENOM;
        let raw_plddt = plddt_slice
            .map_or(inp.chain.mean_plddt.unwrap_or(0), |s| s[i])
            .min(100);
        plddt_sum += u64::from(raw_plddt);
        plddt_cnt += 1;

        let [ch6, ch7, ch8, ch9] = slab_params.project_ca(ca);
        let base = i * STRUCT_3D_CHANNELS_V2;
        struct_3d[base..base + STRUCT_3D_CHANNELS_V2].copy_from_slice(&[
            dh,
            de,
            dc,
            hse_val,
            f32::from(raw_plddt) / 100.0,
            1.0,
            ch6,
            ch7,
            ch8,
            ch9,
        ]);
        has_3d_col[i] = true;
        if let Some(&s3) = inp.chain.states_3di.get(i) {
            states_3di[i] = s3;
        }
    }

    let mean_plddt = plddt_sum.checked_div(plddt_cnt).map_or_else(
        || inp.chain.mean_plddt.unwrap_or(NO_AFDB_PLDDT_SENTINEL),
        |avg| u8::try_from(avg).unwrap_or(100),
    );
    #[expect(
        clippy::cast_possible_truncation,
        reason = "signed_sign is exact -1.0 or +1.0, lossless in f32"
    )]
    let positive_inside_sign = slab_params.signed_sign as f32;
    Some(Afdb3dFeaturesV2 {
        struct_3d,
        has_3d_col,
        states_3di,
        mean_plddt,
        slab_class: slab_params.slab_class,
        positive_inside_sign,
    })
}

/// Strictly enforces `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`:
/// extracts legacy 6 per-residue 3D input channels ONLY from a full-length, gap-free `AFDB` chain
/// with `span_start == 0`, `atoms.len() == precursor.len()`, and `>= 99%` exact residue identity
/// (`PVTSHD01` / `PVTOPO01` v1 backwards-compatible API).
#[must_use]
pub fn extract_strict_full_length_afdb_features(
    chain: &ResolvedP3dChain,
    atoms: &[BackboneResidueAtoms],
    precursor: &[Residue],
) -> Option<Afdb3dFeatures> {
    if !is_full_length_afdb_eligible(chain, atoms, precursor) {
        return None;
    }
    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, None, &[]);
    let hse_up = compute_hse_up_counts(atoms);
    let soluble_slab = MembraneSlabResult::soluble();
    extract_strict_full_length_afdb_features_v2(&AfdbV2FeatureInputs {
        chain,
        atoms,
        precursor,
        dssp_states: &dssp.states,
        hse_up: &hse_up,
        slab: &soluble_slab,
    })
    .map(|v2| v2.to_v1())
}

/// Exact zero-FN Stage C β-barrel geometric prefilter mirroring
/// `pvault_3d::membrane_slab::has_possible_beta_barrel_strands`: returns `true` iff the chain has
/// `>= 48` structured `DSSP::Sheet` residues AND at least `7` polymer-continuous 1-aa-bulge-bridged
/// β-strands (`>= 5 aa`) with 3D AABB diagonal `>= 11.0 Å`.
#[must_use]
pub fn has_possible_beta_barrel_strands_for_atoms(
    atoms: &[BackboneResidueAtoms],
    quality: PerResidue3dQuality<'_>,
    dssp_states: &[SecondaryStructure],
    canon_gaps: &[PolymerGapRun],
) -> bool {
    const MIN_DIAG_SQ: f64 = 11.0 * 11.0 - 0.1;
    let n = atoms.len().min(dssp_states.len());
    if n < MIN_BETA_BARREL_SHEET_AA {
        return false;
    }
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let mut valid_mask = vec![false; n];
    let mut sheet_count = 0usize;
    for i in 0..n {
        let ca = atoms[i].ca;
        if ca[0].is_finite()
            && ca[1].is_finite()
            && ca[2].is_finite()
            && quality.is_globular_structured_at(exp_z.as_deref(), i)
        {
            valid_mask[i] = true;
            if dssp_states[i] == SecondaryStructure::Sheet {
                sheet_count += 1;
            }
        }
    }
    if sheet_count < MIN_BETA_BARREL_SHEET_AA {
        return false;
    }
    let cont_prev: Vec<bool> = (0..n)
        .map(|i| {
            if i == 0 || has_gap_run_at_slice(canon_gaps, i) {
                return false;
            }
            let prev = &atoms[i - 1];
            let curr = &atoms[i];
            prev.c[0].is_finite()
                && prev.c[1].is_finite()
                && prev.c[2].is_finite()
                && curr.n[0].is_finite()
                && curr.n[1].is_finite()
                && curr.n[2].is_finite()
                && dist_sq(prev.c, curr.n) <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX
        })
        .collect();

    let mut long_strands = 0usize;
    let mut i = 0usize;
    while i < n {
        if !valid_mask[i] || dssp_states[i] != SecondaryStructure::Sheet {
            i += 1;
            continue;
        }
        let s0 = i;
        let mut e0 = i + 1;
        i += 1;
        while i < n {
            if valid_mask[i] && dssp_states[i] == SecondaryStructure::Sheet && cont_prev[i] {
                e0 = i + 1;
                i += 1;
            } else if i + 1 < n
                && valid_mask[i]
                && valid_mask[i + 1]
                && dssp_states[i] != SecondaryStructure::Helix
                && dssp_states[i + 1] == SecondaryStructure::Sheet
                && cont_prev[i]
                && cont_prev[i + 1]
            {
                e0 = i + 2;
                i += 2;
            } else {
                break;
            }
        }
        if e0 - s0 < 5 {
            continue;
        }
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for atom in &atoms[s0..e0] {
            for d in 0..3 {
                let v = f64::from(atom.ca[d]);
                bmin[d] = bmin[d].min(v);
                bmax[d] = bmax[d].max(v);
            }
        }
        let dx = bmax[0] - bmin[0];
        let dy = bmax[1] - bmin[1];
        let dz = bmax[2] - bmin[2];
        if dx * dx + dy * dy + dz * dz >= MIN_DIAG_SQ {
            long_strands += 1;
            if long_strands >= MIN_BETA_BARREL_STRANDS {
                return true;
            }
        }
    }
    false
}

/// Minimum dimensionless slab orientation score required for unannotated genome-wide `BetaOmp` mining.
pub const STRICT_UNANNOTATED_BETA_MIN_SLAB_SCORE: f32 = 35.0;
/// Minimum traversing β-strands required for unannotated genome-wide `BetaOmp` mining.
pub const STRICT_UNANNOTATED_BETA_MIN_SPANS: usize = 8;
/// Maximum in-slab (`|z_rel| <= h`) `DSSP::Helix` fraction allowed for unannotated `BetaOmp`
/// mining (rejects soluble αββα PT-barrels like `FolE2`/`MptA`/ABBA prenyltransferases and
/// curved-sheet α+β enzymes like `TruA`/`TruD`/`G6PD` while admitting multi-domain `BamA`/`LptD`
/// whose α-helical POTRA/soluble domains sit outside `|z_rel| > h`).
pub const STRICT_UNANNOTATED_BETA_MAX_IN_SLAB_HELIX: f32 = 0.12;
/// Minimum in-slab (`|z_rel| <= h`) `DSSP::Sheet` fraction required for unannotated `BetaOmp`.
pub const STRICT_UNANNOTATED_BETA_MIN_IN_SLAB_SHEET: f32 = 0.45;

/// Computes `(in_slab_helix_frac, in_slab_sheet_frac)` over finite modeled residues inside the
/// axial lipid slab zone `|dot(ca, normal) - z_center_a| <= half_thickness_a`.
///
/// Fail-closed returns `(1.0, 0.0)` when the slab is `Soluble`, non-finite, or contains zero
/// modeled residues.
#[must_use]
pub fn compute_in_slab_ss_fractions(
    atoms: &[BackboneResidueAtoms],
    dssp_states: &[SecondaryStructure],
    slab: &MembraneSlabResult,
) -> (f32, f32) {
    if !is_active_finite_slab(slab) {
        return (1.0, 0.0);
    }
    let n = atoms.len().min(dssp_states.len());
    let h = f64::from(slab.half_thickness_a);
    let mut total = 0u32;
    let mut helix = 0u32;
    let mut sheet = 0u32;
    for i in 0..n {
        let ca = atoms[i].ca;
        if !(ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite()) {
            continue;
        }
        let z_rel = dot3_f64(
            [f64::from(ca[0]), f64::from(ca[1]), f64::from(ca[2])],
            slab.normal,
        ) - slab.z_center_a;
        if z_rel.is_finite() && z_rel.abs() <= h {
            total += 1;
            match dssp_states[i] {
                SecondaryStructure::Helix => helix += 1,
                SecondaryStructure::Sheet => sheet += 1,
                SecondaryStructure::Loop | SecondaryStructure::Turn => {}
            }
        }
    }
    if total == 0 {
        return (1.0, 0.0);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "residue counts in a single protein chain (<= 65535) fit exactly in f32 mantissa"
    )]
    let denom = total as f32;
    #[expect(
        clippy::cast_precision_loss,
        reason = "residue counts in a single protein chain (<= 65535) fit exactly in f32 mantissa"
    )]
    ((helix as f32) / denom, (sheet as f32) / denom)
}

/// High-specificity biophysical gate for unannotated `BetaOmp` mining (`structures.p3d` direct
/// scan and unannotated bacterial Swiss-Prot rows without OM keywords/CC).
#[inline]
#[must_use]
pub fn passes_strict_unannotated_beta_barrel_gate(proj: &ProjectedChainSlab) -> bool {
    proj.class == MembraneSlabClass::BetaOmp
        && proj.slab_orientation_score.is_finite()
        && proj.slab_orientation_score >= STRICT_UNANNOTATED_BETA_MIN_SLAB_SCORE
        && proj.spans.len() >= STRICT_UNANNOTATED_BETA_MIN_SPANS
        && proj.in_slab_helix_frac <= STRICT_UNANNOTATED_BETA_MAX_IN_SLAB_HELIX
        && proj.in_slab_sheet_frac >= STRICT_UNANNOTATED_BETA_MIN_IN_SLAB_SHEET
}

/// Cohesive input descriptor for projecting a pre-evaluated [`MembraneSlabResult`] onto precursor
/// coordinates without re-running `detect_membrane_slab`.
#[derive(Copy, Clone, Debug)]
pub struct ChainSlabProjectionInput<'a> {
    pub chain: &'a ResolvedP3dChain,
    pub atoms: &'a [BackboneResidueAtoms],
    pub dssp_states: &'a [SecondaryStructure],
    pub atom_to_precursor: &'a [Option<(usize, usize)>],
    pub precursor_len: usize,
    pub source_kind: SlabSourceKind,
    pub raw_slab: &'a MembraneSlabResult,
}

/// Projects a pre-evaluated [`MembraneSlabResult`] onto full-length precursor spans and
/// `slab_observed` observability masks (`ExactAccession` chimeric-safe).
#[must_use]
pub fn project_evaluated_chain_slab(inp: &ChainSlabProjectionInput<'_>) -> ProjectedChainSlab {
    let n = inp.atoms.len().min(inp.chain.residues.len());
    let quality = inp.chain.quality_track();
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let sp_cleavage_end0 = if inp.raw_slab.class == MembraneSlabClass::BetaOmp {
        0usize
    } else {
        signal_peptide_cleavage_pos(PolypeptideSlice::full_length(&inp.chain.residues[..n]))
            .map_or(0usize, |p| usize::from(p).min(n))
    };

    let mut slab_observed = vec![false; inp.precursor_len];
    let mut modeled_target_residues = 0usize;
    for (a_idx, &mapped_opt) in inp.atom_to_precursor.iter().enumerate() {
        let Some((pos0, _seg_id)) = mapped_opt else {
            continue;
        };
        modeled_target_residues += 1;
        let ca = inp.atoms[a_idx].ca;
        let finite = ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite();
        let structured = finite && quality.is_globular_structured_at(exp_z.as_deref(), a_idx);
        if structured && a_idx >= sp_cleavage_end0 {
            slab_observed[pos0] = true;
        }
    }
    let slab_observed_count = slab_observed.iter().filter(|&&v| v).count();
    let spans = project_target_spans_without_seams(&inp.raw_slab.spans, inp.atom_to_precursor, n);

    let effective_class = if inp.raw_slab.class != MembraneSlabClass::Soluble && spans.is_empty() {
        MembraneSlabClass::Soluble
    } else {
        inp.raw_slab.class
    };

    let (in_slab_helix_frac, in_slab_sheet_frac) =
        compute_in_slab_ss_fractions(inp.atoms, inp.dssp_states, inp.raw_slab);

    ProjectedChainSlab {
        chain_id: inp.chain.chain_id,
        source: inp.source_kind,
        class: effective_class,
        slab_orientation_score: if inp.raw_slab.slab_orientation_score.is_finite() {
            inp.raw_slab.slab_orientation_score
        } else {
            0.0
        },
        half_thickness_a: if inp.raw_slab.half_thickness_a.is_finite() {
            inp.raw_slab.half_thickness_a
        } else {
            0.0
        },
        mean_plddt: inp.chain.mean_plddt,
        spans,
        slab_observed,
        slab_observed_count,
        modeled_target_residues,
        in_slab_helix_frac,
        in_slab_sheet_frac,
    }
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
    let sp_cleavage_end0 = (chain.span.start().as_usize() == 0)
        .then(|| {
            pvault_core::biophysics::signal_peptide_cleavage_pos(
                pvault_core::types::PolypeptideSlice::full_length(&chain.residues[..n]),
            )
            .map(usize::from)
        })
        .flatten();
    let raw = detect_membrane_slab(&MembraneSlabInput {
        atoms: &atoms[..n],
        residues: &chain.residues[..n],
        gap_runs: &canon_gaps,
        quality,
        dssp_states: Some(&dssp.states),
        hse_up: Some(&hse_up),
        sp_cleavage_end0,
    });

    Some(project_evaluated_chain_slab(&ChainSlabProjectionInput {
        chain,
        atoms: &atoms[..n],
        dssp_states: &dssp.states,
        atom_to_precursor: &atom_to_precursor,
        precursor_len: precursor.len(),
        source_kind,
        raw_slab: &raw,
    }))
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
pub(crate) fn build_atom_to_precursor_map(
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
    let score_ok = match slab.class {
        MembraneSlabClass::AlphaTm => slab.slab_orientation_score >= gate.min_alpha_slab_score,
        MembraneSlabClass::BetaOmp => slab.slab_orientation_score >= gate.min_beta_slab_score,
        MembraneSlabClass::Soluble => false,
    };
    if !score_ok {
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
