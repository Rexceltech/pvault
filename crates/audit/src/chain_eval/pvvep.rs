//! Single-Pass `PVVEP08` / `PVVEP07` Dual-Tower Protein Landscape Cache, Generic Storage MSA/3D
//! Feature Extraction, and Construct Audit Fitness/Batch/DMS Scorer
//! (`pvault_audit::chain_eval::pvvep`, `INV-VEP-CALIBRATION-UNITS-1`,
//! `INV-VEP-LANDSCAPE-REUSE-1`, `INV-VEP-NO-DUP-SEARCH-1`, `INV-V82-POE-FUSION-1`).

use super::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
use crate::dto::{ConstructAuditQuery, ResolvedParentChain, canonical_f32_bits};
use pvault_3d::PerResidue3dQuality;
use pvault_3d::hse::{
    SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_conserved_surface_patch_onto_reliability,
    overlay_oligomeric_interface_onto_reliability,
};
use pvault_3d::indel_3d::{
    BaseIndel3dAtomGeom, build_base_indel_3d_geom, finalize_indel_3d_atom_sites,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::pvvep::{
    IndelRegisterPolicy, MAX_VEP_SEQ_LEN, Pvvep07DecomposedVariantScore, Pvvep07FusedOutput,
    Pvvep07ProteinInput, Pvvep07Scratch, Pvvep07WeightsView, Pvvep08FusedOutput,
    Pvvep08WeightsView, PvvepAnyWeightsProof, PvvepAnyWeightsView, PvvepModalityRegime,
    PvvepPottsOutput, PvvepProteinInput, PvvepScratch, fuse_pvvep07_towers, fuse_pvvep08_towers,
    infer_pvvep, resolve_pvvep_regime, run_pvvep07_evo_forward, run_pvvep07_struct3d_forward,
    run_pvvep08_evo_forward, run_pvvep08_struct3d_forward, score_indel_edit,
    score_multi_mutant_delta_e, score_pvvep07_indel_edit_span_unified_mdi_with_3d,
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d, score_single_mutant_delta_e,
};
use pvault_core::epistasis::{
    BatchLeaderboardMeta, BatchOutlierKind, BatchRankingMode, BatchVariantStatus,
    ChromophoreTriadCheckMode, CompartmentRedoxRegime, ConstructBatchRankEntry,
    ConstructFitnessSummary, ConstructMutationEvent, DisulfideBreakSite, DisulfideRedoxState,
    DmsSingleMutantEntry, DmsWindowTarget, EffectClassStructuralGuards,
    ExplicitParentEditAlignment, FitnessScope, FitnessSource, HoistedClusterEpistasisTable,
    Indel3dAtomSite, Indel3dContext, MIN_BATCH_CLADE_HOMOLOGY_PCT, MsaFusionContext,
    MutationalEffectClass, MutationalEffectClassInput, ParentAnchoredAxisScores, PottsSolvePolicy,
    PrimaryEditCandidate, PrimaryEditIndelKind, PrimaryEditSubStyle, PrimaryEditTracker,
    Residue3dSiteEntry, ScoredBatchEntrySpec, Site1dFlags, SiteFusionReliability,
    SiteTrackFrameSpan, UnscoredBatchEntrySpec, WindowedDmsReport, build_tm_helix_mask,
    clean_zero_f32, compute_cand_delta_mass_da_with_redox,
    compute_pairwise_indel_consistent_identity,
    count_distinct_broken_intrachain_disulfides_aligned, detect_batch_multi_mutant_mode,
    effective_dms_top_k, finalize_dms_redox_cys_note, finalize_dms_single_mutant_spectrum,
    min_batch_aligned_cols, monoisotopic_mass_da_for_residues,
    parse_labeled_construct_sequence_tolerant, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms, resolve_batch_site_annotation_with_chromophore,
    score_analytical_indel_edit_bits, scored_batch_rank_entry, site_track_offset0_aligned,
    sort_and_rank_batch_entries, strip_non_homologous_terminal_cassette_detailed,
    unscored_batch_rank_entry, validate_batch_construct_seqs, validate_dms_window_span,
};
use pvault_core::types::{
    CentroidCol1, CentroidColSpan1, ClusterId, Construct, ConstructPos1, ConstructSpan1,
    FrameProjection, ModelAtom, PolymerGapRun, Residue, SeqId, canonicalize_polymer_gap_runs,
};
use pvault_query::dms_scoring::vep::VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT;
use pvault_query::dms_scoring::vep_features::{
    MAX_VEP_V4_POOL_ROWS, OwnedAnalyticalIndel3d, OwnedPvvepStruct3d, OwnedVepAnalyticalMsa,
    PrecomputedVepBackboneInput, VepPhyloMsaScratch,
    build_vep_struct_3d_from_precomputed_cluster_3d, extract_aa_agnostic_cofactor_pocket,
    summarize_evo_v5_from_staged_pool, summarize_v1_phylo_msa_from_staged_pool,
};
use pvault_query::reader::PrecomputedPrimarySearchHits;
use pvault_query::reader::epistasis_pool::{
    EpistasisPoolPass2Policy, ExcisedHostSearchPolicy, PooledEpistasisParams, StagedSequencePool,
    stage_pooled_sequence_msa_with_env_vaults,
};
use pvault_query::service::MappedPvvepModel;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{
    AssemblyPartnerFilter, Pv3dAsm2OligomerContext,
    compute_pv3dasm2_oligomer_interface_mask_with_filter,
    resolve_pv3dasm2_oligomer_context_with_filter,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use std::sync::Arc;

/// Hard upper bound on cached [`PvvepProteinLandscape`] entries per chain
/// (`INV-VEP-LANDSCAPE-REUSE-1`).
const MAX_CACHED_LANDSCAPES: usize = 2;

/// Minimum aligned identity (`90.0%`) required for standalone `Pvvep3dOnly` scoring.
const MIN_VEP_3D_ONLY_IDENTITY_PCT: f32 = 90.0;

/// Minimum mature-cargo coverage (`75.0%`) required for standalone `Pvvep3dOnly` scoring.
const MIN_VEP_3D_ONLY_COVERAGE_FRAC: f32 = 0.75;

/// Terminal overhang length (`>= 30 aa`) trimmed symmetrically during explicit-parent glocal
/// `Pvvep3dOnly` sub-slicing.
const GLOCAL_OVERHANG_TRIM_LEN: usize = 30;

/// Minimum aligned overlap (`30 aa`) for restricting a multi-domain parent slice to a single
/// crystallized 3D domain.
const MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS: usize = 30;

/// Minimum batch pairwise identity (`90.0%`) for contextual (non-explicit-parent) batches to stay
/// in `ParentAnchored` mode instead of routing to clade-level `DivergentOrtholog`.
const MIN_CONTEXTUAL_BATCH_PARENT_ID_PCT: f32 = 90.0;

#[inline]
const fn mix_splitmix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

struct Digest128 {
    lo: u64,
    hi: u64,
}

impl Digest128 {
    #[inline]
    const fn new(domain: u64) -> Self {
        Self {
            lo: mix_splitmix64(domain ^ 0x243f_6a88_85a3_08d3),
            hi: mix_splitmix64(domain ^ 0x1319_8a2e_0370_7344),
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.lo = mix_splitmix64(self.lo ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15));
        self.hi = mix_splitmix64(self.hi.rotate_left(17) ^ v.wrapping_mul(0xd6e8_feb8_6659_fd93));
    }

    #[inline]
    fn write_xyz_norm(&mut self, p: [f32; 3]) {
        let a = u64::from(canonical_f32_bits(p[0]));
        let b = u64::from(canonical_f32_bits(p[1]));
        let c = u64::from(canonical_f32_bits(p[2]));
        self.write_u64(a | (b << 32));
        self.write_u64(c);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.write_u64(u64::from_le_bytes(c));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(tail));
        }
    }

    fn write_residues(&mut self, residues: &[Residue]) {
        self.write_u64(residues.len() as u64);
        for &r in residues {
            self.write_u64(u64::from(r.as_u8()));
        }
    }

    #[inline]
    const fn finish(self) -> (u64, u64) {
        (self.lo, self.hi)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct BackboneIdentityKey {
    atom_len: u32,
    gap_run_count: u16,
    _pad: u16,
    hash_lo: u64,
    hash_hi: u64,
}

impl BackboneIdentityKey {
    fn from_atoms_and_gaps(atoms: &[BackboneResidueAtoms], canon_gaps: &[PolymerGapRun]) -> Self {
        let mut h = Digest128::new(0x5645_5035_4242_0001);
        h.write_u64(atoms.len() as u64);
        h.write_u64(canon_gaps.len() as u64);
        for atom in atoms {
            h.write_xyz_norm(atom.n);
            h.write_xyz_norm(atom.ca);
            h.write_xyz_norm(atom.c);
            h.write_xyz_norm(atom.o);
        }
        for run in canon_gaps {
            let packed = (u64::from(run.atom_idx) << 32) | u64::from(run.missing_residues);
            h.write_u64(packed);
        }
        let (hash_lo, hash_hi) = h.finish();
        Self {
            atom_len: u32::try_from(atoms.len()).unwrap_or(u32::MAX),
            gap_run_count: u16::try_from(canon_gaps.len()).unwrap_or(u16::MAX),
            _pad: 0,
            hash_lo,
            hash_hi,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct IndelGeomCacheKey {
    backbone: BackboneIdentityKey,
    seq_hash_lo: u64,
    seq_hash_hi: u64,
}

impl IndelGeomCacheKey {
    fn from_p3d(p3d: &PrecomputedCluster3d) -> Self {
        let canon_gaps = canonicalize_polymer_gap_runs(
            &p3d.resolved_3d.ensemble.state0.gap_runs,
            p3d.atoms0.len(),
        );
        let backbone = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
        let mut h = Digest128::new(0x494e_4445_4c33_0002);
        h.write_residues(p3d.active_3d_residues());
        let (seq_hash_lo, seq_hash_hi) = h.finish();
        Self {
            backbone,
            seq_hash_lo,
            seq_hash_hi,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct AtomReliabilityCacheKey {
    indel: IndelGeomCacheKey,
    cb_hash_lo: u64,
    cb_hash_hi: u64,
    qual_hash_lo: u64,
    qual_hash_hi: u64,
    p3d_chain_id_tag: u64,
}

impl AtomReliabilityCacheKey {
    fn from_p3d(p3d: &PrecomputedCluster3d, has_p3d_reader: bool) -> Self {
        let indel = IndelGeomCacheKey::from_p3d(p3d);
        let mut cb_h = Digest128::new(0x4342_5859_5a00_0003);
        cb_h.write_u64(p3d.atoms0.len() as u64);
        for atom in &p3d.atoms0 {
            cb_h.write_xyz_norm(atom.cb);
        }
        let (cb_hash_lo, cb_hash_hi) = cb_h.finish();

        let mut q_h = Digest128::new(0x5155_414c_5452_0004);
        match p3d.quality_track() {
            PerResidue3dQuality::Unannotated => q_h.write_u64(0),
            PerResidue3dQuality::PredictedPlddt(qs) => {
                q_h.write_u64(1);
                q_h.write_bytes(qs);
            }
            PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
                q_h.write_u64(2);
                q_h.write_bytes(qs);
            }
        }
        let (qual_hash_lo, qual_hash_hi) = q_h.finish();
        let p3d_chain_id_tag = if has_p3d_reader {
            p3d.p3d_chain_id().map_or(0, |cid| u64::from(cid.get()) + 1)
        } else {
            0
        };
        Self {
            indel,
            cb_hash_lo,
            cb_hash_hi,
            qual_hash_lo,
            qual_hash_hi,
            p3d_chain_id_tag,
        }
    }
}

#[inline]
fn write_f32_pair(h: &mut Digest128, a: f32, b: f32) {
    h.write_u64(u64::from(canonical_f32_bits(a)) | (u64::from(canonical_f32_bits(b)) << 32));
}

#[inline]
fn write_indel_reg_policy(h: &mut Digest128, policy: IndelRegisterPolicy) {
    match policy {
        IndelRegisterPolicy::BoltzmannMarginalized { half_window, beta } => {
            h.write_u64(u64::from(half_window));
            let beta_bits = if beta == 0.0_f64 {
                0_u64
            } else if beta.is_nan() {
                f64::NAN.to_bits()
            } else {
                beta.to_bits()
            };
            h.write_u64(beta_bits);
        }
    }
}

/// Content-addressed zero-allocation 128-bit identity hash over a validated [`PvvepAnyWeightsProof`]
/// (variant discriminant, `payload_sha256`, flags, and all fusion/indel/calibration hyperparameters)
/// so distinct models (`C1` vs `C2`, re-calibrated temperatures, or atomically replaced checkpoints)
/// never collide in [`ChainVepCache`].
fn hash_vep_model_proof(proof: &PvvepAnyWeightsProof) -> (u64, u64) {
    let mut h = Digest128::new(0x5056_5645_504D_0008);
    h.write_bytes(&proof.payload_sha256());
    match *proof {
        PvvepAnyWeightsProof::V1(p) => {
            let cfg = p.config();
            h.write_u64(1);
            h.write_u64(cfg.num_members as u64);
            h.write_u64(cfg.hidden_dim as u64);
            h.write_u64(cfg.num_layers as u64);
            h.write_u64(cfg.k_neighbors as u64);
            h.write_u64(cfg.max_rel_pos as u64);
            h.write_u64(cfg.num_rbf as u64);
            write_f32_pair(&mut h, cfg.ln_eps, cfg.rbf_d_min);
            write_f32_pair(&mut h, cfg.rbf_d_max, 0.0_f32);
        }
        PvvepAnyWeightsProof::V7(p) => {
            let cfg = p.config();
            let f = cfg.fusion;
            h.write_u64(7);
            h.write_u64(u64::from(cfg.flags.bits()));
            write_f32_pair(&mut h, f.fusion_weight, f.neff_ramp_k);
            write_f32_pair(&mut h, f.rms_eps, f.rms_min_scale);
            write_f32_pair(&mut h, f.fusion_cons_lambda, f.boltz_wt_gamma0);
            write_indel_reg_policy(&mut h, f.indel_reg_policy);
            write_f32_pair(&mut h, f.fusion_gemme_alpha_max, f.fusion_gemme_neff_mid);
            write_f32_pair(&mut h, f.fusion_gemme_gap_power, f.fusion_phys_ddg_alpha);
            write_f32_pair(&mut h, f.fusion_msa_ic_floor, f.fusion_afdb_pack_k);
            write_f32_pair(&mut h, f.fusion_indel_phys3d_alpha, f.s3d_potts_temp);
            write_f32_pair(&mut h, f.evo_potts_temp, 0.0_f32);
        }
        PvvepAnyWeightsProof::V8(p) => {
            let cfg = p.config();
            let f = cfg.fusion;
            h.write_u64(8);
            h.write_u64(u64::from(cfg.flags.bits()));
            h.write_u64(
                u64::from(f.fusion_mode.as_u8()) | (u64::from(f.indel_phys_mode.as_u8()) << 8),
            );
            write_indel_reg_policy(&mut h, f.indel_reg_policy);
            write_f32_pair(&mut h, f.rms_eps, f.rms_min_scale);
            write_f32_pair(&mut h, f.fusion_indel_phys3d_alpha, f.s3d_potts_temp);
            write_f32_pair(&mut h, f.evo_potts_temp, 0.0_f32);
        }
    }
    h.finish()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct LandscapeCacheKey {
    ref_len: u32,
    ref_hash_lo: u64,
    ref_hash_hi: u64,
    p3d_key: Option<AtomReliabilityCacheKey>,
    cluster_id_tag: u64,
    allow_msa: bool,
    allow_3d: bool,
    model_hash_lo: u64,
    model_hash_hi: u64,
}

impl LandscapeCacheKey {
    fn build(
        ref_residues: &[Residue],
        p3d_opt: Option<&PrecomputedCluster3d>,
        has_p3d_reader: bool,
        cluster_id: Option<ClusterId>,
        allow_msa: bool,
        allow_3d: bool,
        model_proof: &PvvepAnyWeightsProof,
    ) -> Self {
        let mut h = Digest128::new(0x5056_5645_5035_0007);
        h.write_residues(ref_residues);
        let (ref_hash_lo, ref_hash_hi) = h.finish();
        let (model_hash_lo, model_hash_hi) = hash_vep_model_proof(model_proof);
        Self {
            ref_len: u32::try_from(ref_residues.len()).unwrap_or(u32::MAX),
            ref_hash_lo,
            ref_hash_hi,
            p3d_key: p3d_opt.map(|p| AtomReliabilityCacheKey::from_p3d(p, has_p3d_reader)),
            cluster_id_tag: cluster_id.map_or(0, |c| u64::from(c.get()) + 1),
            allow_msa,
            allow_3d,
            model_hash_lo,
            model_hash_hi,
        }
    }
}

/// Closed neural output carrier unifying `PVVEP08` (`v8.2 PoE-F1`), `PVVEP07` dual-tower, and
/// legacy `PVVEP01` Potts landscapes.
enum LandscapeNeuralOutput {
    V8(Box<Pvvep08FusedOutput>),
    V7(Box<Pvvep07FusedOutput>),
    V1 {
        potts: Box<PvvepPottsOutput>,
        single_de: Vec<[f32; 20]>,
        has_evo: bool,
        has_3d: bool,
    },
}

/// Reusable single-pass neural `PVVEP08` / `PVVEP07` (or legacy `PVVEP01`) mutational landscape for
/// one parent protein (`INV-VEP-LANDSCAPE-REUSE-1`, `INV-VEP-CALIBRATION-UNITS-1`).
pub(crate) struct PvvepProteinLandscape {
    pub(crate) ref_residues: Vec<Residue>,
    wt_aa: Vec<u8>,
    wt_ascii: Vec<u8>,
    neural: LandscapeNeuralOutput,
    pub(crate) ref_to_atom: Vec<Option<usize>>,
    pub(crate) struct3d_col_covered: Vec<bool>,
    pub(crate) msa_col_covered: Vec<bool>,
    pub(crate) analytical_msa: Option<OwnedVepAnalyticalMsa>,
    pub(crate) analytical_3d: Option<OwnedAnalyticalIndel3d>,
    pub(crate) cofactor_blind_atom_mask: Vec<bool>,
    pub(crate) template_mismatch_atom_mask: Vec<bool>,
    pub(crate) fitness_source: FitnessSource,
    pub(crate) vep_model_label: String,
    pub(crate) neff: f32,
}

/// Safety-adjusted substitution scoring result produced from a [`PvvepProteinLandscape`].
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct LandscapeSubScore {
    pub(crate) delta_e_indep: f32,
    pub(crate) delta_e_epistatic: f32,
    pub(crate) delta_e_total: f32,
    pub(crate) evo_indep_bits: Option<f32>,
    pub(crate) evo_total_bits: Option<f32>,
    pub(crate) struct3d_delta_e: Option<f32>,
    pub(crate) has_template_mismatch_abstained: bool,
}

impl PvvepProteinLandscape {
    #[inline]
    #[must_use]
    pub(crate) fn seq_len(&self) -> usize {
        self.ref_residues.len()
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_evo(&self) -> bool {
        matches!(
            self.fitness_source,
            FitnessSource::PvvepDual3dEvo | FitnessSource::PvvepEvoOnly
        )
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_3d(&self) -> bool {
        matches!(
            self.fitness_source,
            FitnessSource::PvvepDual3dEvo | FitnessSource::Pvvep3dOnly
        )
    }

    #[inline]
    #[must_use]
    fn is_site_template_mismatch(&self, pos0: usize) -> bool {
        self.ref_to_atom
            .get(pos0)
            .copied()
            .flatten()
            .is_some_and(|a| {
                self.template_mismatch_atom_mask
                    .get(a)
                    .copied()
                    .unwrap_or(false)
            })
    }

    #[inline]
    #[must_use]
    fn is_site_cofactor_blind(&self, pos0: usize) -> bool {
        self.ref_to_atom
            .get(pos0)
            .copied()
            .flatten()
            .is_some_and(|a| {
                self.cofactor_blind_atom_mask
                    .get(a)
                    .copied()
                    .unwrap_or(false)
            })
    }

    #[inline]
    #[must_use]
    fn is_site_unmodeled_3d(&self, pos0: usize) -> bool {
        self.has_3d() && !self.is_site_covered_by_3d(pos0)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_site_covered_by_msa(&self, pos0: usize) -> bool {
        self.has_evo() && self.msa_col_covered.get(pos0).copied().unwrap_or(false)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_site_covered_by_3d(&self, pos0: usize) -> bool {
        self.has_3d()
            && self.ref_to_atom.get(pos0).copied().flatten().is_some()
            && self.struct3d_col_covered.get(pos0).copied().unwrap_or(true)
    }

    #[inline]
    fn f64_to_clean_f32(v: f64) -> f32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "finite VEP log-odds scores in bits/nats fit in f32 without overflow"
        )]
        let narrow = v as f32;
        clean_zero_f32(narrow)
    }

    fn eval_raw_substitution_score(
        &self,
        mutations: &[(usize, u8)],
        covered_msa_count: usize,
        covered_3d_count: usize,
    ) -> Pvvep07DecomposedVariantScore {
        match &self.neural {
            LandscapeNeuralOutput::V8(fused) => fused.score_substitutions_decomposed_with_masks(
                &self.wt_aa,
                mutations,
                self.has_3d()
                    .then_some(self.struct3d_col_covered.as_slice()),
                self.has_evo().then_some(self.msa_col_covered.as_slice()),
            ),
            LandscapeNeuralOutput::V7(fused) => fused.score_substitutions_decomposed_with_masks(
                &self.wt_aa,
                mutations,
                self.has_3d()
                    .then_some(self.struct3d_col_covered.as_slice()),
                self.has_evo().then_some(self.msa_col_covered.as_slice()),
            ),
            LandscapeNeuralOutput::V1 {
                potts,
                single_de,
                has_evo,
                has_3d,
            } => {
                let covered_muts: Vec<(usize, u8)> = mutations
                    .iter()
                    .copied()
                    .filter(|&(p, _)| {
                        self.is_site_covered_by_msa(p) || self.is_site_covered_by_3d(p)
                    })
                    .collect();
                if covered_muts.is_empty() {
                    return Pvvep07DecomposedVariantScore::default();
                }
                let indep_nats: f64 = covered_muts
                    .iter()
                    .map(|&(p, a)| f64::from(single_de[p][usize::from(a)]))
                    .sum();
                let total_nats = if covered_muts.len() == 1 {
                    indep_nats
                } else {
                    score_multi_mutant_delta_e(potts, &self.wt_aa, single_de, &covered_muts)
                };
                let epi_nats = total_nats - indep_nats;
                let indep_bits = indep_nats * core::f64::consts::LOG2_E;
                let epi_bits = epi_nats * core::f64::consts::LOG2_E;
                let emit_evo = *has_evo && !*has_3d && covered_msa_count > 0;
                Pvvep07DecomposedVariantScore {
                    delta_e_indep_bits: indep_bits,
                    delta_e_epistatic_bits: epi_bits,
                    delta_e_total_bits: indep_bits + epi_bits,
                    evo_indep_bits: emit_evo.then_some(indep_bits),
                    evo_total_bits: emit_evo.then_some(indep_bits + epi_bits),
                    struct3d_total_nats: (*has_3d && covered_3d_count > 0).then_some(total_nats),
                }
            }
        }
    }

    /// Returns `true` iff single-site substitution scoring at `pos0` has at least one unmasked
    /// authoritative modality (`MSA` or unmismatched `3D`), staying in `1:1` lockstep with
    /// [`Self::score_substitutions`].
    #[inline]
    #[must_use]
    pub(crate) fn can_score_site(&self, pos0: usize) -> bool {
        if self.is_site_template_mismatch(pos0) {
            self.has_evo()
                && self.is_site_covered_by_msa(pos0)
                && !matches!(self.neural, LandscapeNeuralOutput::V1 { has_3d: true, .. })
        } else {
            self.is_site_covered_by_msa(pos0) || self.is_site_covered_by_3d(pos0)
        }
    }

    /// Evaluates single- or uncapped multi-mutant substitutions with exact wire-unit calibration
    /// and cofactor-blind / template-mismatch safety masks (`INV-VEP-CALIBRATION-UNITS-1`).
    #[must_use]
    pub(crate) fn score_substitutions(
        &self,
        mutations: &[(usize, u8)],
    ) -> Option<LandscapeSubScore> {
        if mutations.is_empty() {
            return Some(LandscapeSubScore {
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_total: 0.0,
                evo_indep_bits: self.has_evo().then_some(0.0),
                evo_total_bits: self.has_evo().then_some(0.0),
                struct3d_delta_e: self.has_3d().then_some(0.0),
                has_template_mismatch_abstained: false,
            });
        }

        let mut any_template_mismatch = false;
        let mut any_cofactor_blind = false;
        let mut unmodeled_3d_count = 0usize;
        let mut covered_msa_count = 0usize;
        let mut covered_3d_count = 0usize;
        for &(pos, alt) in mutations {
            if pos >= self.wt_aa.len() || alt >= 20 || self.wt_aa[pos] >= 20 {
                return None;
            }
            any_template_mismatch |= self.is_site_template_mismatch(pos);
            any_cofactor_blind |= self.is_site_cofactor_blind(pos);
            if self.is_site_unmodeled_3d(pos) {
                unmodeled_3d_count += 1;
            }
            if self.is_site_covered_by_msa(pos) {
                covered_msa_count += 1;
            }
            if self.is_site_covered_by_3d(pos) {
                covered_3d_count += 1;
            }
        }
        // Epistemic abstention: never fabricate neural scores when zero mutated sites are covered
        // by either MSA homologs or 3D structure coordinates (`INV-SCI-EXTERNAL-ORACLE-1`).
        if covered_msa_count == 0 && covered_3d_count == 0 {
            return None;
        }

        let raw = self.eval_raw_substitution_score(mutations, covered_msa_count, covered_3d_count);
        if !raw.delta_e_total_bits.is_finite() {
            return None;
        }

        if any_template_mismatch {
            if !self.has_evo() || covered_msa_count == 0 {
                return None;
            }
            let (Some(evo_indep), Some(evo_tot)) = (raw.evo_indep_bits, raw.evo_total_bits) else {
                return None;
            };
            if !evo_indep.is_finite() || !evo_tot.is_finite() {
                return None;
            }
            return Some(LandscapeSubScore {
                delta_e_indep: Self::f64_to_clean_f32(evo_indep),
                delta_e_epistatic: Self::f64_to_clean_f32(evo_tot - evo_indep),
                delta_e_total: Self::f64_to_clean_f32(evo_tot),
                evo_indep_bits: Some(Self::f64_to_clean_f32(evo_indep)),
                evo_total_bits: Some(Self::f64_to_clean_f32(evo_tot)),
                struct3d_delta_e: None,
                has_template_mismatch_abstained: true,
            });
        }

        let all_sites_unmodeled_3d = self.has_3d() && unmodeled_3d_count == mutations.len();
        let mut struct3d_nats = if all_sites_unmodeled_3d {
            None
        } else {
            raw.struct3d_total_nats
                .filter(|v| v.is_finite())
                .map(Self::f64_to_clean_f32)
        };
        let mut delta_e_indep = Self::f64_to_clean_f32(raw.delta_e_indep_bits);
        let mut delta_e_epistatic = Self::f64_to_clean_f32(raw.delta_e_epistatic_bits);
        let mut delta_e_total = Self::f64_to_clean_f32(raw.delta_e_total_bits);
        let has_active_evo =
            self.has_evo() && covered_msa_count > 0 && raw.evo_total_bits.is_some();
        if any_cofactor_blind {
            Self::clamp_cofactor_blind_scores(
                has_active_evo,
                &raw,
                &mut struct3d_nats,
                &mut delta_e_indep,
                &mut delta_e_epistatic,
                &mut delta_e_total,
            );
        }

        Some(LandscapeSubScore {
            delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            evo_indep_bits: raw
                .evo_indep_bits
                .filter(|v| v.is_finite())
                .map(Self::f64_to_clean_f32),
            evo_total_bits: raw
                .evo_total_bits
                .filter(|v| v.is_finite())
                .map(Self::f64_to_clean_f32),
            struct3d_delta_e: struct3d_nats,
            has_template_mismatch_abstained: false,
        })
    }

    fn clamp_cofactor_blind_scores(
        has_evo: bool,
        raw: &Pvvep07DecomposedVariantScore,
        struct3d_nats: &mut Option<f32>,
        delta_e_indep: &mut f32,
        delta_e_epistatic: &mut f32,
        delta_e_total: &mut f32,
    ) {
        if let Some(s3) = struct3d_nats.as_mut()
            && *s3 > 0.0
        {
            *s3 = 0.0;
        }
        if !has_evo && *delta_e_total > 0.0 {
            *delta_e_total = 0.0;
            *delta_e_indep = delta_e_indep.min(0.0);
            *delta_e_epistatic = 0.0;
        } else if let (Some(evo_indep), Some(evo_tot)) = (raw.evo_indep_bits, raw.evo_total_bits)
            && f64::from(*delta_e_total) > evo_tot
        {
            *delta_e_indep = Self::f64_to_clean_f32(evo_indep);
            *delta_e_epistatic = Self::f64_to_clean_f32(evo_tot - evo_indep);
            *delta_e_total = Self::f64_to_clean_f32(evo_tot);
        }
    }

    /// Evaluates an arbitrary in-frame deletion, insertion, truncation, or mixed indel via
    /// `PVVEP07` `UnifiedMdi` (or legacy `PVVEP01` default hybrid path) in canonical wire
    /// bits (`INV-VEP-CALIBRATION-UNITS-1`, `INV-W26-SINGLE-PVVEP07-INDEL-ENGINE-2`).
    #[must_use]
    pub(crate) fn score_indel_bits(&self, query_residues: &[Residue]) -> Option<f32> {
        self.score_indel_bits_with_span(query_residues, None)
    }

    /// Evaluates a single contiguous indel edit `(del_start..del_end, ins_residues)` in 0-based
    /// cargo coordinates in canonical wire bits (`INV-VEP-CALIBRATION-UNITS-1`,
    /// `INV-V60-UNIFIED-SCALE-1`, `INV-V60-AUDIT-INDEL-4`, `INV-W26-SINGLE-PVVEP07-INDEL-ENGINE-2`).
    ///
    /// `PVVEP08` and `PVVEP07` unconditionally execute `UnifiedMdi` (zero bolt-on analytical bits);
    /// legacy `PVVEP01` retains its single default hybrid path.
    #[must_use]
    pub(crate) fn score_indel_span_bits(
        &self,
        del_start: usize,
        del_end: usize,
        ins_residues: &[Residue],
    ) -> Option<f32> {
        let ds0 = del_start.min(self.wt_ascii.len());
        let de0 = del_end.max(ds0).min(self.wt_ascii.len());
        let del_len = de0.saturating_sub(ds0);
        let ins_len = ins_residues.len();
        if del_len == 0 && ins_len == 0 {
            return Some(0.0);
        }
        let ins_ascii: Vec<u8> = ins_residues.iter().map(|r| r.to_char() as u8).collect();
        let total_bits = match &self.neural {
            LandscapeNeuralOutput::V8(fused) => {
                let bundle = self
                    .analytical_3d
                    .as_ref()
                    .map(OwnedAnalyticalIndel3d::as_bundle);
                let score_nats = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
                    fused,
                    &self.wt_aa,
                    (ds0, de0),
                    &ins_ascii,
                    bundle.as_ref().map(|b| (self.ref_residues.as_slice(), b)),
                );
                if !score_nats.is_finite() {
                    return None;
                }
                score_nats * core::f64::consts::LOG2_E
            }
            LandscapeNeuralOutput::V7(fused) => {
                let bundle = self
                    .analytical_3d
                    .as_ref()
                    .map(OwnedAnalyticalIndel3d::as_bundle);
                let score_z = score_pvvep07_indel_edit_span_unified_mdi_with_3d(
                    fused,
                    &self.wt_aa,
                    (ds0, de0),
                    &ins_ascii,
                    bundle.as_ref().map(|b| (self.ref_residues.as_slice(), b)),
                );
                if !score_z.is_finite() {
                    return None;
                }
                score_z * fused.scale_bits()
            }
            LandscapeNeuralOutput::V1 {
                potts, single_de, ..
            } => {
                let mut mut_ascii = Vec::with_capacity(self.wt_ascii.len() - del_len + ins_len);
                mut_ascii.extend_from_slice(&self.wt_ascii[..ds0]);
                mut_ascii.extend_from_slice(&ins_ascii);
                mut_ascii.extend_from_slice(&self.wt_ascii[de0..]);
                let score_potts_nats =
                    score_indel_edit(potts, &self.wt_aa, single_de, &self.wt_ascii, &mut_ascii);
                if !score_potts_nats.is_finite() {
                    return None;
                }
                let analytical_bits = if del_len == ins_len {
                    0.0_f64
                } else {
                    let (msa_profiles, r_msa) = match self.analytical_msa.as_ref() {
                        Some(a) => (
                            Some((a.profiles.as_slice(), a.cov_start, a.cov_end)),
                            a.r_msa,
                        ),
                        None => (None, 0.0),
                    };
                    let bundle = self
                        .analytical_3d
                        .as_ref()
                        .map(OwnedAnalyticalIndel3d::as_bundle);
                    score_analytical_indel_edit_bits(
                        &self.ref_residues,
                        (ds0, de0),
                        ins_residues,
                        msa_profiles,
                        r_msa,
                        bundle.as_ref(),
                    )
                };
                score_potts_nats * core::f64::consts::LOG2_E
                    + VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT * analytical_bits
            }
        };
        total_bits
            .is_finite()
            .then(|| Self::f64_to_clean_f32(total_bits))
    }

    /// Evaluates an indel edit with an optional explicit 0-based `(del_start, del_end, ins_end)`
    /// span in cargo coordinates, preserving exact flank-homologous deletion spans without
    /// prefix/suffix byte re-alignment (`Bug 1.6`, `INV-MUTATION-SPEC-SSOT-3`).
    #[must_use]
    pub(crate) fn score_indel_bits_with_span(
        &self,
        query_residues: &[Residue],
        explicit_span: Option<(usize, usize, usize)>,
    ) -> Option<f32> {
        if query_residues.is_empty() {
            return None;
        }
        if explicit_span.is_none() && query_residues == self.ref_residues.as_slice() {
            return Some(0.0);
        }
        let mut_ascii: Vec<u8> = query_residues.iter().map(|r| r.to_char() as u8).collect();
        let (del_start, del_end, ins_end) = explicit_span.map_or_else(
            || find_indel_edit_span_bytes(&self.wt_ascii, &mut_ascii),
            |(ds, de, ie)| {
                let ds0 = ds.min(self.wt_ascii.len());
                let de0 = de.max(ds0).min(self.wt_ascii.len());
                let ie0 = ie.max(ds0).min(mut_ascii.len());
                (ds0, de0, ie0)
            },
        );
        let ins_slice = &query_residues[del_start..ins_end.min(query_residues.len())];
        self.score_indel_span_bits(del_start, del_end, ins_slice)
    }
}

/// Generic `S: VaultStorage` MSA staging context passed into [`ChainVepCache::get_or_build_landscape`]
/// so `AuditSvc<S>` never depends on `LocalMmapStorage` or `DmsVaultBundle`
/// (`INV-VEP-NO-DUP-SEARCH-1`).
pub(crate) struct PvvepMsaStageCtx<'a, S: VaultStorage> {
    pub(crate) reader: &'a VaultReader<S>,
    pub(crate) env_vaults: &'a [Arc<VaultReader<S>>],
    pub(crate) primary_cluster_id: Option<ClusterId>,
    pub(crate) filtered_seqs: Option<std::borrow::Cow<'a, roaring::RoaringBitmap>>,
    pub(crate) pinned_seq_id: Option<SeqId>,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) precomputed_primary_hits: Option<PrecomputedPrimarySearchHits<'a>>,
}

impl<'a, S: VaultStorage> PvvepMsaStageCtx<'a, S> {
    /// Intersects optional user `WHERE` `candidate_seqs` with the service's tenant/tier
    /// `universe_mask()` with zero cloning in the common single-mask or unmasked cases.
    #[inline]
    #[must_use]
    pub(crate) fn intersect_filtered_seqs(
        candidate_seqs: Option<&'a roaring::RoaringBitmap>,
        universe_mask: Option<&'a roaring::RoaringBitmap>,
    ) -> Option<std::borrow::Cow<'a, roaring::RoaringBitmap>> {
        match (candidate_seqs, universe_mask) {
            (Some(f), Some(u)) => Some(std::borrow::Cow::Owned(f & u)),
            (Some(f), None) => Some(std::borrow::Cow::Borrowed(f)),
            (None, Some(u)) => Some(std::borrow::Cow::Borrowed(u)),
            (None, None) => None,
        }
    }
}

/// Request specification for [`ChainVepCache::get_or_build_landscape`].
pub(crate) struct PvvepLandscapeRequest<'a, S: VaultStorage> {
    pub(crate) model: &'a MappedPvvepModel,
    pub(crate) ref_residues: &'a [Residue],
    pub(crate) p3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) msa_ctx: Option<&'a PvvepMsaStageCtx<'a, S>>,
    pub(crate) allow_msa: bool,
    pub(crate) allow_3d: bool,
}

/// Per-chain `PVVEP08` / `PVVEP07` / `PVVEP01` landscape and shared 3D geometry/oligomer cache
/// (`INV-VEP-LANDSCAPE-REUSE-1`, replacing `ChainMpnnCache`).
#[derive(Default)]
pub(crate) struct ChainVepCache {
    landscapes: Vec<(LandscapeCacheKey, Arc<PvvepProteinLandscape>)>,
    msa_scratch: VepPhyloMsaScratch,
    v1_scratch: PvvepScratch,
    dual_tower_scratch: Pvvep07Scratch,
    p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    tax_reader: Option<Arc<TaxPvtaxView>>,
    partner_filter: AssemblyPartnerFilter,
    oligomer_ctx_key: Option<(BackboneIdentityKey, u64)>,
    oligomer_ctx: Option<Arc<Pv3dAsm2OligomerContext>>,
    base_rel_key: Option<AtomReliabilityCacheKey>,
    base_atom_reliability: Vec<SiteFusionReliability>,
    base_indel_geom_key: Option<IndelGeomCacheKey>,
    base_indel_3d_geom: Vec<BaseIndel3dAtomGeom>,
    cofactor_blind_key: Option<AtomReliabilityCacheKey>,
    cofactor_blind_atom_mask: Vec<bool>,
}

#[derive(Copy, Clone)]
enum DualTowerWeightsView<'a> {
    V7(&'a Pvvep07WeightsView<'a>),
    V8(&'a Pvvep08WeightsView<'a>),
}

impl DualTowerWeightsView<'_> {
    #[inline]
    fn has_struct3d(&self) -> bool {
        match self {
            Self::V7(v) => v.config().has_struct3d(),
            Self::V8(v) => v.config().has_struct3d(),
        }
    }

    #[inline]
    fn has_evo(&self) -> bool {
        match self {
            Self::V7(v) => v.config().has_evo(),
            Self::V8(v) => v.config().has_evo(),
        }
    }

    #[inline]
    const fn vep_model_label(&self) -> &'static str {
        match self {
            Self::V7(_) => "PVVEP07",
            Self::V8(_) => "PVVEP08",
        }
    }
}

struct PreparedLandscapeInputs {
    wt_aa: Vec<u8>,
    wt_ascii: Vec<u8>,
    struct_3d_opt: Option<OwnedPvvepStruct3d>,
    analytical_3d: Option<OwnedAnalyticalIndel3d>,
    ref_to_atom: Vec<Option<usize>>,
    cofactor_blind: Vec<bool>,
    template_mismatch: Vec<bool>,
    has_3d: bool,
}

impl ChainVepCache {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cached_landscape_count(&self) -> usize {
        self.landscapes.len()
    }

    #[must_use]
    pub(crate) fn with_p3d_and_policy(
        p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
        tax_reader: Option<Arc<TaxPvtaxView>>,
        partner_filter: AssemblyPartnerFilter,
    ) -> Self {
        Self {
            p3d_reader,
            tax_reader,
            partner_filter,
            ..Self::default()
        }
    }

    fn base_indel_3d_geom(&mut self, p3d: &PrecomputedCluster3d) -> &[BaseIndel3dAtomGeom] {
        let key = IndelGeomCacheKey::from_p3d(p3d);
        if self.base_indel_geom_key != Some(key)
            || self.base_indel_3d_geom.len() != p3d.atoms0.len()
        {
            self.base_indel_geom_key = Some(key);
            self.base_indel_3d_geom = build_base_indel_3d_geom(
                &p3d.atoms0,
                Some(p3d.active_3d_residues()),
                &p3d.resolved_3d.ensemble.state0.gap_runs,
            );
        }
        &self.base_indel_3d_geom
    }

    pub(crate) fn finalize_indel_3d_sites(
        &mut self,
        p3d: &PrecomputedCluster3d,
        reliability: &[SiteFusionReliability],
        struct3d_ddg_nats: Option<&[[f32; 20]]>,
    ) -> Vec<Indel3dAtomSite> {
        let base_geom = self.base_indel_3d_geom(p3d).to_vec();
        finalize_indel_3d_atom_sites(&base_geom, reliability, struct3d_ddg_nats)
    }

    pub(crate) fn cofactor_blind_atom_mask(&mut self, p3d: &PrecomputedCluster3d) -> Vec<bool> {
        let key = AtomReliabilityCacheKey::from_p3d(p3d, self.p3d_reader.is_some());
        if self.cofactor_blind_key != Some(key)
            || self.cofactor_blind_atom_mask.len() != p3d.atoms0.len()
        {
            self.cofactor_blind_key = Some(key);
            self.cofactor_blind_atom_mask =
                compute_cofactor_blind_atom_mask(p3d, self.p3d_reader.as_deref());
        }
        self.cofactor_blind_atom_mask.clone()
    }

    /// Resolves and caches the fused `PV3DASM2` Biological Assembly 1 oligomer context
    /// (`8.0 Å` interface mask + `15.0 Å` partner backbone context) shared between `PVVEP07`
    /// `Struct3dTowerV3` and `surface_and_rescue::build_per_residue_3d_site_track`.
    pub(crate) fn resolve_or_cache_oligomer_context(
        &mut self,
        p3d: &PrecomputedCluster3d,
    ) -> Option<Arc<Pv3dAsm2OligomerContext>> {
        let reader = self.p3d_reader.as_deref()?;
        let chain_id = p3d.p3d_chain_id()?;
        let canon_gaps = canonicalize_polymer_gap_runs(
            &p3d.resolved_3d.ensemble.state0.gap_runs,
            p3d.atoms0.len(),
        );
        let bb_key = BackboneIdentityKey::from_atoms_and_gaps(&p3d.atoms0, &canon_gaps);
        let cache_key = (bb_key, u64::from(chain_id.get()) + 1);
        if self.oligomer_ctx_key == Some(cache_key) {
            return self.oligomer_ctx.clone();
        }
        let resolved = resolve_pv3dasm2_oligomer_context_with_filter(
            reader,
            chain_id,
            &p3d.atoms0,
            MAX_VEP_SEQ_LEN,
            self.partner_filter,
            self.tax_reader.as_deref(),
        )
        .map(Arc::new);
        self.oligomer_ctx_key = Some(cache_key);
        self.oligomer_ctx.clone_from(&resolved);
        resolved
    }

    fn base_atom_reliability(&mut self, p3d: &PrecomputedCluster3d) -> &[SiteFusionReliability] {
        let key = AtomReliabilityCacheKey::from_p3d(p3d, self.p3d_reader.is_some());
        if self.base_rel_key != Some(key) || self.base_atom_reliability.len() != p3d.atoms0.len() {
            self.base_rel_key = Some(key);
            let mut track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
                atoms: &p3d.atoms0,
                residues: Some(p3d.active_3d_residues()),
                gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
                quality: p3d.quality_track(),
                tm_atom_mask: None,
                atom_conservation: None,
            });
            let cached_key = (key.indel.backbone, key.p3d_chain_id_tag);
            if self.oligomer_ctx_key == Some(cached_key) {
                if let Some(iface_mask) = self
                    .oligomer_ctx
                    .as_deref()
                    .and_then(|c| c.interface_mask.as_deref())
                {
                    overlay_oligomeric_interface_onto_reliability(iface_mask, &mut track);
                }
            } else if let Some(reader) = self.p3d_reader.as_deref()
                && let Some(chain_id) = p3d.p3d_chain_id()
                && let Some(iface_mask) = compute_pv3dasm2_oligomer_interface_mask_with_filter(
                    reader,
                    chain_id,
                    &p3d.atoms0,
                    self.partner_filter,
                    self.tax_reader.as_deref(),
                )
            {
                overlay_oligomeric_interface_onto_reliability(&iface_mask, &mut track);
            }
            self.base_atom_reliability = track;
        }
        &self.base_atom_reliability
    }

    fn build_atom_reliability_for_ref(
        &mut self,
        p3d: &PrecomputedCluster3d,
        ref_residues: &[Residue],
        ref_to_atom: &[Option<usize>],
        msa_patch: Option<(&HoistedClusterEpistasisTable, &[Option<usize>])>,
    ) -> Vec<SiteFusionReliability> {
        let mut rel = self.base_atom_reliability(p3d).to_vec();
        let ref_tm = build_tm_helix_mask(ref_residues);
        if let Some(atom_tm) = project_seq_mask_to_atoms(ref_tm.as_deref(), ref_to_atom, rel.len())
        {
            for (slot, is_tm) in rel.iter_mut().zip(atom_tm) {
                if is_tm {
                    slot.membrane = slot.membrane.with_transmembrane();
                }
            }
        }
        if let Some((table, ref_to_col)) = msa_patch
            && let Some(atom_cons) =
                project_table_patch_conservation_to_atoms(table, ref_to_col, ref_to_atom, rel.len())
        {
            overlay_conserved_surface_patch_onto_reliability(&p3d.atoms0, &atom_cons, &mut rel);
        }
        rel
    }

    /// Computes or returns the cached single-pass [`PvvepProteinLandscape`] for `req.ref_residues`
    /// (`INV-VEP-LANDSCAPE-REUSE-1`, `INV-VEP-NO-DUP-SEARCH-1`), enforcing the `<= 2` slot cap.
    pub(crate) fn get_or_build_landscape<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
    ) -> Option<Arc<PvvepProteinLandscape>> {
        let l = req.ref_residues.len();
        if l == 0 || l > MAX_VEP_SEQ_LEN {
            return None;
        }
        let cluster_id = req.msa_ctx.and_then(|c| c.primary_cluster_id);
        let model_proof = req.model.proof();
        let key = LandscapeCacheKey::build(
            req.ref_residues,
            req.p3d,
            self.p3d_reader.is_some(),
            cluster_id,
            req.allow_msa,
            req.allow_3d,
            &model_proof,
        );
        if let Some((_, existing)) = self.landscapes.iter().rev().find(|(k, _)| *k == key) {
            return Some(Arc::clone(existing));
        }

        let built = Arc::new(self.build_landscape_uncached(req)?);
        if self.landscapes.len() >= MAX_CACHED_LANDSCAPES {
            self.landscapes.remove(0);
        }
        self.landscapes.push((key, Arc::clone(&built)));
        Some(built)
    }

    fn build_struct_3d_for_landscape(
        &mut self,
        ref_residues: &[Residue],
        p3d: &PrecomputedCluster3d,
    ) -> Option<(OwnedPvvepStruct3d, Option<OwnedAnalyticalIndel3d>)> {
        let active_3d = p3d.active_3d_residues();
        if p3d.atoms0.is_empty()
            || p3d.atoms0.len() > MAX_VEP_SEQ_LEN
            || active_3d.len() != p3d.atoms0.len()
        {
            return None;
        }
        let oligomer_ctx = self.resolve_or_cache_oligomer_context(p3d);
        let is_experimental = p3d
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental);
        let quality_q: &[u8] = match p3d.quality_track() {
            PerResidue3dQuality::PredictedPlddt(q)
            | PerResidue3dQuality::ExperimentalHalfBFactor(q) => q,
            PerResidue3dQuality::Unannotated => &[],
        };
        let cofactor_pocket = is_experimental
            .then(|| {
                let reader = self.p3d_reader.as_deref()?;
                let rebased =
                    crate::chain_eval::holo_propagate::rebased_chain_ligand_entries(reader, p3d);
                if rebased.is_empty() {
                    return None;
                }
                let chain_to_self: Vec<Option<usize>> = (0..p3d.atoms0.len()).map(Some).collect();
                let entries = rebased
                    .iter()
                    .map(|e| pvault_core::types::LigandContactEntry {
                        code: e.code,
                        chemistry: e.chemistry,
                        contact_positions: e.contact_positions.as_ref(),
                    });
                let track =
                    extract_aa_agnostic_cofactor_pocket(p3d.atoms0.len(), entries, &chain_to_self);
                track.has_any_cofactor.then_some(track)
            })
            .flatten();

        let states_3di_slice = p3d.resolved_3d.states_3di.as_deref();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped resolution in [0.0, 600.0] Å * 100 fits strictly in 0..=60000 (u16)"
        )]
        let resolution_hundredths = p3d
            .resolved_3d
            .resolution_angstroms
            .filter(|r| r.is_finite() && *r >= 0.0)
            .map_or(0u16, |r| (r.clamp(0.0, 600.0) * 100.0).round() as u16);

        let bb_input = PrecomputedVepBackboneInput {
            residues: active_3d,
            atoms0: &p3d.atoms0,
            gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            is_experimental,
            quality_q,
            states_3di: states_3di_slice,
            resolution_hundredths,
            oligomer_interface_mask: oligomer_ctx
                .as_deref()
                .and_then(|c| c.interface_mask.as_deref()),
            oligomer_partner_context: oligomer_ctx
                .as_deref()
                .and_then(|c| c.partner_context.as_ref()),
            cofactor_pocket: cofactor_pocket.as_ref(),
        };
        build_vep_struct_3d_from_precomputed_cluster_3d(ref_residues, &bb_input, true)
    }

    fn build_landscape_uncached<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
    ) -> Option<PvvepProteinLandscape> {
        let view = req.model.view().ok()?;
        let ref_residues = req.ref_residues;
        let prep = self.prepare_landscape_inputs(req, ref_residues);
        let params_opt = (req.allow_msa && req.model.has_evo())
            .then_some(req.msa_ctx)
            .flatten()
            .map(|msa_ctx| {
                (
                    msa_ctx,
                    PooledEpistasisParams {
                        primary_cluster_id: msa_ctx.primary_cluster_id,
                        filtered_seqs: msa_ctx.filtered_seqs.as_deref(),
                        pinned_seq_id: msa_ctx.pinned_seq_id,
                        max_seqs_per_cluster: MAX_VEP_V4_POOL_ROWS - 1,
                        potts_policy: PottsSolvePolicy::Skip,
                        pass2_policy: msa_ctx.pass2_policy,
                        excised_host_policy: ExcisedHostSearchPolicy::ExpandIfShallow,
                        precomputed_primary_hits: msa_ctx.precomputed_primary_hits,
                        ..PooledEpistasisParams::default()
                    },
                )
            });
        let staged_pool = params_opt.as_ref().and_then(|(msa_ctx, params)| {
            let env_refs: Vec<&VaultReader<S>> =
                msa_ctx.env_vaults.iter().map(Arc::as_ref).collect();
            stage_pooled_sequence_msa_with_env_vaults(
                msa_ctx.reader,
                &env_refs,
                ref_residues,
                params,
            )
            .filter(|pool| pool.msa_view().n_rows > 1)
        });

        match view {
            PvvepAnyWeightsView::V8(v8_view) => self.build_dual_tower_landscape(
                DualTowerWeightsView::V8(&v8_view),
                ref_residues,
                staged_pool.as_ref(),
                prep,
            ),
            PvvepAnyWeightsView::V7(v5_view) => self.build_dual_tower_landscape(
                DualTowerWeightsView::V7(&v5_view),
                ref_residues,
                staged_pool.as_ref(),
                prep,
            ),
            PvvepAnyWeightsView::V1(v1_view) => {
                self.build_v1_landscape(&v1_view, ref_residues, staged_pool.as_ref(), prep)
            }
        }
    }

    fn prepare_landscape_inputs<S: VaultStorage>(
        &mut self,
        req: &PvvepLandscapeRequest<'_, S>,
        ref_residues: &[Residue],
    ) -> PreparedLandscapeInputs {
        let wt_aa = residues_to_aa_u8(ref_residues);
        let wt_ascii: Vec<u8> = ref_residues.iter().map(|r| r.to_char() as u8).collect();
        let (struct_3d_opt, analytical_3d, ref_to_atom, cofactor_blind, template_mismatch) = if req
            .allow_3d
            && req.model.has_struct3d()
            && let Some(p3d) = req.p3d
        {
            let ref_to_atom = project_ref_to_p3d_atoms(p3d, ref_residues);
            let cofactor_blind = self.cofactor_blind_atom_mask(p3d);
            let template_mismatch = build_mutant_backbone_atom_mask(
                p3d.active_3d_residues(),
                ref_residues,
                &ref_to_atom,
            );
            let (s3d, a3d) = self
                .build_struct_3d_for_landscape(ref_residues, p3d)
                .map_or((None, None), |(s, a)| (Some(s), a));
            (s3d, a3d, ref_to_atom, cofactor_blind, template_mismatch)
        } else {
            (None, None, Vec::new(), Vec::new(), Vec::new())
        };
        let has_3d = struct_3d_opt
            .as_ref()
            .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
        PreparedLandscapeInputs {
            wt_aa,
            wt_ascii,
            struct_3d_opt,
            analytical_3d,
            ref_to_atom,
            cofactor_blind,
            template_mismatch,
            has_3d,
        }
    }

    fn run_v5_towers_and_fuse(
        &mut self,
        v5_view: &Pvvep07WeightsView<'_>,
        input: &Pvvep07ProteinInput<'_>,
        wt_aa: &[u8],
    ) -> Option<Pvvep07FusedOutput> {
        let seq_len = wt_aa.len();
        let s3d_out = if input.struct_3d.is_some() {
            Some(run_pvvep07_struct3d_forward(v5_view, input, &mut self.dual_tower_scratch).ok()?)
        } else {
            None
        };
        let evo_out = if input.evo_msa.is_some() {
            Some(
                run_pvvep07_evo_forward(v5_view, input, Some(wt_aa), &mut self.dual_tower_scratch)
                    .ok()?,
            )
        } else {
            None
        };
        let fused =
            fuse_pvvep07_towers(s3d_out, evo_out, wt_aa, input, v5_view.config().fusion).ok()?;
        self.dual_tower_scratch.release_oversized(seq_len);
        Some(fused)
    }

    fn run_v8_towers_and_fuse(
        &mut self,
        v8_view: &Pvvep08WeightsView<'_>,
        input: &Pvvep07ProteinInput<'_>,
        wt_aa: &[u8],
    ) -> Option<Pvvep08FusedOutput> {
        let seq_len = wt_aa.len();
        let s3d_out = if input.struct_3d.is_some() {
            Some(run_pvvep08_struct3d_forward(v8_view, input, &mut self.dual_tower_scratch).ok()?)
        } else {
            None
        };
        let evo_out = if input.evo_msa.is_some() {
            Some(run_pvvep08_evo_forward(v8_view, input, &mut self.dual_tower_scratch).ok()?)
        } else {
            None
        };
        let fused =
            fuse_pvvep08_towers(s3d_out, evo_out, wt_aa, input, v8_view.config().fusion).ok()?;
        self.dual_tower_scratch.release_oversized(seq_len);
        Some(fused)
    }

    fn build_dual_tower_landscape(
        &mut self,
        view: DualTowerWeightsView<'_>,
        ref_residues: &[Residue],
        staged_pool: Option<&StagedSequencePool<'_>>,
        prep: PreparedLandscapeInputs,
    ) -> Option<PvvepProteinLandscape> {
        let l = ref_residues.len();
        let evo_bundle_opt = staged_pool.and_then(|pool| {
            // Pass `0.0_f32` so `PVVEP07` applies `boltz_wt_gamma0` once post-hoc (`kernel_v2.rs`)
            // and `PVVEP08` receives strictly WT-free tracks (`tier_scalars` populated for `v8.2`
            // `cons_i` with `gap_frac < 1.0`), maintaining parity with `dms_scoring::vep` and
            // `sci-oracles::fitness_shared`.
            // `hoist_analytical = false`: `UnifiedMdi` never consumes bolt-on analytical MSA.
            summarize_evo_v5_from_staged_pool(
                ref_residues,
                pool,
                0.0_f32,
                false,
                self.msa_scratch.mi_scratch_mut(),
            )
            .map(|(b, _)| b)
        });
        let has_evo = evo_bundle_opt
            .as_ref()
            .is_some_and(|b| b.n_eff_full.is_finite() && b.n_eff_full > 0.0);
        let run_3d = view.has_struct3d() && prep.has_3d;
        let run_evo = view.has_evo() && has_evo;
        let fitness_source = match (run_3d, run_evo) {
            (true, true) => FitnessSource::PvvepDual3dEvo,
            (false, true) => FitnessSource::PvvepEvoOnly,
            (true, false) => FitnessSource::Pvvep3dOnly,
            (false, false) => return None,
        };
        let s3d_opt = run_3d.then_some(prep.struct_3d_opt.as_ref()).flatten();
        let evo_opt = run_evo.then_some(evo_bundle_opt.as_ref()).flatten();
        let input = Pvvep07ProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: s3d_opt.map(OwnedPvvepStruct3d::as_input),
            struct_3d_extra: s3d_opt.map(OwnedPvvepStruct3d::as_v5_extra),
            evo_msa: evo_opt
                .map(pvault_query::dms_scoring::vep_features::EvoV5FeatureBundle::as_v5_input),
            regime_override: None,
        };
        let neural = match view {
            DualTowerWeightsView::V7(v5_view) => LandscapeNeuralOutput::V7(Box::new(
                self.run_v5_towers_and_fuse(v5_view, &input, &prep.wt_aa)?,
            )),
            DualTowerWeightsView::V8(v8_view) => LandscapeNeuralOutput::V8(Box::new(
                self.run_v8_towers_and_fuse(v8_view, &input, &prep.wt_aa)?,
            )),
        };
        let struct3d_col_covered: Vec<bool> = if run_3d {
            let coord_mask = prep.struct_3d_opt.as_ref().map(|s| s.coord_mask.as_slice());
            (0..l)
                .map(|i| {
                    prep.ref_to_atom.get(i).copied().flatten().is_some()
                        && coord_mask.is_none_or(|cm| cm.get(i).copied().unwrap_or(false))
                })
                .collect()
        } else {
            Vec::new()
        };
        let neff = if run_evo {
            evo_bundle_opt
                .as_ref()
                .map_or(1.0, |b| b.n_eff_full.max(1.0))
        } else {
            1.0
        };
        let msa_col_covered = if run_evo {
            evo_bundle_opt
                .as_ref()
                .map_or_else(|| vec![false; l], |b| b.has_msa_col.clone())
        } else {
            Vec::new()
        };
        Some(PvvepProteinLandscape {
            ref_residues: ref_residues.to_vec(),
            wt_aa: prep.wt_aa,
            wt_ascii: prep.wt_ascii,
            neural,
            ref_to_atom: prep.ref_to_atom,
            struct3d_col_covered,
            msa_col_covered,
            analytical_msa: None,
            analytical_3d: run_3d.then_some(prep.analytical_3d).flatten(),
            cofactor_blind_atom_mask: prep.cofactor_blind,
            template_mismatch_atom_mask: prep.template_mismatch,
            fitness_source,
            vep_model_label: view.vep_model_label().to_owned(),
            neff,
        })
    }

    fn build_v1_landscape(
        &mut self,
        v1_view: &pvault_core::biophysics::pvvep::PvvepWeightsView<'_>,
        ref_residues: &[Residue],
        staged_pool: Option<&StagedSequencePool<'_>>,
        prep: PreparedLandscapeInputs,
    ) -> Option<PvvepProteinLandscape> {
        let l = ref_residues.len();
        let (phylo_opt, analytical_msa) = staged_pool
            .and_then(|pool| {
                summarize_v1_phylo_msa_from_staged_pool(
                    ref_residues,
                    pool,
                    true,
                    &mut self.msa_scratch,
                )
            })
            .map_or((None, None), |(m, a)| (Some(m), a));
        let has_evo = phylo_opt
            .as_ref()
            .is_some_and(|m| m.n_eff_full.is_finite() && m.n_eff_full > 0.0);
        if !prep.has_3d && !has_evo {
            return None;
        }
        let regime = resolve_pvvep_regime(prep.has_3d, has_evo, None);
        let input = PvvepProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: prep
                .has_3d
                .then(|| {
                    prep.struct_3d_opt
                        .as_ref()
                        .map(OwnedPvvepStruct3d::as_input)
                })
                .flatten(),
            phylo_msa: has_evo
                .then(|| phylo_opt.as_ref().map(|m| m.as_input()))
                .flatten(),
            regime_override: Some(regime),
        };
        let potts = infer_pvvep(v1_view, &input, &mut self.v1_scratch).ok()?;
        let single_de = score_single_mutant_delta_e(&potts, &prep.wt_aa);
        let fitness_source = match regime {
            PvvepModalityRegime::Dual3dMsa => FitnessSource::PvvepDual3dEvo,
            PvvepModalityRegime::MsaOnly => FitnessSource::PvvepEvoOnly,
            PvvepModalityRegime::Struct3dOnly => FitnessSource::Pvvep3dOnly,
        };
        let struct3d_col_covered: Vec<bool> = if prep.has_3d {
            let coord_mask = prep.struct_3d_opt.as_ref().map(|s| s.coord_mask.as_slice());
            (0..l)
                .map(|i| {
                    prep.ref_to_atom.get(i).copied().flatten().is_some()
                        && coord_mask.is_none_or(|cm| cm.get(i).copied().unwrap_or(false))
                })
                .collect()
        } else {
            Vec::new()
        };
        let neff = if has_evo {
            phylo_opt.as_ref().map_or(1.0, |m| m.n_eff_full.max(1.0))
        } else {
            1.0
        };
        let msa_col_covered = if has_evo {
            phylo_opt
                .as_ref()
                .map_or_else(|| vec![false; l], |m| m.has_msa_col.clone())
        } else {
            Vec::new()
        };
        Some(PvvepProteinLandscape {
            ref_residues: ref_residues.to_vec(),
            wt_aa: prep.wt_aa,
            wt_ascii: prep.wt_ascii,
            neural: LandscapeNeuralOutput::V1 {
                potts: Box::new(potts),
                single_de,
                has_evo,
                has_3d: prep.has_3d,
            },
            ref_to_atom: prep.ref_to_atom,
            struct3d_col_covered,
            msa_col_covered,
            analytical_msa: has_evo.then_some(analytical_msa).flatten(),
            analytical_3d: prep.has_3d.then_some(prep.analytical_3d).flatten(),
            cofactor_blind_atom_mask: prep.cofactor_blind,
            template_mismatch_atom_mask: prep.template_mismatch,
            fitness_source,
            vep_model_label: "PVVEP01".to_owned(),
            neff,
        })
    }
}

/// Primary-chain 3D + VEP cache handoff from `evaluate_all_audit_chains` into
/// `finalize_optional_primary_batch_and_dms` (`INV-VEP-LANDSCAPE-REUSE-1`).
pub(crate) struct PrimaryChainVepHandoff {
    pub(crate) vep_cache: ChainVepCache,
    pub(crate) primary_3d: Option<Arc<PrecomputedCluster3d>>,
    pub(crate) primary_cluster_id: Option<ClusterId>,
    pub(crate) cargo_residues: Vec<Residue>,
    pub(crate) site_track: pvault_core::epistasis::PerResidue3dSiteTrack,
}

#[inline]
fn residues_to_aa_u8(residues: &[Residue]) -> Vec<u8> {
    residues
        .iter()
        .map(|r| {
            let idx = r.as_usize();
            if idx < 20 {
                u8::try_from(idx).unwrap_or(20)
            } else {
                20
            }
        })
        .collect()
}

fn find_indel_edit_span_bytes(wt: &[u8], mut_seq: &[u8]) -> (usize, usize, usize) {
    let min_len = wt.len().min(mut_seq.len());
    let mut prefix = 0usize;
    while prefix < min_len && wt[prefix] == mut_seq[prefix] {
        prefix += 1;
    }
    let rem_wt = wt.len() - prefix;
    let rem_mut = mut_seq.len() - prefix;
    let max_suffix = rem_wt.min(rem_mut);
    let mut suffix = 0usize;
    while suffix < max_suffix && wt[wt.len() - 1 - suffix] == mut_seq[mut_seq.len() - 1 - suffix] {
        suffix += 1;
    }
    let del_end = wt.len() - suffix;
    let ins_end = mut_seq.len() - suffix;
    (prefix, del_end, ins_end)
}

#[must_use]
fn project_ref_to_p3d_atoms(
    p3d: &PrecomputedCluster3d,
    ref_residues: &[Residue],
) -> Vec<Option<usize>> {
    let n_atoms = p3d.atoms0.len();
    let active_3d = p3d.active_3d_residues();
    if n_atoms == 0 || active_3d.len() != n_atoms || ref_residues.is_empty() {
        return Vec::new();
    }
    let proj = FrameProjection::<Construct, ModelAtom>::build(ref_residues, active_3d);
    (0..ref_residues.len())
        .map(|r_idx| {
            proj.project_raw_0based(r_idx)
                .map(pvault_core::types::Pos0::as_usize)
                .filter(|&a| a < n_atoms)
        })
        .collect()
}

#[must_use]
fn project_ref_to_centroid_cols(
    ref_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<Option<usize>> {
    if ref_residues.is_empty() || centroid_residues.is_empty() {
        return Vec::new();
    }
    if ref_residues == centroid_residues {
        return (0..ref_residues.len()).map(Some).collect();
    }
    let proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        ref_residues,
        centroid_residues,
    );
    (0..ref_residues.len())
        .map(|r_idx| {
            proj.project_raw_0based(r_idx)
                .map(pvault_core::types::Pos0::as_usize)
        })
        .collect()
}

#[must_use]
fn project_col_to_atom(
    centroid_len: usize,
    ref_to_col: &[Option<usize>],
    ref_to_atom: &[Option<usize>],
) -> Vec<Option<usize>> {
    let mut col_to_atom = vec![None; centroid_len];
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate() {
        if let (Some(col_idx), Some(atom_idx)) =
            (opt_col, ref_to_atom.get(r_idx).copied().flatten())
            && col_idx < col_to_atom.len()
            && col_to_atom[col_idx].is_none()
        {
            col_to_atom[col_idx] = Some(atom_idx);
        }
    }
    col_to_atom
}

#[must_use]
fn build_mutant_backbone_atom_mask(
    active_3d: &[Residue],
    ref_residues: &[Residue],
    ref_to_atom: &[Option<usize>],
) -> Vec<bool> {
    let mut mask: Vec<bool> = Vec::new();
    for (r_idx, &atom_opt) in ref_to_atom.iter().enumerate() {
        let Some(a_idx) = atom_opt else {
            continue;
        };
        let Some(&t_aa) = active_3d.get(a_idx) else {
            continue;
        };
        let Some(&r_aa) = ref_residues.get(r_idx) else {
            continue;
        };
        if t_aa != r_aa {
            if mask.is_empty() {
                mask.resize(active_3d.len(), false);
            }
            mask[a_idx] = true;
        }
    }
    mask
}

fn build_cofactor_blind_holo_masks<S: VaultStorage>(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<S>>,
    template_residues: &[Residue],
) -> pvault_3d::HoloCofactorMetalMasks {
    let cof2_metal = p3d_reader.and_then(|reader| {
        super::holo_propagate::extract_direct_metal_cof2_atom_contacts(reader, p3d)
    });
    let (bound_cofactors, raw_contacts): (&[pvault_core::types::CofactorCode], &[u16]) =
        if let Some((ref accepted_codes, ref metal_contacts)) = cof2_metal {
            if accepted_codes.is_empty() || metal_contacts.is_empty() {
                return pvault_3d::HoloCofactorMetalMasks::default();
            }
            (accepted_codes.as_slice(), metal_contacts.as_slice())
        } else {
            (
                &p3d.resolved_3d.bound_cofactors,
                &p3d.resolved_3d.cofactor_contact_positions,
            )
        };
    pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
        atoms: &p3d.atoms0,
        template_residues,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
        chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(p3d),
        bound_cofactors,
        raw_cofactor_contacts_0based: raw_contacts,
    })
}

fn compute_cofactor_blind_atom_mask<S: VaultStorage>(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<S>>,
) -> Vec<bool> {
    let n = p3d.atoms0.len();
    let seq = p3d.active_3d_residues();
    let len = n.min(seq.len());
    if len == 0 {
        return vec![false; n];
    }
    let has_metal_holo = p3d
        .resolved_3d
        .bound_cofactors
        .iter()
        .any(pvault_core::types::CofactorCode::is_coordinating_metal_or_cluster);
    let has_cys_or_his = seq[..len]
        .iter()
        .filter(|&&r| matches!(r, Residue::C | Residue::H))
        .count()
        >= 2;
    if !has_metal_holo && !has_cys_or_his {
        return vec![false; n];
    }
    let holo_masks =
        has_metal_holo.then(|| build_cofactor_blind_holo_masks(p3d, p3d_reader, &seq[..len]));
    let is_experimental = p3d
        .resolved_3d
        .structure_source
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    let apo_metal_trilateration_mode =
        pvault_3d::hse::ApoMetalTrilaterationMode::from_experimental_and_cofactors(
            is_experimental,
            &p3d.resolved_3d.bound_cofactors,
        );
    let (per_res, summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_with_input(&pvault_3d::HseSapInput {
            residues: Some(&seq[..len]),
            native_residues: Some(&seq[..len]),
            chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(
                p3d,
            ),
            polymer_gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            motif_metal_ligand_mask: holo_masks
                .as_ref()
                .map(|m| m.motif_metal_ligand_mask.as_slice()),
            motif_binuclear_ligand_mask: holo_masks
                .as_ref()
                .map(|m| m.motif_binuclear_ligand_mask.as_slice()),
            apo_metal_trilateration_mode,
            sap_mode: pvault_3d::SapComputeMode::Disabled,
            ..pvault_3d::HseSapInput::new(&p3d.atoms0)
        });
    let mut mask = vec![false; n];
    if let Some(hm) = holo_masks.as_ref() {
        for (slot, &flag) in mask.iter_mut().zip(hm.motif_metal_ligand_mask.iter()) {
            if flag {
                *slot = true;
            }
        }
        for &atom_idx in &hm.verified_atom_indices {
            if let Some(slot) = mask.get_mut(atom_idx) {
                *slot = true;
            }
        }
    }
    for pos1 in summary.metal_coordinated_residues {
        let idx = pos1.to_0based().as_usize();
        if let Some(slot) = mask.get_mut(idx) {
            *slot = true;
        }
    }
    for (idx, spot) in per_res.iter().enumerate() {
        if matches!(
            spot.cys_redox_state,
            Some(
                pvault_3d::CysRedoxState::DisulfideBridged
                    | pvault_3d::CysRedoxState::MetalCoordinated
            )
        ) && let Some(slot) = mask.get_mut(idx)
        {
            *slot = true;
        }
    }
    mask
}

/// Owned 3D indel physics bundle backing [`Indel3dContext`] for the `--allow-no-vep`
/// `AnalyticalMsaFallback` path (`INV-INDEL-3D-PHYSICS-1`).
pub(crate) struct PreparedIndel3dBundle {
    pub(crate) sites: Vec<Indel3dAtomSite>,
    pub(crate) col_to_atom: Vec<Option<usize>>,
    pub(crate) msa_context: MsaFusionContext,
}

impl PreparedIndel3dBundle {
    #[inline]
    pub(crate) fn as_context(&self) -> Indel3dContext<'_> {
        Indel3dContext {
            sites: &self.sites,
            col_to_atom: &self.col_to_atom,
            msa_context: self.msa_context,
        }
    }
}

fn compute_msa_fusion_context(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    ref_to_col: &[Option<usize>],
) -> MsaFusionContext {
    let mut aligned = 0usize;
    let mut identical = 0usize;
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate().take(ref_residues.len()) {
        if let Some(col_idx) = opt_col
            && let Some(&cent_aa) = table.centroid_residues.get(col_idx)
        {
            aligned += 1;
            if cent_aa == ref_residues[r_idx] {
                identical += 1;
            }
        }
    }
    let wt_id_frac = if aligned == 0 {
        0.0
    } else {
        (identical as f32) / (aligned as f32)
    };
    MsaFusionContext::from_table(table, wt_id_frac)
}

/// Prepares a geometry-only [`PreparedIndel3dBundle`] for the analytical MSA fallback path
/// (or when a landscape exceeds `MAX_VEP_SEQ_LEN`).
pub(crate) fn prepare_indel_3d_bundle(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    cache: &mut ChainVepCache,
) -> Option<PreparedIndel3dBundle> {
    if table.centroid_residues.is_empty() || p3d.atoms0.is_empty() || ref_residues.is_empty() {
        return None;
    }
    let ref_to_atom = project_ref_to_p3d_atoms(p3d, ref_residues);
    let ref_to_col = project_ref_to_centroid_cols(ref_residues, &table.centroid_residues);
    let atom_reliability = cache.build_atom_reliability_for_ref(
        p3d,
        ref_residues,
        &ref_to_atom,
        Some((table, &ref_to_col)),
    );
    let sites = cache.finalize_indel_3d_sites(p3d, &atom_reliability, None);
    let col_to_atom = project_col_to_atom(table.centroid_residues.len(), &ref_to_col, &ref_to_atom);
    let msa_context = compute_msa_fusion_context(table, ref_residues, &ref_to_col);
    Some(PreparedIndel3dBundle {
        sites,
        col_to_atom,
        msa_context,
    })
}

/// Extracted substitution or indel edit classification between `query` and `ref_residues`.
enum PairwiseEditClassification {
    ExactWt,
    PureSubstitutions(Vec<(usize, u8)>),
    IndelOrMixed { mutated_positions: u16 },
}

fn classify_pairwise_edits(query: &[Residue], reference: &[Residue]) -> PairwiseEditClassification {
    if query == reference {
        return PairwiseEditClassification::ExactWt;
    }
    if query.len() == reference.len() {
        let mut muts = Vec::new();
        for (idx, (&q, &r)) in query.iter().zip(reference).enumerate() {
            if q != r {
                let alt_u8 = u8::try_from(q.as_usize()).unwrap_or(20);
                muts.push((idx, alt_u8));
            }
        }
        return if muts.is_empty() {
            PairwiseEditClassification::ExactWt
        } else {
            PairwiseEditClassification::PureSubstitutions(muts)
        };
    }
    let pair_id = compute_pairwise_indel_consistent_identity(query, reference);
    PairwiseEditClassification::IndelOrMixed {
        mutated_positions: pair_id.total_mutated_positions.max(1),
    }
}

/// Cohesive inputs for live `PVVEP07` single-construct evaluation on a clustered protein
/// (`PvvepDual3dEvo` or `PvvepEvoOnly`).
pub(super) struct PvvepSingleConstructInput<'a, S: VaultStorage> {
    pub(crate) model: &'a MappedPvvepModel,
    pub(crate) query_residues: &'a [Residue],
    pub(crate) ref_residues: &'a [Residue],
    pub(crate) reference_accession: Option<String>,
    pub(crate) p3d_opt: Option<&'a PrecomputedCluster3d>,
    pub(crate) msa_ctx: &'a PvvepMsaStageCtx<'a, S>,
    pub(crate) preserve_exact_wt_zero_nn: bool,
}

/// Result of scoring a single construct against a cached [`PvvepProteinLandscape`].
pub(super) struct PvvepSingleScoredResult {
    pub(crate) summary: ConstructFitnessSummary,
    pub(crate) evo_indep_bits: Option<f32>,
    pub(crate) evo_total_bits: Option<f32>,
    pub(crate) stage2_guards: EffectClassStructuralGuards,
}

/// Evaluates single-construct mutational fitness using `PVVEP07` (`PvvepDual3dEvo` /
/// `PvvepEvoOnly` / `Pvvep3dOnly`), bypassing the neural forward pass on exact-WT single-construct
/// queries when `preserve_exact_wt_zero_nn == true` (`INV-VEP-LANDSCAPE-REUSE-1`).
pub(super) fn try_evaluate_pvvep_single_fitness<S: VaultStorage>(
    inp: &PvvepSingleConstructInput<'_, S>,
    cache: &mut ChainVepCache,
) -> Option<PvvepSingleScoredResult> {
    let ref_len = inp.ref_residues.len();
    if ref_len == 0 || ref_len > MAX_VEP_SEQ_LEN || inp.query_residues.is_empty() {
        return None;
    }

    // Zero-NN exact-WT fast path (`INV-VEP-LANDSCAPE-REUSE-1`): preserves ~42 ms WT latency
    // when neither batch ranking nor windowed DMS needs the `[L, 20]` landscape downstream.
    if inp.query_residues == inp.ref_residues && inp.preserve_exact_wt_zero_nn {
        let has_3d = inp.model.has_struct3d()
            && inp
                .p3d_opt
                .is_some_and(|p| !p.atoms0.is_empty() && p.atoms0.len() <= MAX_VEP_SEQ_LEN);
        let has_evo = inp.model.has_evo();
        if !has_3d && !has_evo {
            return None;
        }
        let fitness_source = match (has_3d, has_evo) {
            (true, true) => FitnessSource::PvvepDual3dEvo,
            (false, true) => FitnessSource::PvvepEvoOnly,
            (true, false) => FitnessSource::Pvvep3dOnly,
            (false, false) => return None,
        };
        return Some(PvvepSingleScoredResult {
            summary: ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession: inp.reference_accession.clone(),
                reference_pct_id: 100.0,
                struct3d_delta_e: has_3d.then_some(0.0),
                fitness_source: Some(fitness_source),
                fitness_scope: None,
                unscored_out_of_domain_positions: Vec::new(),
            },
            evo_indep_bits: has_evo.then_some(0.0),
            evo_total_bits: has_evo.then_some(0.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        });
    }

    let landscape = cache.get_or_build_landscape(&PvvepLandscapeRequest {
        model: inp.model,
        ref_residues: inp.ref_residues,
        p3d: inp.p3d_opt,
        msa_ctx: Some(inp.msa_ctx),
        allow_msa: true,
        allow_3d: inp.p3d_opt.is_some(),
    })?;
    score_single_construct_on_landscape(
        &landscape,
        inp.query_residues,
        inp.reference_accession.clone(),
    )
}

fn score_single_construct_on_landscape(
    landscape: &PvvepProteinLandscape,
    query_residues: &[Residue],
    reference_accession: Option<String>,
) -> Option<PvvepSingleScoredResult> {
    let pair_id =
        compute_pairwise_indel_consistent_identity(query_residues, &landscape.ref_residues);
    let pct_id = pair_id.pct_id_rounded_1dp();
    match classify_pairwise_edits(query_residues, &landscape.ref_residues) {
        PairwiseEditClassification::ExactWt => Some(PvvepSingleScoredResult {
            summary: ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession,
                reference_pct_id: pct_id,
                struct3d_delta_e: landscape.has_3d().then_some(0.0),
                fitness_source: Some(landscape.fitness_source),
                fitness_scope: None,
                unscored_out_of_domain_positions: Vec::new(),
            },
            evo_indep_bits: landscape.has_evo().then_some(0.0),
            evo_total_bits: landscape.has_evo().then_some(0.0),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        }),
        PairwiseEditClassification::PureSubstitutions(muts) => {
            if landscape.has_evo()
                && muts
                    .iter()
                    .all(|&(pos, _)| !landscape.is_site_covered_by_msa(pos))
            {
                // Stage-2 MSA-anchored path: if 100% of substitutions lie outside MSA homolog
                // coverage, abstain here so `apply_parent_domain_scope_to_summary` emits
                // `AbstainedParentMutationsOutsideDomain` and `apply_vep_3d_fallback` cleanly
                // delegates to `Pvvep3dOnly` (with full-template scope) when 3D covers the site.
                return None;
            }
            let scored = landscape.score_substitutions(&muts)?;
            let mutated_positions = u16::try_from(muts.len()).unwrap_or(u16::MAX);
            let any_unmodeled_3d = landscape.fitness_source == FitnessSource::PvvepDual3dEvo
                && muts.iter().any(|&(p, _)| landscape.is_site_unmodeled_3d(p));
            let guards = if any_unmodeled_3d {
                EffectClassStructuralGuards::UNMODELED_3D_GAP
            } else {
                EffectClassStructuralGuards::EMPTY
            };
            let effect_class = MutationalEffectClass::classify(MutationalEffectClassInput {
                composite_score: scored.delta_e_total,
                msa_total_delta_e: scored.evo_total_bits,
                struct3d_delta_e: scored.struct3d_delta_e,
                fitness_source: landscape.fitness_source,
                guards,
            });
            Some(PvvepSingleScoredResult {
                summary: ConstructFitnessSummary {
                    mutated_positions,
                    delta_e_indep: scored.delta_e_indep,
                    delta_e_epistatic: scored.delta_e_epistatic,
                    delta_e_total: scored.delta_e_total,
                    effect_class: Some(effect_class),
                    reference_accession,
                    reference_pct_id: pct_id,
                    struct3d_delta_e: scored.struct3d_delta_e,
                    fitness_source: Some(landscape.fitness_source),
                    fitness_scope: None,
                    unscored_out_of_domain_positions: Vec::new(),
                },
                evo_indep_bits: scored.evo_indep_bits,
                evo_total_bits: scored.evo_total_bits,
                stage2_guards: guards,
            })
        }
        PairwiseEditClassification::IndelOrMixed { mutated_positions } => {
            let total_bits = landscape.score_indel_bits(query_residues)?;
            let effect_class = MutationalEffectClass::classify(MutationalEffectClassInput {
                composite_score: total_bits,
                msa_total_delta_e: landscape.has_evo().then_some(total_bits),
                struct3d_delta_e: None,
                fitness_source: landscape.fitness_source,
                guards: EffectClassStructuralGuards::EMPTY,
            });
            Some(PvvepSingleScoredResult {
                summary: ConstructFitnessSummary {
                    mutated_positions,
                    delta_e_indep: total_bits,
                    delta_e_epistatic: 0.0,
                    delta_e_total: total_bits,
                    effect_class: Some(effect_class),
                    reference_accession,
                    reference_pct_id: pct_id,
                    struct3d_delta_e: None,
                    fitness_source: Some(landscape.fitness_source),
                    fitness_scope: None,
                    unscored_out_of_domain_positions: Vec::new(),
                },
                evo_indep_bits: landscape.has_evo().then_some(total_bits),
                evo_total_bits: landscape.has_evo().then_some(total_bits),
                stage2_guards: EffectClassStructuralGuards::EMPTY,
            })
        }
    }
}

/// Cohesive inputs for standalone `Pvvep3dOnly` single-construct fitness evaluation (orphan /
/// shallow-clade / synthetic / outside-domain fallback).
pub(crate) struct Pvvep3dOnlyEvalInput<'a> {
    pub(crate) mature_residues: &'a [Residue],
    pub(crate) mature_start_offset0: usize,
    pub(crate) p3d: &'a PrecomputedCluster3d,
    pub(crate) vep_model: &'a MappedPvvepModel,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) preserve_exact_wt_zero_nn: bool,
}

struct GlocalVepParentSlice<'a> {
    q_lo: usize,
    mature_sub: &'a [Residue],
    parent_sub: &'a [Residue],
    ref_to_atom: Vec<Option<usize>>,
    initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption,
}

struct Modeled3dParentAlignmentStats {
    has_modeled_mutation: bool,
    modeled_cols: usize,
    modeled_span: Option<ConstructSpan1>,
}

fn analyze_modeled_3d_parent_alignment(
    slice: &GlocalVepParentSlice<'_>,
    mature_start_offset0: usize,
) -> Modeled3dParentAlignmentStats {
    let proj = FrameProjection::<Construct, Construct>::build(slice.mature_sub, slice.parent_sub);
    let mut parent_mapped = vec![false; slice.parent_sub.len()];
    let mut prev_pair: Option<(usize, usize)> = None;
    let mut has_modeled_mutation = false;
    let mut modeled_cols = 0usize;
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;

    for (qi, &q_aa) in slice.mature_sub.iter().enumerate() {
        let Some(p0) = proj.project_raw_0based(qi) else {
            continue;
        };
        let pi = p0.as_usize();
        if pi >= slice.parent_sub.len() {
            continue;
        }
        parent_mapped[pi] = true;
        let pi_modeled = slice.ref_to_atom.get(pi).copied().flatten().is_some();
        if pi_modeled {
            modeled_cols = modeled_cols.saturating_add(1);
            first_q.get_or_insert(qi);
            last_q = qi;
            if q_aa != slice.parent_sub[pi] {
                has_modeled_mutation = true;
            }
        }
        if !has_modeled_mutation
            && let Some((prev_q, prev_p)) = prev_pair
            && qi > prev_q + 1
            && (pi_modeled || slice.ref_to_atom.get(prev_p).copied().flatten().is_some())
        {
            has_modeled_mutation = true;
        }
        prev_pair = Some((qi, pi));
    }
    if !has_modeled_mutation {
        for (pi, &mapped) in parent_mapped.iter().enumerate() {
            if !mapped && slice.ref_to_atom.get(pi).copied().flatten().is_some() {
                has_modeled_mutation = true;
                break;
            }
        }
    }
    let modeled_span = first_q.and_then(|fq| {
        let s1 = u16::try_from(
            mature_start_offset0
                .saturating_add(slice.q_lo)
                .saturating_add(fq)
                .saturating_add(1),
        )
        .ok()?;
        let e1 = u16::try_from(
            mature_start_offset0
                .saturating_add(slice.q_lo)
                .saturating_add(last_q)
                .saturating_add(1),
        )
        .ok()?;
        ConstructSpan1::from_raw_1based(s1, e1)
    });
    Modeled3dParentAlignmentStats {
        has_modeled_mutation,
        modeled_cols,
        modeled_span,
    }
}

fn p3d_parent_overlay_stats(
    parent_sub: &[Residue],
    ref_to_atom: &[Option<usize>],
    active_3d: &[Residue],
) -> (usize, usize, f32) {
    let mut mapped_parent_atoms = 0usize;
    let mut p3d_parent_exact = 0usize;
    for (r_idx, &atom_opt) in ref_to_atom.iter().enumerate() {
        if let Some(a_idx) = atom_opt
            && let Some(&t_aa) = active_3d.get(a_idx)
        {
            mapped_parent_atoms += 1;
            if parent_sub[r_idx] == t_aa {
                p3d_parent_exact += 1;
            }
        }
    }
    let parent_cov_frac = (mapped_parent_atoms as f32) / (parent_sub.len().max(1) as f32);
    (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac)
}

fn restrict_parent_slice_to_3d_domain<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    proj: &FrameProjection<Construct, Construct>,
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    bounds: (usize, usize, usize),
    ref_to_atom: &[Option<usize>],
) -> Option<GlocalVepParentSlice<'a>> {
    let (q_lo, q_hi, p_lo) = bounds;
    let first_m = ref_to_atom.iter().position(Option::is_some)?;
    let last_m = ref_to_atom.iter().rposition(Option::is_some)?;
    if first_m == 0 && last_m + 1 >= ref_to_atom.len() {
        return None;
    }
    let new_p_lo = p_lo + first_m;
    let new_p_hi = p_lo + last_m;
    if new_p_hi.saturating_sub(new_p_lo).saturating_add(1) < MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS {
        return None;
    }
    let (mut fq_m, mut lq_m, mut mapped_q_cols) = (None, 0usize, 0usize);
    for qi in q_lo..=q_hi {
        if let Some(p0) = proj.project_raw_0based(qi) {
            let pi = p0.as_usize();
            if (new_p_lo..=new_p_hi).contains(&pi) {
                fq_m.get_or_insert(qi);
                lq_m = qi;
                mapped_q_cols += 1;
            }
        }
    }
    let new_q_lo = fq_m?;
    if mapped_q_cols < MIN_EXPLICIT_PARENT_3D_DOMAIN_COLS {
        return None;
    }
    let parent_sub = &p_res[new_p_lo..=new_p_hi];
    let narrowed_ref_to_atom = project_ref_to_p3d_atoms(p3d, parent_sub);
    let (mapped, exact, cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &narrowed_ref_to_atom, active_3d);
    if mapped == 0 || cov_frac < MIN_VEP_3D_ONLY_COVERAGE_FRAC || exact.saturating_mul(2) < mapped {
        return None;
    }
    Some(GlocalVepParentSlice {
        q_lo: new_q_lo,
        mature_sub: &mature[new_q_lo..=lq_m],
        parent_sub,
        ref_to_atom: narrowed_ref_to_atom,
        initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption::None,
    })
}

fn extract_glocal_vep_explicit_parent_slice<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    mature_start_offset0: usize,
) -> Option<GlocalVepParentSlice<'a>> {
    let (aln, proj) = super::domain_cover::align_query_slice_to_explicit_parent_with_proj(
        mature,
        p_res,
        None,
        mature_start_offset0 == 0,
    )?;
    let initiator_m1_exemption = aln.initiator_m1_exemption;
    let (fq, last_q, fp, last_p) = (aln.q_lo, aln.q_hi, aln.p_lo, aln.p_hi);
    let q_lo = if initiator_m1_exemption.is_exempt() || fq >= GLOCAL_OVERHANG_TRIM_LEN {
        fq
    } else {
        0
    };
    let q_hi = if mature.len().saturating_sub(1).saturating_sub(last_q) >= GLOCAL_OVERHANG_TRIM_LEN
    {
        last_q
    } else {
        mature.len() - 1
    };
    let p_lo_pre = if initiator_m1_exemption.is_exempt() || fp >= GLOCAL_OVERHANG_TRIM_LEN {
        fp
    } else {
        0
    };
    let p_hi_pre =
        if p_res.len().saturating_sub(1).saturating_sub(last_p) >= GLOCAL_OVERHANG_TRIM_LEN {
            last_p
        } else {
            p_res.len() - 1
        };
    let pre_ref_to_atom = project_ref_to_p3d_atoms(p3d, &p_res[p_lo_pre..=p_hi_pre]);
    if pre_ref_to_atom.is_empty() {
        return None;
    }
    let mut p_lo = p_lo_pre;
    while p_lo < fp && pre_ref_to_atom[p_lo - p_lo_pre].is_none() {
        p_lo += 1;
    }
    let mut p_hi = p_hi_pre;
    while p_hi > last_p && pre_ref_to_atom[p_hi - p_lo_pre].is_none() {
        p_hi -= 1;
    }
    let mature_sub = &mature[q_lo..=q_hi];
    let parent_sub = &p_res[p_lo..=p_hi];
    let ref_to_atom = if p_lo == p_lo_pre && p_hi == p_hi_pre {
        pre_ref_to_atom
    } else {
        project_ref_to_p3d_atoms(p3d, parent_sub)
    };
    let (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &ref_to_atom, active_3d);
    if mapped_parent_atoms == 0
        || parent_cov_frac < MIN_VEP_3D_ONLY_COVERAGE_FRAC
        || p3d_parent_exact.saturating_mul(2) < mapped_parent_atoms
    {
        return restrict_parent_slice_to_3d_domain(
            mature,
            p_res,
            &proj,
            p3d,
            active_3d,
            (q_lo, q_hi, p_lo),
            &ref_to_atom,
        )
        .map(|mut s| {
            s.initiator_m1_exemption = initiator_m1_exemption;
            s
        });
    }
    Some(GlocalVepParentSlice {
        q_lo,
        mature_sub,
        parent_sub,
        ref_to_atom,
        initiator_m1_exemption,
    })
}

fn build_exact_wt_vep_3d_only_summary(
    pct_id: f32,
    reference_accession: Option<String>,
) -> ConstructFitnessSummary {
    ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession,
        reference_pct_id: pct_id,
        struct3d_delta_e: Some(0.0),
        fitness_source: Some(FitnessSource::Pvvep3dOnly),
        fitness_scope: None,
        unscored_out_of_domain_positions: Vec::new(),
    }
}

fn evaluate_pvvep_3d_only_with_explicit_parent<S: VaultStorage>(
    inp: &Pvvep3dOnlyEvalInput<'_>,
    parent: &ResolvedParentChain,
    active_3d: &[Residue],
    cache: &mut ChainVepCache,
) -> Option<FitnessEvalOutcome> {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let Some(slice) = extract_glocal_vep_explicit_parent_slice(
        inp.mature_residues,
        &parent.residues,
        inp.p3d,
        active_3d,
        inp.mature_start_offset0,
    ) else {
        // INV-VEP-3D-ONLY-FLOOR-FAILCLOSED-6: When the explicit parent has valid 3D backbone
        // coverage on `inp.p3d` and query-vs-parent divergence fell below the 50% glocal floor,
        // emit `AbstainedLowIdentity` monotonically across the full `[0%, 90.0%)` range rather
        // than collapsing back to `NotApplicable`.
        let parent_has_3d = !parent.residues.is_empty()
            && (parent.residues.as_slice() == active_3d
                || project_ref_to_p3d_atoms(inp.p3d, &parent.residues)
                    .iter()
                    .any(Option::is_some));
        if parent_has_3d {
            let pair_id =
                compute_pairwise_indel_consistent_identity(inp.mature_residues, &parent.residues);
            let pct_id = pair_id.pct_id_rounded_1dp();
            if pct_id < MIN_VEP_3D_ONLY_IDENTITY_PCT {
                return Some(FitnessEvalOutcome::AbstainedLowIdentity {
                    aligned_pct_id: pct_id,
                    reference: anchor,
                });
            }
        }
        return None;
    };
    let pair_id = compute_pairwise_indel_consistent_identity(slice.mature_sub, slice.parent_sub);
    let pct_id = pair_id.pct_id_rounded_1dp();
    if pair_id.aligned_positions == 0 || pct_id < MIN_VEP_3D_ONLY_IDENTITY_PCT {
        return Some(FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: pct_id,
            reference: anchor,
        });
    }
    let is_exact_wt = slice.mature_sub == slice.parent_sub
        || (pair_id.total_mutated_positions == 0
            && usize::from(pair_id.aligned_positions) == slice.parent_sub.len());
    let mut summary = if is_exact_wt && inp.preserve_exact_wt_zero_nn {
        build_exact_wt_vep_3d_only_summary(pct_id, Some(parent.label.clone()))
    } else {
        let landscape = cache.get_or_build_landscape::<S>(&PvvepLandscapeRequest {
            model: inp.vep_model,
            ref_residues: slice.parent_sub,
            p3d: Some(inp.p3d),
            msa_ctx: None,
            allow_msa: false,
            allow_3d: true,
        })?;
        score_single_construct_on_landscape(
            &landscape,
            slice.mature_sub,
            Some(parent.label.clone()),
        )?
        .summary
    };

    let aln_stats = analyze_modeled_3d_parent_alignment(&slice, inp.mature_start_offset0);
    if summary.mutated_positions > 0 && !aln_stats.has_modeled_mutation {
        return None;
    }
    let (parent_scored_cols, scored_span) = (aln_stats.modeled_cols, aln_stats.modeled_span);
    let Some(fitness_scope) = super::domain_cover::resolve_explicit_parent_fitness_scope(
        inp.mature_residues.len(),
        parent_scored_cols,
        scored_span,
    ) else {
        let aligned_cov_pct = super::domain_cover::aligned_coverage_pct(
            parent_scored_cols,
            inp.mature_residues.len(),
        );
        return Some(FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference: anchor,
        });
    };
    let scope_inp = super::domain_cover::ParentDomainScopeInput {
        mature_residues: inp.mature_residues,
        mature_start_offset0: inp.mature_start_offset0,
        parent_residues: &parent.residues,
        fitness_scope,
        actual_scored_span: scored_span,
        scored_cols: parent_scored_cols,
        m1_exempt: slice.initiator_m1_exemption,
        summary_mutated_positions: summary.mutated_positions,
        summary_delta_e_total: summary.delta_e_total,
    };
    super::domain_cover::apply_parent_domain_scope_to_summary(&mut summary, &scope_inp, &anchor)
        .ok()?;
    summary.fitness_source = Some(FitnessSource::Pvvep3dOnly);
    if super::domain_cover::is_exact_wt_zero_point(&summary) {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    }
    let modeled_aligned_u16 = u16::try_from(parent_scored_cols).unwrap_or(u16::MAX);
    Some(FitnessEvalOutcome::scored_with_aligned_cols(
        summary,
        anchor,
        modeled_aligned_u16,
    ))
}

/// Evaluates standalone `Pvvep3dOnly` single-construct fitness when MSA abstained
/// (`NoCluster` / `ShallowClade` / `SyntheticOrEngineered` / `Abstained*`), preserving
/// glocal explicit-parent conditioning and zero unanchored WT false positives.
pub(crate) fn try_evaluate_pvvep_3d_only_fitness_outcome<S: VaultStorage>(
    inp: &Pvvep3dOnlyEvalInput<'_>,
    cache: &mut ChainVepCache,
) -> Option<FitnessEvalOutcome> {
    if !inp.vep_model.has_struct3d() {
        return None;
    }
    let active_3d = inp.p3d.active_3d_residues();
    if inp.mature_residues.is_empty()
        || active_3d.is_empty()
        || active_3d.len() != inp.p3d.atoms0.len()
        || inp.p3d.atoms0.len() > MAX_VEP_SEQ_LEN
    {
        return None;
    }
    if let Some(parent) = inp.explicit_parent {
        return evaluate_pvvep_3d_only_with_explicit_parent::<S>(inp, parent, active_3d, cache);
    }
    let template_acc = inp.p3d.resolved_3d.primary_accession.clone();
    let pair_id = compute_pairwise_indel_consistent_identity(inp.mature_residues, active_3d);
    let reference_pct_id = pair_id.pct_id_rounded_1dp();
    let template_coverage_frac =
        f32::from(pair_id.aligned_positions) / (inp.mature_residues.len() as f32);
    if pair_id.aligned_positions == 0
        || reference_pct_id < MIN_VEP_3D_ONLY_IDENTITY_PCT
        || template_coverage_frac < MIN_VEP_3D_ONLY_COVERAGE_FRAC
    {
        return None;
    }
    let anchor = ReferenceAnchor::StructureTemplate {
        template_acc: template_acc.clone(),
    };
    let is_exact_wt = inp.mature_residues == active_3d
        || (pair_id.total_mutated_positions == 0
            && usize::from(pair_id.aligned_positions) == active_3d.len());
    if is_exact_wt {
        let mut summary = build_exact_wt_vep_3d_only_summary(reference_pct_id, template_acc);
        summary.fitness_scope = Some(FitnessScope::WholeCargo);
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            summary,
            anchor,
            pair_id.aligned_positions,
        ));
    }
    if pair_id.total_mutated_positions > 0 {
        return Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id: reference_pct_id,
            reference: anchor,
        });
    }

    // Unanchored terminal-truncation-only subcase (`total_mutated_positions == 0 && aligned_positions
    // < active_3d.len()`): score via `PVVEP07` `UnifiedMdi` 3D-only so zero-point WT checks stay exact.
    let landscape = cache.get_or_build_landscape::<S>(&PvvepLandscapeRequest {
        model: inp.vep_model,
        ref_residues: active_3d,
        p3d: Some(inp.p3d),
        msa_ctx: None,
        allow_msa: false,
        allow_3d: true,
    })?;
    let mut summary =
        score_single_construct_on_landscape(&landscape, inp.mature_residues, template_acc)?.summary;
    summary.fitness_scope = Some(FitnessScope::WholeCargo);
    if super::domain_cover::is_exact_wt_zero_point(&summary) {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        summary.fitness_source = Some(FitnessSource::Pvvep3dOnly);
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            summary,
            anchor,
            pair_id.aligned_positions,
        ));
    }
    Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
        aligned_pct_id: summary.reference_pct_id,
        reference: anchor,
    })
}

/// Cohesive inputs for Stage-4 `ParentAnchored` `PVVEP07` batch leaderboard scoring.
pub(crate) struct PvvepBatchEvalInput<'a> {
    pub(crate) landscape: &'a PvvepProteinLandscape,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) seqs: &'a [String],
    pub(crate) expressed_parent_residues: Option<&'a [Residue]>,
    pub(crate) site_track: Option<&'a pvault_core::epistasis::PerResidue3dSiteTrack>,
    pub(crate) invalid_entry_indices: &'a [usize],
    pub(crate) explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
    pub(crate) is_explicit_parent_anchor: bool,
    pub(crate) hoisted_for_ultraconserved: Option<&'a HoistedClusterEpistasisTable>,
}

fn find_cargo_offset_in_expressed(expressed_opt: Option<&[Residue]>, cargo: &[Residue]) -> usize {
    let Some(exp) = expressed_opt else {
        return 0;
    };
    if exp.len() < cargo.len() || cargo.is_empty() {
        return 0;
    }
    exp.windows(cargo.len())
        .position(|w| w == cargo)
        .unwrap_or(0)
}

/// Normalizes a raw batch candidate into the cargo frame of `ref_res` by stripping matching
/// expressed-parent N/C wrappers first and then any non-homologous terminal engineering cassette
/// (`INV-BATCH-TAG-FRAME-1`).
fn normalize_batch_cand_to_cargo_frame<'a>(
    expressed_opt: Option<&[Residue]>,
    cargo_offset0: usize,
    ref_res: &[Residue],
    cand_res: &'a [Residue],
) -> &'a [Residue] {
    if let Some(exp) = expressed_opt
        && exp.len() > ref_res.len()
        && exp.get(cargo_offset0..cargo_offset0 + ref_res.len()) == Some(ref_res)
    {
        let n_prefix = &exp[..cargo_offset0];
        let c_suffix = &exp[cargo_offset0 + ref_res.len()..];
        let mut s = cand_res;
        if !n_prefix.is_empty() && s.len() > n_prefix.len() && s.starts_with(n_prefix) {
            s = &s[n_prefix.len()..];
        }
        if !c_suffix.is_empty() && s.len() > c_suffix.len() && s.ends_with(c_suffix) {
            s = &s[..s.len() - c_suffix.len()];
        }
        if s.len() != cand_res.len() {
            return strip_non_homologous_terminal_cassette_detailed(s, ref_res).slice;
        }
    }
    strip_non_homologous_terminal_cassette_detailed(cand_res, ref_res).slice
}

fn lookup_aligned_site_entry(
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    exp_pos1: ConstructPos1,
) -> Option<Residue3dSiteEntry> {
    let track = site_track?;
    let off = u16::try_from(site_track_offset0_aligned(
        track,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
    )?)
    .ok()?;
    let local1 = exp_pos1
        .get()
        .checked_sub(off)
        .and_then(ConstructPos1::new)?;
    track.get_1based(local1).copied()
}

fn record_sub_disulfide_site(
    disulfide_site: &mut Option<DisulfideBreakSite>,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    exp_pos1: ConstructPos1,
    wt: Residue,
    alt: Residue,
) {
    if disulfide_site.is_none()
        && lookup_aligned_site_entry(site_track, span, exp_pos1)
            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
    {
        *disulfide_site = Some(DisulfideBreakSite::Sub {
            ref_aa: wt,
            pos: exp_pos1,
            cand_aa: alt,
        });
    }
}

struct ResolvedBatchCandFrame<'a> {
    cand_cargo: &'a [Residue],
    explicit_cargo_pairs: Option<Vec<(u16, u16)>>,
    cassette_edit_positions: Vec<ConstructPos1>,
}

/// Collects sorted, deduplicated expressed-parent 1-based positions of edits occurring strictly
/// outside the cargo window `[cargo_offset0 .. cargo_offset0 + cargo_len)` from an exact
/// [`ExplicitParentEditAlignment`] (`INV-BATCH-TAG-FRAME-1`).
fn collect_cassette_edit_positions(
    edit_align: &ExplicitParentEditAlignment,
    expressed_parent: &[Residue],
    cand_res: &[Residue],
    cargo_offset0: usize,
    cargo_len: usize,
) -> Vec<ConstructPos1> {
    let cargo_end0 = cargo_offset0.saturating_add(cargo_len);
    if cargo_offset0 == 0 && cargo_end0 >= expressed_parent.len() {
        return Vec::new();
    }
    let mut positions: Vec<ConstructPos1> = Vec::new();
    let mut mapped_parent = vec![false; expressed_parent.len()];
    let mut prev_q: Option<usize> = None;
    for &(q_u16, p_u16) in &edit_align.cand_to_parent_pairs {
        let q = usize::from(q_u16);
        let p = usize::from(p_u16);
        if p < mapped_parent.len() {
            mapped_parent[p] = true;
        }
        let in_cassette = p < cargo_offset0 || p >= cargo_end0;
        if let Some(pq) = prev_q
            && q > pq + 1
            && (p <= cargo_offset0 || p > cargo_end0)
            && let Some(anchor) = ConstructPos1::try_from_usize(p.max(1))
        {
            positions.push(anchor);
        }
        if in_cassette
            && let (Some(&c_aa), Some(&p_aa)) = (cand_res.get(q), expressed_parent.get(p))
            && c_aa != p_aa
            && let Some(pos1) = ConstructPos1::try_from_usize(p + 1)
        {
            positions.push(pos1);
        }
        prev_q = Some(q);
    }
    for (p, &mapped) in mapped_parent.iter().enumerate() {
        if !mapped
            && (p < cargo_offset0 || p >= cargo_end0)
            && let Some(pos1) = ConstructPos1::try_from_usize(p + 1)
        {
            positions.push(pos1);
        }
    }
    positions.sort_unstable();
    positions.dedup();
    positions
}

fn resolve_batch_candidate_frame<'a>(
    inp: &PvvepBatchEvalInput<'_>,
    entry_idx: usize,
    track_span: SiteTrackFrameSpan,
    ref_res: &[Residue],
    cand_res: &'a [Residue],
) -> ResolvedBatchCandFrame<'a> {
    if let Some(edit_align) = inp.explicit_edits.and_then(|e| e.get(entry_idx))
        && edit_align.matches_lengths(track_span.raw_parent_len, cand_res.len())
    {
        let expressed_parent = inp.expressed_parent_residues.unwrap_or(ref_res);
        let cassette_edit_positions = collect_cassette_edit_positions(
            edit_align,
            expressed_parent,
            cand_res,
            track_span.cargo_offset0,
            ref_res.len(),
        );
        let mut pairs = Vec::new();
        let win_end0 = track_span.cargo_offset0.saturating_add(ref_res.len());
        if let Some(rebased) =
            edit_align.rebase_for_parent_window(track_span.cargo_offset0..win_end0, &mut pairs)
        {
            let cand_cargo = cand_res
                .get(rebased.cand_start0..rebased.cand_end0)
                .unwrap_or(&[]);
            return ResolvedBatchCandFrame {
                cand_cargo,
                explicit_cargo_pairs: Some(pairs),
                cassette_edit_positions,
            };
        }
        return ResolvedBatchCandFrame {
            cand_cargo: &[],
            explicit_cargo_pairs: Some(Vec::new()),
            cassette_edit_positions,
        };
    }
    let cand_cargo = normalize_batch_cand_to_cargo_frame(
        inp.expressed_parent_residues,
        track_span.cargo_offset0,
        ref_res,
        cand_res,
    );
    ResolvedBatchCandFrame {
        cand_cargo,
        explicit_cargo_pairs: None,
        cassette_edit_positions: Vec::new(),
    }
}

/// Collects strictly increasing 0-based `(cand_cargo_idx, ref_cargo_idx)` anchor pairs uniformly
/// from either `explicit_cargo_pairs` (`mutations`) or `FrameProjection` (`construct_seqs`),
/// guaranteeing `mutations` vs. `construct_seqs` parity (`INV-V60-AUDIT-INDEL-4`).
fn collect_aligned_anchor_pairs(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    explicit_cargo_pairs: Option<&[(u16, u16)]>,
) -> Vec<(usize, usize)> {
    let mut anchors = Vec::with_capacity(cand_cargo.len().min(ref_residues.len()));
    let mut next_q = 0usize;
    let mut next_p = 0usize;
    if let Some(pairs) = explicit_cargo_pairs {
        for &(q_u16, p_u16) in pairs {
            let (qi, pi) = (usize::from(q_u16), usize::from(p_u16));
            if qi < cand_cargo.len() && pi < ref_residues.len() && qi >= next_q && pi >= next_p {
                anchors.push((qi, pi));
                next_q = qi + 1;
                next_p = pi + 1;
            }
        }
    } else {
        let proj = FrameProjection::<Construct, Construct>::build(cand_cargo, ref_residues);
        for qi in 0..cand_cargo.len() {
            let Some(p0) = proj.project_raw_0based(qi) else {
                continue;
            };
            let pi = p0.as_usize();
            if pi < ref_residues.len() && qi >= next_q && pi >= next_p {
                anchors.push((qi, pi));
                next_q = qi + 1;
                next_p = pi + 1;
            }
        }
    }
    anchors
}

/// Decomposed per-event representation of an `IndelOrMixed` batch candidate: aligned cargo
/// substitutions (`subs`, scored jointly with full Potts/Hopfield epistasis) plus distinct
/// contiguous `(del_start, del_end, ins_residues)` gap edits (`INV-V60-AUDIT-INDEL-4`).
struct DecomposedBatchIndelEdits {
    subs: Vec<(usize, u8)>,
    gap_edits: Vec<(usize, usize, Vec<Residue>)>,
}

fn decompose_indel_or_mixed_edits(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    explicit_cargo_pairs: Option<&[(u16, u16)]>,
) -> DecomposedBatchIndelEdits {
    let anchors = collect_aligned_anchor_pairs(ref_residues, cand_cargo, explicit_cargo_pairs);
    let mut subs = Vec::new();
    let mut gap_edits = Vec::new();
    let mut prev_q_end = 0usize;
    let mut prev_p_end = 0usize;

    for (qi, pi) in anchors {
        if pi > prev_p_end || qi > prev_q_end {
            gap_edits.push((prev_p_end, pi, cand_cargo[prev_q_end..qi].to_vec()));
        }
        if cand_cargo[qi] != ref_residues[pi] {
            let alt_u8 = u8::try_from(cand_cargo[qi].as_usize()).unwrap_or(20);
            subs.push((pi, alt_u8));
        }
        prev_q_end = qi + 1;
        prev_p_end = pi + 1;
    }
    if ref_residues.len() > prev_p_end || cand_cargo.len() > prev_q_end {
        gap_edits.push((
            prev_p_end,
            ref_residues.len(),
            cand_cargo[prev_q_end..].to_vec(),
        ));
    }

    DecomposedBatchIndelEdits { subs, gap_edits }
}

fn collect_mutation_events_from_anchor_pairs(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    anchors: &[(usize, usize)],
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    events: &mut Vec<ConstructMutationEvent>,
    disulfide_site: &mut Option<DisulfideBreakSite>,
) {
    let mut ref_mapped = vec![false; ref_residues.len()];
    let mut prev_q: Option<usize> = None;
    let mut prev_p: Option<usize> = None;
    for &(qi, pi) in anchors {
        if qi >= cand_cargo.len() || pi >= ref_residues.len() {
            continue;
        }
        ref_mapped[pi] = true;
        match prev_q {
            None if qi > 0 => {
                if let Ok(after_pos1) = u16::try_from(span.cargo_offset0.saturating_add(pi)) {
                    events.push(ConstructMutationEvent::InsJunction {
                        after_pos1,
                        inserted_len: u16::try_from(qi).unwrap_or(u16::MAX),
                    });
                }
            }
            Some(pq) if qi > pq + 1 => {
                if let Ok(after_pos1) = u16::try_from(span.cargo_offset0.saturating_add(pi)) {
                    events.push(ConstructMutationEvent::InsJunction {
                        after_pos1,
                        inserted_len: u16::try_from(qi - pq - 1).unwrap_or(u16::MAX),
                    });
                }
            }
            _ => {}
        }
        let q_aa = cand_cargo[qi];
        if q_aa != ref_residues[pi]
            && let Some(exp_pos1) =
                ConstructPos1::try_from_usize(span.cargo_offset0.saturating_add(pi + 1))
        {
            events.push(ConstructMutationEvent::Sub { pos1: exp_pos1 });
            record_sub_disulfide_site(
                disulfide_site,
                site_track,
                span,
                exp_pos1,
                ref_residues[pi],
                q_aa,
            );
        }
        prev_q = Some(qi);
        prev_p = Some(pi);
    }
    match (prev_q, prev_p) {
        (Some(lq), Some(lp)) if lq + 1 < cand_cargo.len() => {
            if let Ok(after_pos1) = u16::try_from(span.cargo_offset0.saturating_add(lp + 1)) {
                events.push(ConstructMutationEvent::InsJunction {
                    after_pos1,
                    inserted_len: u16::try_from(cand_cargo.len() - (lq + 1)).unwrap_or(u16::MAX),
                });
            }
        }
        (None, None) if !cand_cargo.is_empty() => {
            if let Ok(after_pos1) = u16::try_from(span.cargo_offset0) {
                events.push(ConstructMutationEvent::InsJunction {
                    after_pos1,
                    inserted_len: u16::try_from(cand_cargo.len()).unwrap_or(u16::MAX),
                });
            }
        }
        _ => {}
    }
    let mut i = 0usize;
    while i < ref_mapped.len() {
        if ref_mapped[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < ref_mapped.len() && !ref_mapped[i] {
            i += 1;
        }
        if let Ok(start1) = u16::try_from(span.cargo_offset0.saturating_add(start + 1))
            && let Ok(end1) = u16::try_from(span.cargo_offset0.saturating_add(i))
            && start1 <= end1
        {
            events.push(ConstructMutationEvent::DelSpan { start1, end1 });
            if disulfide_site.is_none()
                && (start1..=end1).any(|p| {
                    ConstructPos1::new(p).is_some_and(|exp_pos1| {
                        lookup_aligned_site_entry(site_track, span, exp_pos1)
                            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
                    })
                })
                && let Some(del_span) = ConstructSpan1::from_raw_1based(start1, end1)
            {
                *disulfide_site = Some(DisulfideBreakSite::DelSpan { span: del_span });
            }
        }
    }
}

/// Emits mutation events in **expressed-parent 1-based coordinates** (`1..=span.raw_parent_len`),
/// resolves the first broken 3D disulfide site using frame-checked track alignment, and counts
/// distinct broken intra-chain disulfides via canonical
/// [`count_distinct_broken_intrachain_disulfides_aligned`] (`INV-TRUST-DISULFIDE-LOCK-1`,
/// `INV-W8-3`).
fn collect_mutation_events_and_disulfide_site(
    ref_residues: &[Residue],
    cand_cargo: &[Residue],
    explicit_cargo_pairs: Option<&[(u16, u16)]>,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
) -> (Vec<ConstructMutationEvent>, Option<DisulfideBreakSite>, u16) {
    let mut events = Vec::new();
    let mut disulfide_site: Option<DisulfideBreakSite> = None;
    if explicit_cargo_pairs.is_some() || ref_residues.len() != cand_cargo.len() {
        let anchors = collect_aligned_anchor_pairs(ref_residues, cand_cargo, explicit_cargo_pairs);
        collect_mutation_events_from_anchor_pairs(
            ref_residues,
            cand_cargo,
            &anchors,
            site_track,
            span,
            &mut events,
            &mut disulfide_site,
        );
    } else {
        for (idx, (&wt, &alt)) in ref_residues.iter().zip(cand_cargo).enumerate() {
            if wt != alt
                && let Some(exp_pos1) =
                    ConstructPos1::try_from_usize(span.cargo_offset0.saturating_add(idx + 1))
            {
                events.push(ConstructMutationEvent::Sub { pos1: exp_pos1 });
                record_sub_disulfide_site(&mut disulfide_site, site_track, span, exp_pos1, wt, alt);
            }
        }
    }
    let broken_disulfides = site_track.map_or(0, |track| {
        count_distinct_broken_intrachain_disulfides_aligned(
            track,
            &events,
            span.raw_parent_len,
            span.cargo_offset0,
            span.cargo_len,
        )
    });
    (events, disulfide_site, broken_disulfides)
}

/// Single-source-of-truth ultraconserved violation counter across both substitution and indel
/// (`DelSpan { start1, end1 }`) batch VEP scoring paths (`INV-W10-5`).
pub(crate) fn count_ultraconserved_del_span_violations(
    events: &[ConstructMutationEvent],
    cargo_offset0: usize,
    ref_len: usize,
    is_ultraconserved_cargo_pos: impl Fn(usize) -> bool,
) -> u16 {
    let mut count = 0u16;
    for ev in events {
        let ConstructMutationEvent::DelSpan { start1, end1 } = *ev else {
            continue;
        };
        if start1 == 0 || end1 < start1 {
            continue;
        }
        let s0 = usize::from(start1).saturating_sub(1);
        let e0 = usize::from(end1).saturating_sub(1);
        for exp0 in s0..=e0 {
            let Some(cargo_pos) = exp0.checked_sub(cargo_offset0) else {
                continue;
            };
            if cargo_pos < ref_len && is_ultraconserved_cargo_pos(cargo_pos) {
                count = count.saturating_add(1);
            }
        }
    }
    count
}

fn count_ultraconserved_violations(
    ctx: &BatchEntrySharedCtx<'_>,
    substitutions: &[(usize, u8)],
    events: &[ConstructMutationEvent],
) -> u16 {
    let Some(table) = ctx.inp.hoisted_for_ultraconserved else {
        return 0;
    };
    let landscape = ctx.inp.landscape;
    let ref_residues = &landscape.ref_residues;
    let ref_to_col = ctx.ref_to_col;
    let mut count = 0u16;
    for &(pos, alt_u8) in substitutions {
        let Some(col) = ref_to_col.get(pos).copied().flatten() else {
            continue;
        };
        if pos >= ref_residues.len() {
            continue;
        }
        let Some(alt_aa) = Residue::from_u8(alt_u8) else {
            continue;
        };
        if table
            .ultraconserved_flags
            .get(col)
            .copied()
            .unwrap_or(false)
            && alt_aa
                != table
                    .dominant_residues
                    .get(col)
                    .copied()
                    .unwrap_or(ref_residues[pos])
        {
            count = count.saturating_add(1);
        }
    }
    let cargo_offset0 = ctx.track_span.cargo_offset0;
    let ref_len = ref_residues.len();
    let cargo_end0 = cargo_offset0.saturating_add(ref_len);
    let is_terminal_unmodeled_3d_del_pos = |cargo_pos: usize| -> bool {
        if landscape.fitness_source != FitnessSource::PvvepDual3dEvo
            || !landscape.is_site_unmodeled_3d(cargo_pos)
        {
            return false;
        }
        events.iter().any(|ev| {
            let ConstructMutationEvent::DelSpan { start1, end1 } = *ev else {
                return false;
            };
            if start1 == 0 || end1 < start1 {
                return false;
            }
            let s0 = usize::from(start1).saturating_sub(1);
            let e0 = usize::from(end1).saturating_sub(1);
            if e0 < cargo_offset0 || s0 >= cargo_end0 {
                return false;
            }
            let s_cargo = s0.saturating_sub(cargo_offset0);
            let e_cargo = e0
                .saturating_sub(cargo_offset0)
                .min(ref_len.saturating_sub(1));
            let touches_terminus = s_cargo == 0 || e_cargo + 1 >= ref_len;
            touches_terminus && (s_cargo..=e_cargo).contains(&cargo_pos)
        })
    };
    let del_count =
        count_ultraconserved_del_span_violations(events, cargo_offset0, ref_len, |cargo_pos| {
            !is_terminal_unmodeled_3d_del_pos(cargo_pos)
                && ref_to_col
                    .get(cargo_pos)
                    .copied()
                    .flatten()
                    .is_some_and(|col| {
                        table
                            .ultraconserved_flags
                            .get(col)
                            .copied()
                            .unwrap_or(false)
                    })
        });
    count.saturating_add(del_count)
}

fn should_route_batch_to_divergent_ortholog(
    inp: &PvvepBatchEvalInput<'_>,
    cargo_offset0: usize,
    parsed_seqs: &[Option<(String, Vec<Residue>)>],
) -> bool {
    if inp.is_explicit_parent_anchor
        || inp
            .hoisted_for_ultraconserved
            .is_none_or(|h| h.sampled_rows < 2)
    {
        return false;
    }
    let ref_res = &inp.landscape.ref_residues;
    let mut valid_count = 0usize;
    let mut divergent_count = 0usize;
    for item in parsed_seqs.iter().flatten() {
        if item.1.is_empty()
            || pvault_core::biophysics::evaluate_nucleotide_like_sequence(&item.1).is_some()
        {
            continue;
        }
        valid_count += 1;
        let cand_cargo = normalize_batch_cand_to_cargo_frame(
            inp.expressed_parent_residues,
            cargo_offset0,
            ref_res,
            &item.1,
        );
        let pair_id = compute_pairwise_indel_consistent_identity(cand_cargo, ref_res);
        if pair_id.aligned_positions == 0
            || pair_id.pct_id_rounded_1dp() < MIN_CONTEXTUAL_BATCH_PARENT_ID_PCT
        {
            divergent_count += 1;
        }
    }
    valid_count > 0 && divergent_count.saturating_mul(2) >= valid_count
}

fn outlier_batch_entry(
    construct_idx: u16,
    construct_label: String,
    kind: BatchOutlierKind,
) -> ConstructBatchRankEntry {
    unscored_batch_rank_entry(UnscoredBatchEntrySpec {
        construct_idx,
        construct_label,
        status: BatchVariantStatus::Outlier(kind),
        mutated_sites: 0,
        ultraconserved_violations: 0,
        unscored_positions: Vec::new(),
        delta_mass_da: None,
        unmodeled_3d_sites: Vec::new(),
        has_outside_primary_3d_domain: false,
        has_template_mismatch_abstained: false,
        site_annotation: pvault_core::epistasis::BatchSiteAnnotation::default(),
    })
}

fn classify_batch_candidate_outlier(
    raw_cand: &[Residue],
    cand_cargo: &[Residue],
    ref_res: &[Residue],
    min_aligned_cols: usize,
) -> Option<BatchOutlierKind> {
    if raw_cand.is_empty() {
        return Some(BatchOutlierKind::EmptySequence);
    }
    if pvault_core::biophysics::evaluate_nucleotide_like_sequence(raw_cand).is_some() {
        return Some(BatchOutlierKind::NucleotideLike);
    }
    if cand_cargo.is_empty() {
        return Some(BatchOutlierKind::UnalignedOutlier);
    }
    let pair_id = compute_pairwise_indel_consistent_identity(cand_cargo, ref_res);
    if usize::from(pair_id.aligned_positions) < min_aligned_cols
        || pair_id.pct_id_rounded_1dp() < MIN_BATCH_CLADE_HOMOLOGY_PCT
    {
        return Some(BatchOutlierKind::UnalignedOutlier);
    }
    None
}

/// Evaluates a `ParentAnchored` batch construct leaderboard (`<= 256` variants) against a single
/// cached [`PvvepProteinLandscape`], returning `Ok(None)` cleanly when an unanchored batch is
/// `DivergentOrtholog` so the caller routes to clade-level analytical MSA scoring.
pub(crate) fn evaluate_pvvep_batch_leaderboard(
    inp: &PvvepBatchEvalInput<'_>,
) -> anyhow::Result<Option<(BatchLeaderboardMeta, Vec<ConstructBatchRankEntry>)>> {
    validate_batch_construct_seqs(inp.seqs)?;

    let mut parsed_entries: Vec<Option<(String, Vec<Residue>)>> =
        Vec::with_capacity(inp.seqs.len());
    for (idx, raw) in inp.seqs.iter().enumerate() {
        if inp.invalid_entry_indices.binary_search(&idx).is_ok() {
            parsed_entries.push(None);
        } else {
            let (label, residues) = parse_labeled_construct_sequence_tolerant(raw, idx)?;
            parsed_entries.push(Some((label, residues)));
        }
    }

    let landscape = inp.landscape;
    let ref_res = &landscape.ref_residues;
    let cargo_offset0 = find_cargo_offset_in_expressed(inp.expressed_parent_residues, ref_res);
    if should_route_batch_to_divergent_ortholog(inp, cargo_offset0, &parsed_entries) {
        return Ok(None);
    }

    let raw_parent_len = inp
        .expressed_parent_residues
        .map_or(ref_res.len(), <[Residue]>::len);
    let track_span = SiteTrackFrameSpan {
        raw_parent_len,
        cargo_offset0,
        cargo_len: ref_res.len(),
    };
    let disulfide_redox = DisulfideRedoxState::from_oxidizing(
        inp.query.intent != pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
    );
    let ref_to_col = inp
        .hoisted_for_ultraconserved
        .map_or_default(|h| project_ref_to_centroid_cols(ref_res, &h.centroid_residues));
    let entry_ctx = BatchEntrySharedCtx {
        inp,
        track_span,
        ref_to_col: &ref_to_col,
        parent_mono_da: monoisotopic_mass_da_for_residues(
            inp.expressed_parent_residues.unwrap_or(ref_res),
        ),
        disulfide_redox,
        min_aligned_cols: usize::from(min_batch_aligned_cols(ref_res.len())),
    };
    let mut entries = Vec::with_capacity(inp.seqs.len());
    for (idx, parsed_opt) in parsed_entries.into_iter().enumerate() {
        entries.push(evaluate_one_batch_candidate(&entry_ctx, idx, parsed_opt));
    }

    sort_and_rank_batch_entries(&mut entries);
    let multi_mutant_mode =
        detect_batch_multi_mutant_mode(&entries, landscape.has_evo() || landscape.has_3d());
    let meta = BatchLeaderboardMeta {
        ranking_mode: BatchRankingMode::ParentAnchored,
        fitness_source: landscape.fitness_source,
        msa_neff: Some(landscape.neff),
        vep_model: Some(landscape.vep_model_label.clone()),
        multi_mutant_mode,
        epistemic_note: BatchLeaderboardMeta::build_epistemic_note(
            landscape.fitness_source,
            &entries,
        ),
    };
    Ok(Some((meta, entries)))
}

fn evaluate_one_batch_candidate(
    ctx: &BatchEntrySharedCtx<'_>,
    idx: usize,
    parsed_opt: Option<(String, Vec<Residue>)>,
) -> ConstructBatchRankEntry {
    let construct_idx = u16::try_from(idx).unwrap_or(u16::MAX);
    let Some((label, cand_res)) = parsed_opt else {
        return outlier_batch_entry(
            construct_idx,
            format!("variant_{}", idx + 1),
            BatchOutlierKind::InvalidSequenceInput,
        );
    };
    let ref_res = &ctx.inp.landscape.ref_residues;
    let resolved = resolve_batch_candidate_frame(ctx.inp, idx, ctx.track_span, ref_res, &cand_res);
    if let Some(outlier_kind) = classify_batch_candidate_outlier(
        &cand_res,
        resolved.cand_cargo,
        ref_res,
        ctx.min_aligned_cols,
    ) {
        return outlier_batch_entry(construct_idx, label, outlier_kind);
    }

    let (events, disulfide_break_site, broken_disulfides) =
        collect_mutation_events_and_disulfide_site(
            ref_res,
            resolved.cand_cargo,
            resolved.explicit_cargo_pairs.as_deref(),
            ctx.inp.site_track,
            ctx.track_span,
        );
    let delta_mass_da = compute_cand_delta_mass_da_with_redox(
        &cand_res,
        ctx.parent_mono_da,
        broken_disulfides,
        ctx.disulfide_redox,
    );
    score_single_batch_entry(
        ctx,
        BatchCandidateView {
            construct_idx,
            construct_label: label,
            cand_res: resolved.cand_cargo,
            events: &events,
            explicit_cargo_pairs: resolved.explicit_cargo_pairs.as_deref(),
            cassette_edit_positions: &resolved.cassette_edit_positions,
            disulfide_break_site,
            delta_mass_da,
        },
    )
}

struct BatchEntrySharedCtx<'a> {
    inp: &'a PvvepBatchEvalInput<'a>,
    track_span: SiteTrackFrameSpan,
    ref_to_col: &'a [Option<usize>],
    parent_mono_da: Option<f64>,
    disulfide_redox: DisulfideRedoxState,
    min_aligned_cols: usize,
}

struct BatchCandidateView<'a> {
    construct_idx: u16,
    construct_label: String,
    cand_res: &'a [Residue],
    events: &'a [ConstructMutationEvent],
    explicit_cargo_pairs: Option<&'a [(u16, u16)]>,
    cassette_edit_positions: &'a [ConstructPos1],
    disulfide_break_site: Option<DisulfideBreakSite>,
    delta_mass_da: Option<f64>,
}

fn classify_batch_candidate_edits(
    cand: &BatchCandidateView<'_>,
    ref_residues: &[Residue],
) -> PairwiseEditClassification {
    let has_indel = cand.events.iter().any(|ev| {
        matches!(
            ev,
            ConstructMutationEvent::DelSpan { .. } | ConstructMutationEvent::InsJunction { .. }
        )
    });
    if has_indel || cand.cand_res.len() != ref_residues.len() {
        let mutated_positions: u16 = cand
            .events
            .iter()
            .map(|ev| match *ev {
                ConstructMutationEvent::Sub { .. } => 1u16,
                ConstructMutationEvent::DelSpan { start1, end1 } => {
                    end1.saturating_sub(start1).saturating_add(1)
                }
                ConstructMutationEvent::InsJunction { inserted_len, .. } => inserted_len,
            })
            .fold(0u16, u16::saturating_add)
            .max(1);
        return PairwiseEditClassification::IndelOrMixed { mutated_positions };
    }
    classify_pairwise_edits(cand.cand_res, ref_residues)
}

fn score_single_batch_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    match classify_batch_candidate_edits(&cand, &landscape.ref_residues) {
        PairwiseEditClassification::ExactWt => {
            // Cassette-only mutations (zero cargo edits, >= 1 outside-cargo edit) MUST report
            // `UnscoredOutsideCoverage` with expressed-frame `unscored_positions`, never false WT.
            if !cand.cassette_edit_positions.is_empty() {
                return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
                    construct_idx: cand.construct_idx,
                    construct_label: cand.construct_label,
                    status: BatchVariantStatus::UnscoredOutsideCoverage,
                    mutated_sites: u16::try_from(cand.cassette_edit_positions.len())
                        .unwrap_or(u16::MAX),
                    ultraconserved_violations: 0,
                    unscored_positions: cand.cassette_edit_positions.to_vec(),
                    delta_mass_da: cand.delta_mass_da,
                    unmodeled_3d_sites: Vec::new(),
                    has_outside_primary_3d_domain: false,
                    has_template_mismatch_abstained: false,
                    site_annotation: pvault_core::epistasis::BatchSiteAnnotation::default(),
                });
            }
            scored_batch_rank_entry(ScoredBatchEntrySpec {
                construct_idx: cand.construct_idx,
                construct_label: cand.construct_label,
                ranking_mode: BatchRankingMode::ParentAnchored,
                mutated_sites: 0,
                scored_edit_count: 0,
                scores: ParentAnchoredAxisScores {
                    msa_delta_e: landscape.has_evo().then_some(0.0),
                    delta_e_epistatic: Some(0.0),
                    struct3d_delta_e: landscape.has_3d().then_some(0.0),
                    composite_score: Some(0.0),
                },
                ultraconserved_violations: 0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                unscored_positions: Vec::new(),
                primary_edit: None,
                disulfide_break_site: None,
                disulfide_break_individual_score: None,
                site_annotation: pvault_core::epistasis::BatchSiteAnnotation::default(),
                delta_mass_da: cand.delta_mass_da,
                unmodeled_3d_sites: Vec::new(),
                has_outside_primary_3d_domain: false,
                has_template_mismatch_abstained: false,
            })
        }
        PairwiseEditClassification::PureSubstitutions(muts) => {
            score_batch_substitution_entry(ctx, cand, &muts)
        }
        PairwiseEditClassification::IndelOrMixed { mutated_positions } => {
            score_batch_indel_entry(ctx, cand, mutated_positions)
        }
    }
}

/// Applies apo-barrel 3D abstention for batch substitutions whose mutated sites all disrupt a
/// `COVALENT_PTM_CHROMOPHORE` triad (`INV-W11B-GFP-TRIAD-GUARD-4`):
/// - When Evo/MSA is active & finite, clears `struct3d_delta_e` to `None` and restores exact
///   unblended `delta_e_indep + delta_e_epistatic == delta_e_total` so triad-breaking mutations
///   (`Y66A`, `G67A`) retain strongly deleterious ranking and returns `true`.
/// - When Evo/MSA is absent (`Pvvep3dOnly`), returns `false` so the caller fails closed to
///   `UnscoredOutsideCoverage` without leaking a rejected apo-barrel 3D score.
#[must_use]
fn apply_batch_chromophore_triad_abstention(scored: &mut LandscapeSubScore) -> bool {
    if let (Some(evo_indep), Some(evo_tot)) = (
        scored.evo_indep_bits.filter(|v| v.is_finite()),
        scored.evo_total_bits.filter(|v| v.is_finite()),
    ) {
        scored.struct3d_delta_e = None;
        scored.delta_e_indep = evo_indep;
        scored.delta_e_epistatic =
            PvvepProteinLandscape::f64_to_clean_f32(f64::from(evo_tot) - f64::from(evo_indep));
        scored.delta_e_total = evo_tot;
        true
    } else {
        false
    }
}

fn collect_sorted_batch_unscored_positions(
    cassette_edit_positions: &[ConstructPos1],
    cargo_offset0: usize,
    muts: impl Iterator<Item = usize>,
) -> Vec<ConstructPos1> {
    let mut unscored_positions: Vec<ConstructPos1> = cassette_edit_positions.to_vec();
    unscored_positions
        .extend(muts.filter_map(|p| ConstructPos1::try_from_usize(cargo_offset0 + p + 1)));
    unscored_positions.sort_unstable();
    unscored_positions.dedup();
    unscored_positions
}

fn score_batch_sub_with_chromophore_guard(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: &BatchCandidateView<'_>,
    muts: &[(usize, u8)],
    guards: EffectClassStructuralGuards,
    triad_mode: ChromophoreTriadCheckMode<'_>,
) -> Option<LandscapeSubScore> {
    let all_muts_disrupt_chromophore =
        batch_events_all_disrupt_chromophore(ctx, cand, guards, triad_mode);
    ctx.inp
        .landscape
        .score_substitutions(muts)
        .and_then(|mut s| {
            if all_muts_disrupt_chromophore && !apply_batch_chromophore_triad_abstention(&mut s) {
                return None;
            }
            Some(s)
        })
}

/// Closed 1-byte per-site 3D coverage classifier (`INV-W13-OUTSIDE-PRIMARY-3D-5`, `A5`):
/// distinguishes residues scored in the primary `PVVEP07` 3D landscape, residues modeled by a
/// secondary projected domain (e.g., `TP53` tetramerization helix `1C26_A` while `PVVEP07` scores
/// DBD `5MCT_A`), and true unmodeled backbone/IDR gaps (e.g., `TP53 P72R`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Site3dCoverageState {
    Primary3dScored = 1,
    SecondaryProjected3dDomain = 2,
    UnmodeledBackboneGap = 3,
}

const _: () = assert!(core::mem::size_of::<Site3dCoverageState>() == 1);

#[inline]
#[must_use]
fn classify_site_3d_coverage_state(
    landscape: &PvvepProteinLandscape,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    cargo_offset0: usize,
    cargo_pos0: usize,
) -> Site3dCoverageState {
    if !landscape.has_3d() || landscape.is_site_covered_by_3d(cargo_pos0) {
        return Site3dCoverageState::Primary3dScored;
    }
    let exp0 = cargo_offset0.saturating_add(cargo_pos0);
    if site_track.is_some_and(|t| t.has_modeled_3d_at_0based(exp0)) {
        Site3dCoverageState::SecondaryProjected3dDomain
    } else {
        Site3dCoverageState::UnmodeledBackboneGap
    }
}

struct Batch3dSiteCoveragePartition {
    unmodeled_3d_sites: Vec<ConstructPos1>,
    has_outside_primary_3d_domain: bool,
}

fn partition_batch_3d_coverage_sites(
    landscape: &PvvepProteinLandscape,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    cargo_offset0: usize,
    muts: &[(usize, u8)],
) -> Batch3dSiteCoveragePartition {
    if !landscape.has_3d() {
        return Batch3dSiteCoveragePartition {
            unmodeled_3d_sites: Vec::new(),
            has_outside_primary_3d_domain: false,
        };
    }
    let mut unmodeled_3d_sites = Vec::new();
    let mut has_outside_primary_3d_domain = false;
    for &(p, _) in muts {
        match classify_site_3d_coverage_state(landscape, site_track, cargo_offset0, p) {
            Site3dCoverageState::Primary3dScored => {}
            Site3dCoverageState::SecondaryProjected3dDomain => {
                has_outside_primary_3d_domain = true;
            }
            Site3dCoverageState::UnmodeledBackboneGap => {
                if let Some(pos1) = ConstructPos1::try_from_usize(cargo_offset0 + p + 1) {
                    unmodeled_3d_sites.push(pos1);
                }
            }
        }
    }
    Batch3dSiteCoveragePartition {
        unmodeled_3d_sites,
        has_outside_primary_3d_domain,
    }
}

fn build_unscored_batch_sub_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
    muts: &[(usize, u8)],
    total_mutated_sites: u16,
    ultra_viol: u16,
    coverage: Batch3dSiteCoveragePartition,
    site_annotation: pvault_core::epistasis::BatchSiteAnnotation,
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    let unscored_positions = collect_sorted_batch_unscored_positions(
        cand.cassette_edit_positions,
        ctx.track_span.cargo_offset0,
        muts.iter().map(|&(p, _)| p),
    );
    unscored_batch_rank_entry(UnscoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        status: BatchVariantStatus::UnscoredOutsideCoverage,
        mutated_sites: total_mutated_sites,
        ultraconserved_violations: ultra_viol,
        unscored_positions,
        delta_mass_da: cand.delta_mass_da,
        unmodeled_3d_sites: coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: muts
            .iter()
            .any(|&(p, _)| landscape.is_site_template_mismatch(p)),
        site_annotation,
    })
}

#[inline]
fn classify_batch_sub_effect_class(
    landscape: &PvvepProteinLandscape,
    scored: &LandscapeSubScore,
    base_guards: EffectClassStructuralGuards,
    has_unmodeled_3d_sites: bool,
) -> MutationalEffectClass {
    let guards =
        if landscape.fitness_source == FitnessSource::PvvepDual3dEvo && has_unmodeled_3d_sites {
            base_guards.with_unmodeled_3d_gap()
        } else {
            base_guards
        };
    MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: scored.delta_e_total,
        msa_total_delta_e: scored.evo_total_bits,
        struct3d_delta_e: scored.struct3d_delta_e,
        fitness_source: landscape.fitness_source,
        guards,
    })
}

fn score_batch_substitution_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
    muts: &[(usize, u8)],
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    let ref_res = &landscape.ref_residues;
    let total_mutated_sites = u16::try_from(
        muts.len()
            .saturating_add(cand.cassette_edit_positions.len()),
    )
    .unwrap_or(u16::MAX);
    let triad_mode = ChromophoreTriadCheckMode::BatchParentTrack {
        parent_cargo_residues: ref_res,
        cargo_offset0: ctx.track_span.cargo_offset0,
        cargo_subs: muts,
    };
    let site_annotation = resolve_batch_site_annotation_with_chromophore(
        ctx.inp.site_track,
        cand.events,
        total_mutated_sites,
        ctx.track_span,
        triad_mode,
    );
    let coverage = partition_batch_3d_coverage_sites(
        landscape,
        ctx.inp.site_track,
        ctx.track_span.cargo_offset0,
        muts,
    );
    let ultra_viol = count_ultraconserved_violations(ctx, muts, &[]);
    let Some(scored) = score_batch_sub_with_chromophore_guard(
        ctx,
        &cand,
        muts,
        site_annotation.guards,
        triad_mode,
    ) else {
        return build_unscored_batch_sub_entry(
            ctx,
            cand,
            muts,
            total_mutated_sites,
            ultra_viol,
            coverage,
            site_annotation,
        );
    };
    let unscored_positions = collect_sorted_batch_unscored_positions(
        cand.cassette_edit_positions,
        ctx.track_span.cargo_offset0,
        muts.iter()
            .filter(|&&(p, _)| !landscape.can_score_site(p))
            .map(|&(p, _)| p),
    );
    let scored_edit_count = total_mutated_sites
        .saturating_sub(u16::try_from(unscored_positions.len()).unwrap_or(u16::MAX));
    let effect_class = classify_batch_sub_effect_class(
        landscape,
        &scored,
        site_annotation.guards,
        !coverage.unmodeled_3d_sites.is_empty(),
    );
    let (primary_edit, worst_sub_disulfide) = select_batch_substitution_primary_edit(
        landscape,
        ref_res,
        ctx.inp.site_track,
        ctx.track_span,
        muts,
        &scored,
    );
    let (disulfide_break_site, disulfide_break_individual_score) = worst_sub_disulfide
        .map_or((cand.disulfide_break_site, None), |(s, d)| {
            (Some(s), Some(d))
        });
    scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        ranking_mode: BatchRankingMode::ParentAnchored,
        mutated_sites: total_mutated_sites,
        scored_edit_count,
        scores: ParentAnchoredAxisScores {
            msa_delta_e: scored.evo_indep_bits,
            delta_e_epistatic: Some(scored.delta_e_epistatic),
            struct3d_delta_e: scored.struct3d_delta_e,
            composite_score: Some(scored.delta_e_total),
        },
        ultraconserved_violations: ultra_viol,
        effect_class: Some(effect_class),
        unscored_positions,
        primary_edit,
        disulfide_break_site,
        disulfide_break_individual_score,
        site_annotation,
        delta_mass_da: cand.delta_mass_da,
        unmodeled_3d_sites: coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: scored.has_template_mismatch_abstained,
    })
}

/// Selects the canonical `primary_edit` and worst individual SS-break substitution (if any) for
/// single- and multi-mutant `ParentAnchored` batch substitutions (`INV-W4C-PRIMARY-EDIT-4`,
/// `INV-VEP-CALIBRATION-UNITS-1`, `INV-W12-UNANCHORED-AND-VEP-HONESTY-6`):
/// - Single substitution: uses the variant's exact unit-homogeneous display score (`struct3d_delta_e`
///   in nats under `Pvvep3dOnly`, `delta_e_total` in bits otherwise).
/// - Multi-mutant (`>= 2` edits): evaluates each individual substitution through polarity-aware
///   [`PrimaryEditTracker::resolve_for_combined`] so beneficial multi-mutants (e.g., eGFP
///   `F64L:S65T`) attribute the strongest positive driver while deleterious multi-mutants attribute
///   the worst negative driver, AND tracks the worst individual SS-break site with its own single-
///   edit display score (e.g., TEM-1 `C75A:C121A` -> `C121A` with its own score, never the combined
///   double-mutant total).
fn select_batch_substitution_primary_edit(
    landscape: &PvvepProteinLandscape,
    ref_res: &[Residue],
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    muts: &[(usize, u8)],
    combined: &LandscapeSubScore,
) -> (
    Option<PrimaryEditCandidate>,
    Option<(DisulfideBreakSite, f32)>,
) {
    let style = if landscape.fitness_source == FitnessSource::Pvvep3dOnly {
        PrimaryEditSubStyle::Struct3dOnlyNats
    } else {
        PrimaryEditSubStyle::Bits
    };
    let display_for = |score: &LandscapeSubScore| -> f32 {
        if style == PrimaryEditSubStyle::Struct3dOnlyNats {
            score.struct3d_delta_e.unwrap_or(score.delta_e_total)
        } else {
            score.delta_e_total
        }
    };
    if let &[first] = muts {
        let (pos, alt_u8) = first;
        let Some(pos1) = ConstructPos1::try_from_usize(span.cargo_offset0 + pos + 1) else {
            return (None, None);
        };
        let Some(alt) = Residue::from_u8(alt_u8) else {
            return (None, None);
        };
        let disp = display_for(combined);
        let ss_site = lookup_aligned_site_entry(site_track, span, pos1)
            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
            .then_some((
                DisulfideBreakSite::Sub {
                    ref_aa: ref_res[pos],
                    pos: pos1,
                    cand_aa: alt,
                },
                disp,
            ));
        return (
            Some(PrimaryEditCandidate::Substitution {
                ref_aa: ref_res[pos],
                pos: pos1,
                cand_aa: alt,
                score_bits: combined.delta_e_total,
                display_score: disp,
                style,
            }),
            ss_site,
        );
    }
    let mut tracker = PrimaryEditTracker::default();
    let mut worst_ss: Option<(DisulfideBreakSite, f32, f32)> = None;
    for &(pos, alt_u8) in muts {
        let Some(pos1) = ConstructPos1::try_from_usize(span.cargo_offset0 + pos + 1) else {
            continue;
        };
        let Some(alt) = Residue::from_u8(alt_u8) else {
            continue;
        };
        let Some(mut site) = landscape.score_substitutions(&[(pos, alt_u8)]) else {
            continue;
        };
        if combined.struct3d_delta_e.is_none()
            && landscape.has_3d()
            && let (Some(evo_indep), Some(evo_tot)) = (
                site.evo_indep_bits.filter(|v| v.is_finite()),
                site.evo_total_bits.filter(|v| v.is_finite()),
            )
        {
            site.struct3d_delta_e = None;
            site.delta_e_indep = evo_indep;
            site.delta_e_epistatic =
                PvvepProteinLandscape::f64_to_clean_f32(f64::from(evo_tot) - f64::from(evo_indep));
            site.delta_e_total = evo_tot;
        }
        let disp = display_for(&site);
        if lookup_aligned_site_entry(site_track, span, pos1)
            .is_some_and(|e| e.flags.contains(Site1dFlags::DISULFIDE))
        {
            let cand_ss = DisulfideBreakSite::Sub {
                ref_aa: ref_res[pos],
                pos: pos1,
                cand_aa: alt,
            };
            let replace_ss = worst_ss
                .as_ref()
                .is_none_or(|(_, prev_bits, _)| site.delta_e_total.total_cmp(prev_bits).is_lt());
            if replace_ss {
                worst_ss = Some((cand_ss, site.delta_e_total, disp));
            }
        }
        tracker.observe(PrimaryEditCandidate::Substitution {
            ref_aa: ref_res[pos],
            pos: pos1,
            cand_aa: alt,
            score_bits: site.delta_e_total,
            display_score: disp,
            style,
        });
    }
    (
        tracker.resolve_for_combined(combined.delta_e_total),
        worst_ss.map(|(s, _, disp)| (s, disp)),
    )
}

fn extend_batch_3d_coverage_with_indel_events(
    landscape: &PvvepProteinLandscape,
    site_track: Option<&pvault_core::epistasis::PerResidue3dSiteTrack>,
    cargo_offset0: usize,
    events: &[ConstructMutationEvent],
    coverage: &mut Batch3dSiteCoveragePartition,
) {
    if !landscape.has_3d() {
        return;
    }
    let mut observe = |cargo_pos0: usize| match classify_site_3d_coverage_state(
        landscape,
        site_track,
        cargo_offset0,
        cargo_pos0,
    ) {
        Site3dCoverageState::Primary3dScored => {}
        Site3dCoverageState::SecondaryProjected3dDomain => {
            coverage.has_outside_primary_3d_domain = true;
        }
        Site3dCoverageState::UnmodeledBackboneGap => {
            if let Some(pos1) = ConstructPos1::try_from_usize(cargo_offset0 + cargo_pos0 + 1) {
                coverage.unmodeled_3d_sites.push(pos1);
            }
        }
    };
    for ev in events {
        match *ev {
            ConstructMutationEvent::DelSpan { start1, end1 } if start1 > 0 && end1 >= start1 => {
                let s0 = usize::from(start1).saturating_sub(1);
                let e0 = usize::from(end1).saturating_sub(1);
                for exp0 in s0..=e0 {
                    if let Some(p) = exp0.checked_sub(cargo_offset0) {
                        observe(p);
                    }
                }
            }
            ConstructMutationEvent::InsJunction { after_pos1, .. } if after_pos1 > 0 => {
                if let Some(p) = usize::from(after_pos1)
                    .saturating_sub(1)
                    .checked_sub(cargo_offset0)
                {
                    observe(p);
                }
            }
            _ => {}
        }
    }
    coverage.unmodeled_3d_sites.sort_unstable();
    coverage.unmodeled_3d_sites.dedup();
}

struct BatchIndelPrimaryEditInput<'a> {
    landscape: &'a PvvepProteinLandscape,
    site_track: Option<&'a pvault_core::epistasis::PerResidue3dSiteTrack>,
    span: SiteTrackFrameSpan,
    subs: &'a [(usize, u8)],
    sub_scored_opt: Option<LandscapeSubScore>,
    gap_edits: &'a [(usize, usize, Vec<Residue>)],
    gap_scores: &'a [f32],
    combined_score: f32,
}

fn select_batch_indel_primary_edit(
    inp: &BatchIndelPrimaryEditInput<'_>,
) -> (
    Option<PrimaryEditCandidate>,
    Option<(DisulfideBreakSite, f32)>,
) {
    let landscape = inp.landscape;
    let cargo_offset0 = inp.span.cargo_offset0;
    let mut tracker = PrimaryEditTracker::default();
    let mut worst_sub_ss = None;
    if let Some(sub_combined) = inp.sub_scored_opt {
        let (sub_primary, sub_ss) = select_batch_substitution_primary_edit(
            landscape,
            &landscape.ref_residues,
            inp.site_track,
            inp.span,
            inp.subs,
            &sub_combined,
        );
        worst_sub_ss = sub_ss;
        if let Some(sp) = sub_primary {
            tracker.observe(sp);
        }
    }
    for (&(del_start, del_end, ref ins_residues), &gap_bits) in
        inp.gap_edits.iter().zip(inp.gap_scores.iter())
    {
        if del_end > del_start {
            if let (Ok(start1), Ok(end1)) = (
                u16::try_from(cargo_offset0.saturating_add(del_start + 1)),
                u16::try_from(cargo_offset0.saturating_add(del_end)),
            ) && let Some(span) = ConstructSpan1::from_raw_1based(start1, end1)
            {
                let kind = if landscape.fitness_source == FitnessSource::Pvvep3dOnly {
                    PrimaryEditIndelKind::Struct3dCoreDel { span }
                } else {
                    PrimaryEditIndelKind::Del { span }
                };
                tracker.observe(PrimaryEditCandidate::Indel {
                    kind,
                    score_bits: gap_bits,
                });
            }
        } else if !ins_residues.is_empty()
            && let Ok(after_raw) = u16::try_from(cargo_offset0.saturating_add(del_start).max(1))
            && let Some(after) = ConstructPos1::new(after_raw)
            && let Some(ins_len) =
                core::num::NonZeroU16::new(u16::try_from(ins_residues.len()).unwrap_or(u16::MAX))
        {
            tracker.observe(PrimaryEditCandidate::Indel {
                kind: PrimaryEditIndelKind::Ins {
                    after,
                    inserted_len: ins_len,
                },
                score_bits: gap_bits,
            });
        }
    }
    (
        tracker.resolve_for_combined(inp.combined_score),
        worst_sub_ss,
    )
}

struct UnscoredIndelEntryInput<'a> {
    cand: BatchCandidateView<'a>,
    total_mutated_sites: u16,
    ultra_viol: u16,
    unscored_subs: &'a [(usize, u8)],
    cargo_offset0: usize,
    coverage: Batch3dSiteCoveragePartition,
    has_template_mismatch: bool,
    site_annotation: pvault_core::epistasis::BatchSiteAnnotation,
}

fn unscored_indel_batch_entry(inp: UnscoredIndelEntryInput<'_>) -> ConstructBatchRankEntry {
    let mut unscored_positions = inp.cand.cassette_edit_positions.to_vec();
    if !inp.unscored_subs.is_empty() {
        unscored_positions.extend(
            inp.unscored_subs
                .iter()
                .filter_map(|&(p, _)| ConstructPos1::try_from_usize(inp.cargo_offset0 + p + 1)),
        );
        unscored_positions.sort_unstable();
        unscored_positions.dedup();
    }
    unscored_batch_rank_entry(UnscoredBatchEntrySpec {
        construct_idx: inp.cand.construct_idx,
        construct_label: inp.cand.construct_label,
        status: BatchVariantStatus::UnscoredOutsideCoverage,
        mutated_sites: inp.total_mutated_sites,
        ultraconserved_violations: inp.ultra_viol,
        unscored_positions,
        delta_mass_da: inp.cand.delta_mass_da,
        unmodeled_3d_sites: inp.coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: inp.coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: inp.has_template_mismatch,
        site_annotation: inp.site_annotation,
    })
}

struct DecomposedIndelScores {
    sub_scored: Option<LandscapeSubScore>,
    total_bits: f32,
    gap_scores: Vec<f32>,
}

fn score_decomposed_indel_events(
    landscape: &PvvepProteinLandscape,
    subs: &[(usize, u8)],
    gap_edits: &[(usize, usize, Vec<Residue>)],
    abstain_sub_3d_chromophore: bool,
) -> Result<DecomposedIndelScores, bool> {
    let sub_scored = if subs.is_empty() {
        None
    } else {
        let mut s = landscape.score_substitutions(subs).ok_or(true)?;
        if abstain_sub_3d_chromophore && !apply_batch_chromophore_triad_abstention(&mut s) {
            return Err(true);
        }
        Some(s)
    };
    let mut total_bits_f64 = sub_scored.map_or(0.0_f64, |s| f64::from(s.delta_e_total));
    let mut gap_scores: Vec<f32> = Vec::with_capacity(gap_edits.len());
    for (del_start, del_end, ins_residues) in gap_edits {
        let gap_bits = landscape
            .score_indel_span_bits(*del_start, *del_end, ins_residues)
            .ok_or(false)?;
        total_bits_f64 += f64::from(gap_bits);
        gap_scores.push(gap_bits);
    }
    if !total_bits_f64.is_finite() {
        return Err(false);
    }
    Ok(DecomposedIndelScores {
        sub_scored,
        total_bits: PvvepProteinLandscape::f64_to_clean_f32(total_bits_f64),
        gap_scores,
    })
}

fn collect_indel_sub_unscored_and_count(
    landscape: &PvvepProteinLandscape,
    cargo_offset0: usize,
    cassette_edit_positions: &[ConstructPos1],
    subs: &[(usize, u8)],
) -> (Vec<ConstructPos1>, usize) {
    let mut unscored_positions = cassette_edit_positions.to_vec();
    let mut scored_sub_count = 0usize;
    for &(p, _) in subs {
        if landscape.can_score_site(p) {
            scored_sub_count += 1;
        } else if let Some(pos1) = ConstructPos1::try_from_usize(cargo_offset0 + p + 1) {
            unscored_positions.push(pos1);
        }
    }
    unscored_positions.sort_unstable();
    unscored_positions.dedup();
    (unscored_positions, scored_sub_count)
}

fn batch_events_all_disrupt_chromophore(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: &BatchCandidateView<'_>,
    guards: EffectClassStructuralGuards,
    triad_mode: ChromophoreTriadCheckMode<'_>,
) -> bool {
    guards.hits_covalent_ptm_gap()
        && cand.cassette_edit_positions.is_empty()
        && ctx.inp.site_track.is_some_and(|track| {
            track.all_events_hit_disrupted_chromophore_triad_aligned(
                cand.events,
                ctx.track_span.raw_parent_len,
                ctx.track_span.cargo_offset0,
                ctx.track_span.cargo_len,
                triad_mode,
            )
        })
}

fn score_batch_indel_with_chromophore_guard(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: &BatchCandidateView<'_>,
    subs: &[(usize, u8)],
    gap_edits: &[(usize, usize, Vec<Residue>)],
    guards: EffectClassStructuralGuards,
    triad_mode: ChromophoreTriadCheckMode<'_>,
) -> Result<DecomposedIndelScores, bool> {
    let all_muts_disrupt_chromophore =
        batch_events_all_disrupt_chromophore(ctx, cand, guards, triad_mode);
    if all_muts_disrupt_chromophore && !ctx.inp.landscape.has_evo() {
        return Err(true);
    }
    score_decomposed_indel_events(
        ctx.inp.landscape,
        subs,
        gap_edits,
        all_muts_disrupt_chromophore,
    )
}

struct ScoredIndelFinalizeInput<'a> {
    landscape: &'a PvvepProteinLandscape,
    site_track: Option<&'a pvault_core::epistasis::PerResidue3dSiteTrack>,
    track_span: SiteTrackFrameSpan,
    cand: BatchCandidateView<'a>,
    total_mutated_sites: u16,
    ultra_viol: u16,
    subs: &'a [(usize, u8)],
    gap_edits: &'a [(usize, usize, Vec<Residue>)],
    scored: DecomposedIndelScores,
    site_annotation: pvault_core::epistasis::BatchSiteAnnotation,
    coverage: Batch3dSiteCoveragePartition,
}

fn finalize_scored_batch_indel_entry(inp: ScoredIndelFinalizeInput<'_>) -> ConstructBatchRankEntry {
    let ScoredIndelFinalizeInput {
        landscape,
        site_track,
        track_span,
        cand,
        total_mutated_sites,
        ultra_viol,
        subs,
        gap_edits,
        scored,
        site_annotation,
        coverage,
    } = inp;
    let cargo_offset0 = track_span.cargo_offset0;
    let (unscored_positions, scored_sub_count) = collect_indel_sub_unscored_and_count(
        landscape,
        cargo_offset0,
        cand.cassette_edit_positions,
        subs,
    );
    let scored_edit_count = u16::try_from(scored_sub_count.saturating_add(gap_edits.len()))
        .unwrap_or(u16::MAX)
        .max(1);
    let mut guards = site_annotation.guards;
    if landscape.fitness_source == FitnessSource::PvvepDual3dEvo
        && !coverage.unmodeled_3d_sites.is_empty()
    {
        guards = guards.with_unmodeled_3d_gap();
    }
    let effect_class = MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score: scored.total_bits,
        msa_total_delta_e: landscape.has_evo().then_some(scored.total_bits),
        struct3d_delta_e: None,
        fitness_source: landscape.fitness_source,
        guards,
    });
    let (primary_edit, worst_sub_disulfide) =
        select_batch_indel_primary_edit(&BatchIndelPrimaryEditInput {
            landscape,
            site_track,
            span: track_span,
            subs,
            sub_scored_opt: scored.sub_scored,
            gap_edits,
            gap_scores: &scored.gap_scores,
            combined_score: scored.total_bits,
        });
    let (disulfide_break_site, disulfide_break_individual_score) = match worst_sub_disulfide {
        Some((site, indiv_score)) => (Some(site), Some(indiv_score)),
        None => (cand.disulfide_break_site, None),
    };
    scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        ranking_mode: BatchRankingMode::ParentAnchored,
        mutated_sites: total_mutated_sites,
        scored_edit_count,
        scores: ParentAnchoredAxisScores {
            msa_delta_e: landscape.has_evo().then_some(scored.total_bits),
            delta_e_epistatic: Some(scored.sub_scored.map_or(0.0, |s| s.delta_e_epistatic)),
            struct3d_delta_e: None,
            composite_score: Some(scored.total_bits),
        },
        ultraconserved_violations: ultra_viol,
        effect_class: Some(effect_class),
        unscored_positions,
        primary_edit,
        disulfide_break_site,
        disulfide_break_individual_score,
        site_annotation,
        delta_mass_da: cand.delta_mass_da,
        unmodeled_3d_sites: coverage.unmodeled_3d_sites,
        has_outside_primary_3d_domain: coverage.has_outside_primary_3d_domain,
        has_template_mismatch_abstained: scored
            .sub_scored
            .is_some_and(|s| s.has_template_mismatch_abstained),
    })
}

fn score_batch_indel_entry(
    ctx: &BatchEntrySharedCtx<'_>,
    cand: BatchCandidateView<'_>,
    mutated_positions: u16,
) -> ConstructBatchRankEntry {
    let landscape = ctx.inp.landscape;
    let cargo_offset0 = ctx.track_span.cargo_offset0;
    let total_mutated_sites = mutated_positions
        .saturating_add(u16::try_from(cand.cassette_edit_positions.len()).unwrap_or(u16::MAX));
    let DecomposedBatchIndelEdits { subs, gap_edits } = decompose_indel_or_mixed_edits(
        &landscape.ref_residues,
        cand.cand_res,
        cand.explicit_cargo_pairs,
    );
    let triad_mode = ChromophoreTriadCheckMode::BatchParentTrack {
        parent_cargo_residues: &landscape.ref_residues,
        cargo_offset0,
        cargo_subs: &subs,
    };
    let site_annotation = resolve_batch_site_annotation_with_chromophore(
        ctx.inp.site_track,
        cand.events,
        total_mutated_sites,
        ctx.track_span,
        triad_mode,
    );
    let mut coverage =
        partition_batch_3d_coverage_sites(landscape, ctx.inp.site_track, cargo_offset0, &subs);
    extend_batch_3d_coverage_with_indel_events(
        landscape,
        ctx.inp.site_track,
        cargo_offset0,
        cand.events,
        &mut coverage,
    );
    let ultra_viol = count_ultraconserved_violations(ctx, &subs, cand.events);
    let scored = match score_batch_indel_with_chromophore_guard(
        ctx,
        &cand,
        &subs,
        &gap_edits,
        site_annotation.guards,
        triad_mode,
    ) {
        Ok(s) => s,
        Err(include_subs) => {
            return unscored_indel_batch_entry(UnscoredIndelEntryInput {
                cand,
                total_mutated_sites,
                ultra_viol,
                unscored_subs: if include_subs { &subs } else { &[] },
                cargo_offset0,
                coverage,
                has_template_mismatch: subs
                    .iter()
                    .any(|&(p, _)| landscape.is_site_template_mismatch(p)),
                site_annotation,
            });
        }
    };
    finalize_scored_batch_indel_entry(ScoredIndelFinalizeInput {
        landscape,
        site_track: ctx.inp.site_track,
        track_span: ctx.track_span,
        cand,
        total_mutated_sites,
        ultra_viol,
        subs: &subs,
        gap_edits: &gap_edits,
        scored,
        site_annotation,
        coverage,
    })
}

/// Coordinate frame for [`scan_pvvep_windowed_dms`] (`INV-DMS-FRAME-PARITY-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PvvepDmsTargetFrame {
    /// Construct-anchored scan (`DmsWindowTarget::Construct`, `construct_pos = Some`, plus
    /// projected `centroid_col` / `centroid_span` when `hoisted` is present).
    Construct,
    /// Cluster-centroid scan (`DmsWindowTarget::Centroid`, `centroid_span = Some`,
    /// `centroid_col = Some`, `construct_pos = None`).
    Centroid,
}

/// Cohesive inputs for [`scan_pvvep_windowed_dms`].
pub(crate) struct PvvepWindowedDmsRequest<'a> {
    pub(crate) landscape: &'a PvvepProteinLandscape,
    pub(crate) target_frame: PvvepDmsTargetFrame,
    pub(crate) span_start_1idx: u16,
    pub(crate) span_end_1idx: u16,
    pub(crate) top_k: usize,
    pub(crate) hoisted: Option<&'a HoistedClusterEpistasisTable>,
    pub(crate) extra_locked_construct_mask: Option<&'a [bool]>,
    pub(crate) redox_regime: CompartmentRedoxRegime,
}

fn push_pvvep_dms_site_singles(
    req: &PvvepWindowedDmsRequest<'_>,
    pos0: usize,
    pos1_raw: u16,
    wt_res: Residue,
    centroid_col: Option<CentroidCol1>,
    singles: &mut Vec<DmsSingleMutantEntry>,
) -> usize {
    let wt_idx = wt_res.as_usize();
    let construct_pos = match req.target_frame {
        PvvepDmsTargetFrame::Construct => ConstructPos1::new(pos1_raw),
        PvvepDmsTargetFrame::Centroid => None,
    };
    let mut evaluated = 0usize;
    for (alt_idx, &alt_res) in Residue::ALL[..20].iter().enumerate() {
        if alt_idx == wt_idx {
            continue;
        }
        let alt_u8 = u8::try_from(alt_idx).unwrap_or(20);
        let Some(scored) = req.landscape.score_substitutions(&[(pos0, alt_u8)]) else {
            continue;
        };
        evaluated += 1;
        let redox_cys_warning =
            req.redox_regime == CompartmentRedoxRegime::OxidizingDisulfide && alt_res == Residue::C;
        singles.push(DmsSingleMutantEntry {
            rank: 0,
            construct_pos,
            centroid_col,
            wt_aa: wt_res.to_char(),
            mut_aa: alt_res.to_char(),
            mutation_code: format!("{}{pos1_raw}{}", wt_res.to_char(), alt_res.to_char()),
            composite_score: scored.delta_e_total,
            msa_delta_e: scored.evo_indep_bits,
            delta_e_epistatic: Some(scored.delta_e_epistatic),
            struct3d_delta_e: scored.struct3d_delta_e,
            ultraconserved: false,
            redox_cys_warning,
        });
    }
    evaluated
}

fn resolve_pvvep_dms_target_and_centroid_span(
    target_frame: PvvepDmsTargetFrame,
    start_1idx: u16,
    end_1idx: u16,
    min_centroid_col: Option<u16>,
    max_centroid_col: Option<u16>,
) -> anyhow::Result<(DmsWindowTarget, Option<CentroidColSpan1>)> {
    match target_frame {
        PvvepDmsTargetFrame::Construct => {
            let span = ConstructSpan1::from_raw_1based(start_1idx, end_1idx)
                .ok_or_else(|| anyhow::anyhow!("Invalid DMS span"))?;
            let c_span = min_centroid_col
                .zip(max_centroid_col)
                .and_then(|(lo, hi)| CentroidColSpan1::from_raw_1based(lo, hi));
            Ok((DmsWindowTarget::Construct { span }, c_span))
        }
        PvvepDmsTargetFrame::Centroid => {
            let span = CentroidColSpan1::from_raw_1based(start_1idx, end_1idx)
                .ok_or_else(|| anyhow::anyhow!("Invalid centroid DMS span"))?;
            Ok((DmsWindowTarget::Centroid { span }, Some(span)))
        }
    }
}

/// Evaluates windowed single-mutant saturation mutagenesis (`<= 50 × 19` variants) in $O(1)$ per
/// mutant directly from a cached [`PvvepProteinLandscape`] (`INV-VEP-LANDSCAPE-REUSE-1`,
/// `INV-DMS-FRAME-PARITY-1`).
pub(crate) fn scan_pvvep_windowed_dms(
    req: &PvvepWindowedDmsRequest<'_>,
) -> anyhow::Result<WindowedDmsReport> {
    let landscape = req.landscape;
    let frame_label = match req.target_frame {
        PvvepDmsTargetFrame::Construct => "construct",
        PvvepDmsTargetFrame::Centroid => "centroid",
    };
    let validated = validate_dms_window_span(
        landscape.seq_len(),
        req.span_start_1idx,
        req.span_end_1idx,
        frame_label,
    )?;
    let effective_k = effective_dms_top_k(req.top_k);
    let ref_to_col = req.hoisted.map_or_default(|h| {
        project_ref_to_centroid_cols(&landscape.ref_residues, &h.centroid_residues)
    });

    let mut locked_positions = Vec::new();
    let mut unaligned_positions = Vec::new();
    let mut singles = Vec::with_capacity(usize::from(validated.width) * 19);
    let mut mutable_columns_count = 0usize;
    let mut min_centroid_col: Option<u16> = None;
    let mut max_centroid_col: Option<u16> = None;

    for pos1_raw in validated.start_1idx..=validated.end_1idx {
        let pos0 = usize::from(pos1_raw - 1);
        let Some(&wt_res) = landscape.ref_residues.get(pos0) else {
            unaligned_positions.push(pos1_raw);
            continue;
        };
        if wt_res.as_usize() >= 20 {
            unaligned_positions.push(pos1_raw);
            continue;
        }
        let mapped_col0 = match req.target_frame {
            PvvepDmsTargetFrame::Centroid => Some(pos0),
            PvvepDmsTargetFrame::Construct => ref_to_col.get(pos0).copied().flatten(),
        };
        let centroid_col = mapped_col0
            .and_then(|c| u16::try_from(c + 1).ok())
            .and_then(CentroidCol1::new);
        let is_ultraconserved = mapped_col0.is_some_and(|col| {
            req.hoisted
                .is_some_and(|h| h.ultraconserved_flags.get(col).copied().unwrap_or(false))
        });
        let is_locked = is_ultraconserved
            || req
                .extra_locked_construct_mask
                .and_then(|m| m.get(pos0).copied())
                .unwrap_or(false)
            || landscape.is_site_cofactor_blind(pos0);
        if is_locked {
            locked_positions.push(pos1_raw);
            if let Some(c1) = centroid_col.map(CentroidCol1::get) {
                min_centroid_col = Some(min_centroid_col.map_or(c1, |m| m.min(c1)));
                max_centroid_col = Some(max_centroid_col.map_or(c1, |m| m.max(c1)));
            }
            continue;
        }
        if !landscape.can_score_site(pos0) {
            unaligned_positions.push(pos1_raw);
            continue;
        }
        mutable_columns_count += 1;
        if let Some(c1) = centroid_col.map(CentroidCol1::get) {
            min_centroid_col = Some(min_centroid_col.map_or(c1, |m| m.min(c1)));
            max_centroid_col = Some(max_centroid_col.map_or(c1, |m| m.max(c1)));
        }
        let _ =
            push_pvvep_dms_site_singles(req, pos0, pos1_raw, wt_res, centroid_col, &mut singles);
    }

    let spectrum = finalize_dms_single_mutant_spectrum(singles, effective_k);
    let oxidizing_redox_cys_note =
        finalize_dms_redox_cys_note(req.redox_regime, &spectrum.top_single_mutants);
    let mutable_u16 = u16::try_from(mutable_columns_count).unwrap_or(u16::MAX);
    let locked_u16 = u16::try_from(locked_positions.len()).unwrap_or(u16::MAX);
    let (target, centroid_span) = resolve_pvvep_dms_target_and_centroid_span(
        req.target_frame,
        validated.start_1idx,
        validated.end_1idx,
        min_centroid_col,
        max_centroid_col,
    )?;
    Ok(WindowedDmsReport {
        target,
        centroid_span,
        window_cols: mutable_u16.saturating_add(locked_u16),
        evaluated_single_mutants: spectrum.evaluated_single_mutants,
        beneficial_single_count: Some(spectrum.beneficial_single_count),
        mutable_columns_count: mutable_u16,
        locked_columns_count: locked_u16,
        locked_positions,
        unaligned_positions,
        fitness_source: Some(landscape.fitness_source),
        top_single_mutants: spectrum.top_single_mutants,
        all_single_mutants: spectrum.all_single_mutants,
        oxidizing_redox_cys_note,
    })
}

#[cfg(test)]
#[path = "pvvep_tests.rs"]
mod tests;
