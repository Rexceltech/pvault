//! Pure-Rust `State3Di-v2` 18-Feature Chiral VQ-VAE Trainer, Zero-Leakage `CATH` + `Pfam-Clan`
//! Cross-Vault 3D Correspondence Refiner, Empirical $21 \times 21$ Log-Odds Substitution Matrix
//! Compiler, and Held-Out `CATH` Validation Panel (`pvault_3d_train`).
//!
//! Architecture & Invariants:
//! - `INV-3DI-TRAIN-ZERO-LEAKAGE-1`: Populates `TrainingExclusionSet` from 100% of raw held-out
//!   CATH validation domains (PDB4 IDs, Exclusion-Normalized bare `UniProt` AC stems blocking
//!   isoforms & AFDB tiles, full-chain `SeqHash64`s, and sliced domain `SeqHash64`s) strictly
//!   prior to S35 deduplication, panel capping, and Pfam/Clan joining.
//! - `INV-3DI-TRAIN-MEM-6`: Samples candidate domain pairs from lightweight join metadata before
//!   materializing `BackboneResidueAtoms`, streams pairs in bounded chunks (`<= 2,048`) with sorted
//!   `.p3d.pack` `ByteExtent` prefetching, and pre-extracts model-independent 18D descriptors on the
//!   bounded `S35`-deduplicated `CathValidationPanel`, strictly capping peak RSS below `2.5 GiB`.
//! - `INV-3DI-CLAN-ALIGN-5`: Uses `TM-align`-style iterative Kabsch $SO(3)$ superposition and 3D
//!   spatial-proximity dynamic programming ($M_{uv} = 1 / (1 + d_{uv}^2 / `d_0^2`)$) with relaxed
//!   `MIN_DOMAIN_PAIR_TM_SCORE = 0.50` and `MAX_ALIGNED_CA_DIST_SQ = 20.25` (`4.5 Å`).
//! - `INV-3DI-GROUP-ORDER-3`: Permutes the 20 learned centroids (`S0..=S19`) by empirical log-odds
//!   affinity (greedy + pairwise-swap local search) into the 8 `Structural3DiGroup` buckets
//!   (`[3, 2, 2, 3, 3, 2, 2, 3]`) for optimal `Syncmer3DiIndex` / Stage-1 coherence.
//! - `INV-3DI-VQVAE-DETERMINISTIC-4`: Trains multiple deterministic seeds in parallel via `rayon`,
//!   with heteroscedastic Gaussian decoder NLL (`van Kempen et al., 2024`), `AdamW` + cosine LR decay,
//!   EMA codebook updates, dead-centroid variance splitting (`n_k < 1.0`), and fail-closed
//!   Karlin-Altschul seed disqualification (`expected_bg_score < 0 && max_diag > 0`).

pub mod cath;
pub mod codegen;
pub mod corpus_join;
pub mod vqvae;

pub use self::cath::{
    CathDomainSpec, CathS35ClusterId, CathSuperfamilyKey, CathTopologyKey, CathTopologySplit,
    CathTopologySplits, CathValidationPanel, CathValidationReport, ChainExclusionReason,
    HeldOutSeqHomologyIndex, JoinedCathDomain, SeqHomologyScreenScratch, TrainingExclusionSet,
    ZeroLeakageStats, calibrate_gumbel_evd_params, compute_cath_tie_averaged_roc1,
    evaluate_cath_validation_panel, extract_pdb4_from_p3d_acc, join_p3d_with_cath,
    normalize_uniprot_ac_for_exclusion, parse_cath_boundaries_seqreschopping,
    parse_cath_domain_specs, positive_pfam_probe_stems, project_cath_seqres_domain_slice,
    sample_cath_cross_s35_pairs, split_cath_train_val_test,
};
pub use self::codegen::{
    atomic_write_file, format_foldseek_3di_scores_const, format_state3di_weights_rs,
    update_blosum_3di_scores_in_place,
};
pub use self::corpus_join::{
    compute_feature_standardization, extract_homologous_descriptor_corpus,
    extract_homologous_descriptor_corpus_filtered, join_p3d_with_pfam_vaults,
    join_p3d_with_pfam_vaults_filtered, load_pfam_clans_tsv, refine_3d_correspondence,
    sample_candidate_domain_pairs, sample_combined_remote_domain_pairs,
};
pub use self::vqvae::{
    VqVaeTrainHyperparams, Z_CLAMP, compile_substitution_matrix_and_order_groups,
};
pub use pvault_3d::state3di::{calc_virtual_cb, compute_virtual_center, resolve_residue_cb};

use self::vqvae::train_single_vqvae_seed;
use pvault_3d::state3di::Chiral3DiDescriptor;
use pvault_3d::state3di_weights::{VQVAE_NUM_CENTROIDS, VqVaeEncoderWeights};
use pvault_core::types::{ClusterId, P3dChainId, SeqId};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::metadata::FamilyMappingMode;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::ChainPriorityRankKey;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Maximum homologous residue-pair training corpus (`4,000,000` pairs $\approx 576\text{ MB}$).
pub const MAX_TRAINING_PAIRS: usize = 4_000_000;

/// Maximum candidate domain pairs processed per streaming `.p3d.pack` chunk (`INV-3DI-TRAIN-MEM-6`).
pub const DOMAIN_PAIR_CHUNK_SIZE: usize = 2_048;

/// Minimum `TM-score` threshold (`0.50`) required to retain a refined remote 3D domain alignment.
pub const MIN_DOMAIN_PAIR_TM_SCORE: f32 = 0.50;

/// Maximum superposed $C_\alpha$ distance (`4.5 Å`, $d^2 \le 20.25\text{ Å}^2$) for an aligned
/// residue pair to be included in the VQ-VAE and substitution matrix training corpus.
pub const MAX_ALIGNED_CA_DIST_SQ: f32 = 20.25;

/// Unified lightweight reference to a `.p3d` domain slice shared across CATH and Pfam/Clan pairs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JoinedDomainSlice {
    pub p3d_chain_id: P3dChainId,
    pub dom_start0: u16,
    pub dom_len: u16,
    pub priority_key: ChainPriorityRankKey,
}

/// Origin stratum of a candidate homologous training domain pair (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DomainPairOrigin {
    CathCrossS35 = 1,
    PfamCrossFamilyClan = 2,
    PfamRemoteWithinFamily = 3,
}

const _: () = assert!(core::mem::size_of::<Option<DomainPairOrigin>>() == 1);

/// Lightweight reference to a `.pvault` Pfam domain joined to a `.p3d` structure chain.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JoinedPfamDomainRef {
    pub vault_idx: u8,
    pub is_centroid: bool,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    pub cluster_id: ClusterId,
    pub seq_id: SeqId,
    pub p3d_chain_id: P3dChainId,
    pub dom_start0: u16,
    pub dom_len: u16,
    pub priority_key: ChainPriorityRankKey,
}

impl JoinedPfamDomainRef {
    #[inline]
    #[must_use]
    pub const fn into_slice(self) -> JoinedDomainSlice {
        JoinedDomainSlice {
            p3d_chain_id: self.p3d_chain_id,
            dom_start0: self.dom_start0,
            dom_len: self.dom_len,
            priority_key: self.priority_key,
        }
    }
}

/// Candidate homologous domain pair `(domain_a, domain_b)` sampled prior to 3D coordinate reconstruction.
#[derive(Copy, Clone, Debug)]
pub struct CandidateDomainPair {
    pub dom_a: JoinedDomainSlice,
    pub dom_b: JoinedDomainSlice,
    pub origin: DomainPairOrigin,
}

/// Single homologous residue-pair training sample (`144 bytes`: `desc_u` + `desc_v` in $\mathbb{R}^{18}$).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct HomologousDescriptorPair {
    pub u: Chiral3DiDescriptor,
    pub v: Chiral3DiDescriptor,
}

/// Cohesive output of `compile_substitution_matrix_and_order_groups` (`INV-3DI-GROUP-ORDER-3`).
#[derive(Copy, Clone, Debug)]
pub struct Compiled3DiCodebook {
    pub weights: VqVaeEncoderWeights,
    pub substitution_matrix: [[i8; 21]; 21],
    pub marginal_probs: [f64; VQVAE_NUM_CENTROIDS],
    pub expected_bg_score: f64,
    pub max_diag: i8,
    pub mutual_information_bits: f64,
    pub min_occupancy_pct: f64,
    pub max_occupancy_pct: f64,
}

impl Compiled3DiCodebook {
    /// Returns `true` iff all weights are finite and the compiled substitution matrix satisfies
    /// the Karlin-Altschul (1990) local-alignment logarithmic-regime precondition
    /// ($\mathbb{E}[S] < 0$ and $\max_{0 \le a < 20} S(a, a) > 0$).
    #[inline]
    #[must_use]
    pub fn satisfies_karlin_altschul_precondition(&self) -> bool {
        self.weights.is_all_finite()
            && self.expected_bg_score.is_finite()
            && self.expected_bg_score < 0.0
            && self.max_diag > 0
    }
}

/// Cohesive configuration parameters for [`run_train_3di_pipeline`].
#[derive(Clone, Debug)]
pub struct Train3diConfig<'a> {
    pub p3d_path: &'a Path,
    pub vault_paths: &'a [std::path::PathBuf],
    pub clans_tsv_path: Option<&'a Path>,
    pub cath_list_path: Option<&'a Path>,
    pub cath_boundaries_path: Option<&'a Path>,
    pub cath_val_fraction_pct: u8,
    pub min_plddt: u8,
    pub max_domain_pairs: usize,
    pub num_seeds: usize,
    pub write_weights_rs: Option<&'a Path>,
    pub write_blosum_rs: Option<&'a Path>,
}

/// Complete report emitted by `pvault train-3di`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Train3diReport {
    pub zero_leakage: ZeroLeakageStats,
    pub joined_cath_train_superfamilies: usize,
    pub joined_cath_train_domains: usize,
    pub joined_cath_test_domains: usize,
    pub joined_pfam_families: usize,
    pub joined_pfam_clans: usize,
    pub joined_domains_total: usize,
    pub candidate_domain_pairs: usize,
    pub cath_candidate_pairs: usize,
    pub clan_candidate_pairs: usize,
    pub within_candidate_pairs: usize,
    pub refined_domain_pairs: usize,
    pub homologous_residue_pairs: usize,
    pub winning_seed_index: usize,
    pub winning_vqvae_loss: f64,
    pub mutual_information_bits: f64,
    pub expected_bg_score: f64,
    pub matrix_min_score: i8,
    pub matrix_max_score: i8,
    pub matrix_mean_diag: f64,
    pub min_centroid_occupancy_pct: f64,
    pub max_centroid_occupancy_pct: f64,
    pub cath_validation: Option<CathValidationReport>,
    /// Final one-shot evaluation of the winning seed on the untouched `T`-fold-disjoint `Test` split.
    pub cath_test: Option<CathValidationReport>,
    pub substitution_matrix: [[i8; 21]; 21],
    pub wrote_weights_path: Option<String>,
    pub wrote_blosum_path: Option<String>,
}

/// Fast deterministic `SplitMix64` PRNG (`8 bytes`, zero external dependencies).
#[derive(Copy, Clone, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Modulo bound where bound fits in usize"
            )]
            let rem = (self.next_u64() % (bound as u64)) as usize;
            rem
        }
    }

    #[inline]
    pub(crate) fn next_f32_signed(&mut self) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit integer mantissa maps cleanly to f32 in [-1.0, 1.0]"
        )]
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct TrainedSeedCandidate {
    pub(crate) seed_idx: usize,
    pub(crate) codebook: Compiled3DiCodebook,
    pub(crate) loss: f64,
}

/// Selects the winning VQ-VAE seed strictly on held-out CATH validation / training metrics:
/// 1. Disqualifies any seed violating finiteness or the Karlin-Altschul logarithmic-regime
///    precondition (`expected_bg_score < 0.0 && max_diag > 0`) **before** EVD calibration.
/// 2. Evaluates surviving seeds on the held-out `S35`-deduplicated [`CathValidationPanel`] (when
///    present) or by mutual information + training loss when CATH validation is unavailable.
pub(crate) fn select_winning_seed_candidate(
    trained_candidates: &[TrainedSeedCandidate],
    cath_val_panel: Option<&CathValidationPanel>,
) -> anyhow::Result<(TrainedSeedCandidate, Option<CathValidationReport>)> {
    let mut best_pos: Option<usize> = None;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_cath_report: Option<CathValidationReport> = None;

    for (cand_pos, cand) in trained_candidates.iter().enumerate() {
        if !cand.loss.is_finite() || !cand.codebook.satisfies_karlin_altschul_precondition() {
            continue;
        }
        let occ_penalty = if cand.codebook.min_occupancy_pct < 1.0 {
            -0.50
        } else {
            0.0
        };
        let (score, cath_rep) = if let Some(panel) = cath_val_panel {
            let rep = evaluate_cath_validation_panel(
                panel,
                &cand.codebook.weights,
                &cand.codebook.substitution_matrix,
                &cand.codebook.marginal_probs,
            );
            let s = 0.55 * rep.joint_superfamily_roc1
                + 0.45 * rep.pure_3di_superfamily_roc1
                + 0.05 * cand.codebook.mutual_information_bits
                + occ_penalty;
            (s, Some(rep))
        } else {
            (
                cand.codebook.mutual_information_bits - 0.05 * cand.loss + occ_penalty,
                None,
            )
        };
        if score > best_score {
            best_score = score;
            best_pos = Some(cand_pos);
            best_cath_report = cath_rep;
        }
    }

    let Some(win_idx) = best_pos else {
        anyhow::bail!(
            "All {} trained VQ-VAE seed(s) were disqualified for violating finiteness or the Karlin-Altschul precondition (E[S] < 0 and max_diag > 0)",
            trained_candidates.len()
        );
    };
    Ok((trained_candidates[win_idx], best_cath_report))
}

fn summarize_matrix_bounds(mat: &[[i8; 21]; 21]) -> (i8, i8, f64) {
    let mut min_s = i8::MAX;
    let mut max_s = i8::MIN;
    let mut diag_sum = 0i32;
    for (i, row) in mat.iter().enumerate().take(20) {
        diag_sum += i32::from(row[i]);
        for &v in row.iter().take(20) {
            min_s = min_s.min(v);
            max_s = max_s.max(v);
        }
    }
    let mean_diag = ((f64::from(diag_sum) / 20.0) * 100.0).round() / 100.0;
    (min_s, max_s, mean_diag)
}

fn open_pfam_vaults_with_families(
    vault_paths: &[std::path::PathBuf],
) -> anyhow::Result<Vec<VaultReader<LocalMmapStorage>>> {
    let mut pfam_vaults = Vec::with_capacity(vault_paths.len());
    for vp in vault_paths {
        let storage = LocalMmapStorage::open(vp)?;
        let reader = VaultReader::open(storage)?;
        if matches!(
            reader.metadata().family_mapping_mode(),
            FamilyMappingMode::IdentityClusterCentroid
                | FamilyMappingMode::ExplicitFamilyNames
                | FamilyMappingMode::GeneralDisjointBitmaps
        ) {
            pfam_vaults.push(reader);
        }
    }
    Ok(pfam_vaults)
}

struct PreparedTrainingSources {
    exclusions: TrainingExclusionSet,
    zero_leakage: ZeroLeakageStats,
    cath_train_sfams: usize,
    cath_train_domains: usize,
    cath_test_domains: usize,
    cath_pairs: Vec<(JoinedDomainSlice, JoinedDomainSlice, DomainPairOrigin)>,
    cath_val_panel: Option<CathValidationPanel>,
    cath_test_panel: Option<CathValidationPanel>,
}

fn prepare_cath_and_exclusion_sources(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cfg: &Train3diConfig<'_>,
) -> anyhow::Result<PreparedTrainingSources> {
    let zero_leakage = ZeroLeakageStats::default();

    let splits =
        if let (Some(list_p), Some(bounds_p)) = (cfg.cath_list_path, cfg.cath_boundaries_path) {
            let specs = parse_cath_domain_specs(list_p, bounds_p)?;
            let joined = join_p3d_with_cath(p3d, &specs);
            let val_pct = cfg.cath_val_fraction_pct.min(25);
            split_cath_train_val_test(joined, val_pct, val_pct)
        } else {
            CathTopologySplits {
                train_cath: HashMap::new(),
                raw_val_domains: Vec::new(),
                raw_test_domains: Vec::new(),
            }
        };

    // INV-3DI-TRAIN-ZERO-LEAKAGE-1 & INV-3DI-TRAIN-TFOLD-SPLIT-1: register 100% of BOTH raw
    // held-out Validation AND Test CATH domains BEFORE S35 deduplication, panel capping, and
    // Pfam/Clan vault joining!
    let mut exclusions = TrainingExclusionSet::default();
    exclusions.add_raw_held_out_cath_domains_for_split(
        p3d,
        &splits.raw_val_domains,
        CathTopologySplit::Validation,
    );
    exclusions.add_raw_held_out_cath_domains_for_split(
        p3d,
        &splits.raw_test_domains,
        CathTopologySplit::Test,
    );

    let cath_val_panel = CathValidationPanel::build(p3d, &splits.raw_val_domains);
    let cath_test_panel = CathValidationPanel::build(p3d, &splits.raw_test_domains);
    let cath_train_sfams = splits.train_cath.len();
    let cath_train_domains: usize = splits.train_cath.values().map(Vec::len).sum();
    let cath_test_domains = splits.raw_test_domains.len();
    let cath_pairs = sample_cath_cross_s35_pairs(&splits.train_cath, cfg.max_domain_pairs);

    Ok(PreparedTrainingSources {
        exclusions,
        zero_leakage,
        cath_train_sfams,
        cath_train_domains,
        cath_test_domains,
        cath_pairs,
        cath_val_panel,
        cath_test_panel,
    })
}

struct OriginPairCounts {
    cath: usize,
    clan: usize,
    within: usize,
}

fn count_pairs_by_origin(pairs: &[CandidateDomainPair]) -> OriginPairCounts {
    let mut counts = OriginPairCounts {
        cath: 0,
        clan: 0,
        within: 0,
    };
    for p in pairs {
        match p.origin {
            DomainPairOrigin::CathCrossS35 => counts.cath += 1,
            DomainPairOrigin::PfamCrossFamilyClan => counts.clan += 1,
            DomainPairOrigin::PfamRemoteWithinFamily => counts.within += 1,
        }
    }
    counts
}

fn write_trained_artifacts(
    cfg: &Train3diConfig<'_>,
    codebook: &Compiled3DiCodebook,
) -> anyhow::Result<(Option<String>, Option<String>)> {
    let wrote_weights = if let Some(wp) = cfg.write_weights_rs {
        let formatted = format_state3di_weights_rs(&codebook.weights);
        atomic_write_file(wp, &formatted)?;
        Some(wp.display().to_string())
    } else {
        None
    };
    let wrote_blosum = if let Some(bp) = cfg.write_blosum_rs {
        update_blosum_3di_scores_in_place(bp, &codebook.substitution_matrix)?;
        Some(bp.display().to_string())
    } else {
        None
    };
    Ok((wrote_weights, wrote_blosum))
}

/// End-to-end execution of the zero-leakage `State3Di-v2` training, substitution matrix
/// compilation, and held-out `CATH` validation selection.
pub fn run_train_3di_pipeline(cfg: &Train3diConfig<'_>) -> anyhow::Result<Train3diReport> {
    let p3d = StructureVaultReader::open_path(cfg.p3d_path)?;
    let mut prep = prepare_cath_and_exclusion_sources(&p3d, cfg)?;

    let pfam_vaults = open_pfam_vaults_with_families(cfg.vault_paths)?;
    let pfam_to_clan = match cfg.clans_tsv_path {
        Some(p) => load_pfam_clans_tsv(p)?,
        None => HashMap::new(),
    };
    let family_domains = join_p3d_with_pfam_vaults_filtered(
        &p3d,
        &pfam_vaults,
        &pfam_to_clan,
        cfg.min_plddt,
        &prep.exclusions,
        &mut prep.zero_leakage,
    );
    let joined_pfam_families = family_domains.len();
    let joined_domains_total: usize = family_domains.values().map(Vec::len).sum();

    let (candidate_pairs, joined_pfam_clans) = sample_combined_remote_domain_pairs(
        prep.cath_pairs,
        &family_domains,
        &pfam_to_clan,
        cfg.max_domain_pairs,
    );
    let origin_counts = count_pairs_by_origin(&candidate_pairs);

    let (corpus, refined_domain_pairs) = extract_homologous_descriptor_corpus_filtered(
        &p3d,
        &candidate_pairs,
        MAX_TRAINING_PAIRS,
        &prep.exclusions,
        &mut prep.zero_leakage,
    );
    anyhow::ensure!(
        corpus.len() >= 100,
        "Insufficient homologous residue pairs ({}) extracted for training",
        corpus.len()
    );

    let (feature_mean, feature_inv_std) = compute_feature_standardization(&corpus);
    let seeds_count = cfg.num_seeds.clamp(1, 32);
    let trained_candidates: Vec<TrainedSeedCandidate> = (0..seeds_count)
        .into_par_iter()
        .map(|seed_idx| {
            let (raw_w, loss) =
                train_single_vqvae_seed(seed_idx, &corpus, feature_mean, feature_inv_std);
            let codebook = compile_substitution_matrix_and_order_groups(raw_w, &corpus);
            TrainedSeedCandidate {
                seed_idx,
                codebook,
                loss,
            }
        })
        .collect();

    let (winner, cath_validation) =
        select_winning_seed_candidate(&trained_candidates, prep.cath_val_panel.as_ref())?;
    // Evaluate the single winning seed strictly ONCE on the untouched T-fold-disjoint Test panel!
    let cath_test = prep.cath_test_panel.as_ref().map(|test_panel| {
        evaluate_cath_validation_panel(
            test_panel,
            &winner.codebook.weights,
            &winner.codebook.substitution_matrix,
            &winner.codebook.marginal_probs,
        )
    });
    let (wrote_weights_path, wrote_blosum_path) = write_trained_artifacts(cfg, &winner.codebook)?;
    let (matrix_min_score, matrix_max_score, matrix_mean_diag) =
        summarize_matrix_bounds(&winner.codebook.substitution_matrix);

    Ok(Train3diReport {
        zero_leakage: prep.zero_leakage,
        joined_cath_train_superfamilies: prep.cath_train_sfams,
        joined_cath_train_domains: prep.cath_train_domains,
        joined_cath_test_domains: prep.cath_test_domains,
        joined_pfam_families,
        joined_pfam_clans,
        joined_domains_total,
        candidate_domain_pairs: candidate_pairs.len(),
        cath_candidate_pairs: origin_counts.cath,
        clan_candidate_pairs: origin_counts.clan,
        within_candidate_pairs: origin_counts.within,
        refined_domain_pairs,
        homologous_residue_pairs: corpus.len(),
        winning_seed_index: winner.seed_idx,
        winning_vqvae_loss: (winner.loss * 10_000.0).round() / 10_000.0,
        mutual_information_bits: (winner.codebook.mutual_information_bits * 10_000.0).round()
            / 10_000.0,
        expected_bg_score: (winner.codebook.expected_bg_score * 10_000.0).round() / 10_000.0,
        matrix_min_score,
        matrix_max_score,
        matrix_mean_diag,
        min_centroid_occupancy_pct: (winner.codebook.min_occupancy_pct * 100.0).round() / 100.0,
        max_centroid_occupancy_pct: (winner.codebook.max_occupancy_pct * 100.0).round() / 100.0,
        cath_validation,
        cath_test,
        substitution_matrix: winner.codebook.substitution_matrix,
        wrote_weights_path,
        wrote_blosum_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::{extract_3di_descriptors, extract_3di_sequence};
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PolymerGapRun, Residue, SeqHash64, StructureSource,
        TaxId, TopologyMode,
    };
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::p3d::format::P3dChainInput;
    use pvault_storage::p3d::writer::StructureVaultWriter;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;

    #[test]
    fn test_split_accession_normalizers_exclusion_vs_positive_pfam_probe() {
        // Exclusion Normalizer aggressively collapses sp|/tr|, isoforms, and AFDB tiles
        assert_eq!(
            normalize_uniprot_ac_for_exclusion("sp|P12345|TEST_HUMAN"),
            Some("P12345".to_owned())
        );
        assert_eq!(
            normalize_uniprot_ac_for_exclusion("tr|A0A0B4J2F0-2|ISO_HUMAN"),
            Some("A0A0B4J2F0".to_owned())
        );
        assert_eq!(
            normalize_uniprot_ac_for_exclusion("P0A6F5-F2"),
            Some("P0A6F5".to_owned())
        );
        assert_eq!(
            normalize_uniprot_ac_for_exclusion("P0A6F5-2-F3"),
            Some("P0A6F5".to_owned())
        );
        assert_eq!(normalize_uniprot_ac_for_exclusion("1OAI_A"), None);
        assert_eq!(normalize_uniprot_ac_for_exclusion("a.1.1.1"), None);

        // Positive Pfam Probe Normalizer strips sp|/tr| envelopes ONLY, keeping -<N> and -F<M> intact!
        assert_eq!(
            positive_pfam_probe_stems("sp|P12345|TEST_HUMAN"),
            ("P12345", Some("TEST_HUMAN"))
        );
        assert_eq!(
            positive_pfam_probe_stems("tr|Q9Y6K9-2|ISO_HUMAN"),
            ("Q9Y6K9-2", Some("ISO_HUMAN"))
        );
        assert_eq!(positive_pfam_probe_stems("P0A6F5-2"), ("P0A6F5-2", None));
        assert_eq!(positive_pfam_probe_stems("P0A6F5-F2"), ("P0A6F5-F2", None));
    }

    #[test]
    fn test_cath_seqres_projection_gap_overhang_and_fail_closed_envelopes() {
        // 1. Fail closed when seqres_full_len == 0
        assert_eq!(
            project_cath_seqres_domain_slice(100, 0, 0, &[], 1, 80),
            None
        );
        // 2. Fail closed on corrupted/overflowing SEQRES envelope (n_lead + polymer_span_len > full_len)
        assert_eq!(
            project_cath_seqres_domain_slice(100, 110, 20, &[], 21, 100),
            None
        );
        // 3. Valid N-terminal overhang + internal missing-density gap (>= 75% modeled coverage)
        let gaps = [PolymerGapRun {
            atom_idx: 25,
            missing_residues: 4,
        }];
        // span_len=60, n_lead=10, polymer_span=64 -> chain_start1=11, chain_end1=74 <= full_len=80
        // CATH 8..=68 (nominal=61 aa): clamped to 11..=68 -> modeled 54 aa (54/61 = 88.5% >= 75%)
        let proj = project_cath_seqres_domain_slice(60, 80, 10, &gaps, 8, 68);
        assert_eq!(proj, Some((0, 54)));
        // 4. Reject domain with < 75% modeled coverage
        assert_eq!(
            project_cath_seqres_domain_slice(60, 120, 40, &[], 1, 100),
            None
        );
    }

    #[test]
    fn test_cath_tie_averaged_roc1_hierarchy_semantics() {
        let q = CathSuperfamilyKey {
            class: 1,
            arch: 10,
            topo: 8,
            homol: 10,
        };
        let tp_same_h = q;
        let ign_same_t = CathSuperfamilyKey {
            class: 1,
            arch: 10,
            topo: 8,
            homol: 20,
        };
        let fp_diff_t = CathSuperfamilyKey {
            class: 2,
            arch: 40,
            topo: 50,
            homol: 10,
        };
        let ranked = vec![
            (1e-10f64.to_bits(), 50.0f32.to_bits(), 120, tp_same_h),
            (1e-8f64.to_bits(), 45.0f32.to_bits(), 100, ign_same_t), // same C.A.T ignored!
            (1e-5f64.to_bits(), 30.0f32.to_bits(), 70, tp_same_h),   // tied with 1 FP -> +0.5
            (1e-5f64.to_bits(), 30.0f32.to_bits(), 70, fp_diff_t),
            (1e-2f64.to_bits(), 20.0f32.to_bits(), 50, tp_same_h), // after first FP -> 0
        ];
        let roc1 = compute_cath_tie_averaged_roc1(q, &ranked, 3).expect("roc1");
        assert!((roc1 - (1.5 / 3.0)).abs() < 1e-9, "got {roc1}");
    }

    struct TestChainSpec<'a> {
        acc: &'a str,
        sec: Option<&'a str>,
        src: StructureSource,
        res_ang: Option<f32>,
        seq: Vec<Residue>,
    }

    fn push_test_chain(pw: &mut StructureVaultWriter, spec: TestChainSpec<'_>) {
        let len_u16 = u16::try_from(spec.seq.len()).expect("len");
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); spec.seq.len()];
        let atoms = synthesize_ideal_backbone(&spec.seq, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame =
            AnchoredTorsionFrame::from_cartesian(&spec.seq, &atoms, None).expect("frame");
        pw.add_chain(P3dChainInput {
            accession: spec.acc.to_owned(),
            secondary_accession: spec.sec.map(str::to_owned),
            description: "Zero-leakage test chain".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: spec
                .res_ang
                .and_then(ExperimentalResolution::from_angstroms),
            source: spec.src,
            col0_quality_q: if spec.res_ang.is_some() { 0 } else { 95 },
            col1_worst_quality_q: if spec.res_ang.is_some() { 0 } else { 85 },
            residues: spec.seq,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add chain");
    }

    fn build_zero_leakage_fixture_p3d(dir: &Path) -> (std::path::PathBuf, Vec<Residue>) {
        let p3d_path = dir.join("leak_test.p3d");
        let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
        let seq_for = |seed: usize, len: usize| -> Vec<Residue> {
            (0..len)
                .map(|i| Residue::ALL[(i * 7 + seed * 13 + 1) % 20])
                .collect()
        };
        let seq0 = seq_for(0, 60);
        let specs = [
            TestChainSpec {
                acc: "1DLW_A",
                sec: Some("P99999"),
                src: StructureSource::WwPdb,
                res_ang: Some(1.5),
                seq: seq0.clone(),
            },
            TestChainSpec {
                acc: "sp|P99999|VAL_HUMAN",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: seq_for(12, 90),
            },
            TestChainSpec {
                acc: "P99999-2",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: seq_for(13, 90),
            },
            TestChainSpec {
                acc: "P99999-F2",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: seq_for(14, 90),
            },
            TestChainSpec {
                acc: "sp|Q88888|DUP_HUMAN",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: seq0.clone(),
            },
            TestChainSpec {
                acc: "sp|Q77777|CLEAN_HUMAN",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: seq_for(99, 80),
            },
        ];
        for spec in specs {
            push_test_chain(&mut pw, spec);
        }
        pw.finish(&p3d_path).expect("finish");
        (p3d_path, seq0)
    }

    #[test]
    fn test_zero_leakage_exclusion_closes_afdb_isoforms_tiles_and_pre_dedup_cath_val() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (p3d_path, seq0) = build_zero_leakage_fixture_p3d(dir.path());
        let reader = StructureVaultReader::open_path(&p3d_path).expect("open p3d");
        let view = reader.index_view();
        let chains = view.chains();
        let soa = view.soa_3d();
        let meta = reader.metadata();
        let mut val_cid: Option<P3dChainId> = None;
        let mut clean_cid: Option<P3dChainId> = None;
        for idx in 0..chains.len() {
            let cid = P3dChainId::new(u32::try_from(idx).expect("u32")).expect("cid");
            let sid = SeqId::new(cid.get()).expect("sid");
            let acc = meta.get_accession(sid).expect("acc");
            if acc == "1DLW_A" {
                val_cid = Some(cid);
            } else if acc.contains("Q77777") {
                clean_cid = Some(cid);
            }
        }
        let cid_val = val_cid.expect("1DLW_A present");
        let cid_clean = clean_cid.expect("clean chain Q77777 present");

        let mut train_excl = TrainingExclusionSet::default();
        train_excl.add_raw_held_out_cath_domains(
            &reader,
            &[JoinedCathDomain {
                slice: JoinedDomainSlice {
                    p3d_chain_id: cid_val,
                    dom_start0: 5,
                    dom_len: 50,
                    priority_key: view.chain_priority_key(cid_val, Some(50)),
                },
                pdb4_lower: *b"1dlw",
                h_key: CathSuperfamilyKey {
                    class: 1,
                    arch: 10,
                    topo: 8,
                    homol: 10,
                },
                s35: CathS35ClusterId(1),
                resolution_hundredths: 150,
            }],
        );
        assert!(train_excl.excluded_pdb4.contains(b"1dlw"));
        assert!(train_excl.excluded_uniprot_acs.contains("P99999"));
        assert!(
            train_excl
                .excluded_seq_hashes
                .contains(&SeqHash64::compute(&seq0))
        );
        let res_val = reader.unpack_chain_residues(cid_val).expect("res_val");
        assert!(train_excl.is_slice_hash_excluded(SeqHash64::compute(&res_val[5..55])));

        for (idx, chain) in chains.iter().enumerate() {
            let cid = P3dChainId::new(u32::try_from(idx).expect("u32")).expect("cid");
            let sid = SeqId::new(cid.get()).expect("sid");
            let acc = meta.get_accession(sid).expect("acc");
            let sec = reader.secondary_accession(cid);
            let res = train_excl.check_chain(
                cid,
                soa.source(idx).expect("src"),
                &acc,
                sec,
                chain.seq_hash(),
            );
            if cid == cid_clean {
                assert_eq!(res, None, "clean chain {acc} must NOT be excluded");
            } else {
                assert!(
                    res.is_some(),
                    "chain {idx} ({acc}) must be strictly excluded"
                );
            }
        }
        assert_eq!(
            train_excl.check_chain(
                cid_clean,
                StructureSource::AfdbSwissProt,
                "sp|Q88888|DUP_HUMAN",
                None,
                Some(SeqHash64::compute(&seq0)),
            ),
            Some(ChainExclusionReason::ExcludedSeqHash)
        );
    }

    #[test]
    fn test_refine_3d_correspondence_vqvae_adamw_and_karlin_altschul_disqualification() {
        let len = 48usize;
        let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
        let angles_a: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                if i < 20 {
                    (-1.0, -0.8, core::f32::consts::PI)
                } else if i < 26 {
                    (-1.3, 0.4, core::f32::consts::PI)
                } else {
                    (-2.1, 2.2, core::f32::consts::PI)
                }
            })
            .collect();
        let angles_b: Vec<(f32, f32, f32)> = angles_a
            .iter()
            .map(|&(p, s, o)| (p + 0.03, s - 0.02, o))
            .collect();

        let atoms_a = synthesize_ideal_backbone(&seq, &angles_a);
        let atoms_b = synthesize_ideal_backbone(&seq, &angles_b);

        let (tm, pairs) =
            refine_3d_correspondence(&atoms_a, &atoms_b).expect("homologous 3D correspondence");
        assert!(tm >= 0.75, "expected high TM-score, got {tm}");
        assert!(pairs.len() >= 30);

        let desc_a = extract_3di_descriptors(&atoms_a);
        let desc_b = extract_3di_descriptors(&atoms_b);
        let mut corpus = Vec::new();
        for _rep in 0..8 {
            for &(u, v) in &pairs {
                if let (Some(Some(du)), Some(Some(dv))) =
                    (desc_a.get(usize::from(u)), desc_b.get(usize::from(v)))
                {
                    corpus.push(HomologousDescriptorPair { u: *du, v: *dv });
                }
            }
        }
        let (mean, inv_std) = compute_feature_standardization(&corpus);
        let fast_hp = VqVaeTrainHyperparams {
            batch_size: 64,
            warmup_steps: 40,
            vq_steps: 80,
            ..VqVaeTrainHyperparams::default()
        };
        let (w, loss) =
            vqvae::train_single_vqvae_seed_with_params(0, &corpus, mean, inv_std, fast_hp);
        assert!(w.is_all_finite());
        assert!(loss.is_finite());
        let codebook = compile_substitution_matrix_and_order_groups(w, &corpus);
        assert!(codebook.weights.is_all_finite());
        let mat = codebook.substitution_matrix;

        for (i, row) in mat.iter().enumerate().take(20) {
            assert!(
                (1..=11).contains(&row[i]),
                "diagonal mat[{i}][{i}] = {}",
                row[i]
            );
            assert_eq!(row[20], 0);
            assert_eq!(mat[20][i], 0);
            for (j, &val) in row.iter().enumerate().take(20) {
                assert_eq!(val, mat[j][i], "asymmetric mat[{i}][{j}]");
                assert!((-14..=11).contains(&val));
            }
        }
        assert_eq!(mat[20][20], 0);
        assert!((Z_CLAMP - 10.0).abs() < 1e-6);

        // Verify fail-closed disqualification when a seed has non-negative E[S] >= 0
        let mut bad_cb = codebook;
        bad_cb.expected_bg_score = 0.25;
        let bad_cand = TrainedSeedCandidate {
            seed_idx: 0,
            codebook: bad_cb,
            loss: 1.0,
        };
        let only_bad = vec![bad_cand];
        assert!(select_winning_seed_candidate(&only_bad, None).is_err());

        let mut good_cb = codebook;
        good_cb.expected_bg_score = -1.25;
        good_cb.max_diag = 8;
        let good_cand = TrainedSeedCandidate {
            seed_idx: 1,
            codebook: good_cb,
            loss: 1.5,
        };
        let both = vec![bad_cand, good_cand];
        let (winner, _) = select_winning_seed_candidate(&both, None).expect("healthy seed wins");
        assert_eq!(winner.seed_idx, 1);
    }

    #[test]
    fn test_join_p3d_with_pfam_vaults_translates_partial_chain_span_start() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("partial_corpus.p3d");
        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let res_201: Vec<Residue> = (0..201usize)
            .map(|i| Residue::ALL[(i * 7 + 3) % 20])
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); 201];
        let atoms = synthesize_ideal_backbone(&res_201, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let frame = AnchoredTorsionFrame::from_cartesian(&res_201, &atoms, None).expect("frame");

        p3d_writer
            .add_chain(P3dChainInput {
                accession: "sp|P12345|TEST_HUMAN".to_owned(),
                secondary_accession: Some("TEST_HUMAN".to_owned()),
                description: "Partial construct 100..=300".to_owned(),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(99, 201).expect("span"),
                resolution: ExperimentalResolution::from_angstroms(1.5),
                source: StructureSource::WwPdb,
                col0_quality_q: 28,
                col1_worst_quality_q: 38,
                residues: res_201.clone(),
                states_3di,
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .expect("add_chain");
        p3d_writer.finish(&p3d_path).expect("finish p3d");

        let dom_in_bounds: String = res_201[20..120]
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        let dom_sec_in_bounds: String = res_201[101..201]
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        let dom_out_dummy: String = res_201[0..100]
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();

        let stockholm = format!(
            "# STOCKHOLM 1.0\n\
             #=GF ID TestDom\n\
             #=GF AC PF90001.1\n\
             P12345/120-219    {dom_in_bounds}\n\
             TEST_HUMAN/201-300 {dom_sec_in_bounds}\n\
             P12345/50-149     {dom_out_dummy}\n\
             P12345/250-349    {dom_out_dummy}\n\
             //\n"
        );
        let vault_path = dir.path().join("pfam_partial.pvault");
        let mut v_writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| {
            v_writer.add_cluster(c)
        })
        .expect("parse stockholm");
        v_writer.finish(&vault_path).expect("finish vault");

        let p3d_reader = StructureVaultReader::open_path(&p3d_path).expect("open p3d");
        let v_reader =
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open storage"))
                .expect("open vault");
        let joined = join_p3d_with_pfam_vaults(&p3d_reader, &[v_reader], 70);
        let refs = joined.get("PF90001").expect("PF90001 joined");
        let mut starts: Vec<(u16, u16)> = refs.iter().map(|r| (r.dom_start0, r.dom_len)).collect();
        starts.sort_unstable();
        assert_eq!(starts, vec![(20, 100), (101, 100)]);
    }

    #[test]
    fn test_cath_t_fold_3way_split_zero_topology_overlap_including_single_s35() {
        use pvault_storage::p3d::format::{
            ChainCoverageTier, ChainPriorityRankKey, StructuralAccuracyTier,
        };
        use std::collections::HashSet;

        let mut all_cath: HashMap<CathSuperfamilyKey, Vec<JoinedCathDomain>> = HashMap::new();
        let dummy_cid = P3dChainId::new(0).expect("cid");
        let dummy_priority = ChainPriorityRankKey {
            coverage_tier: ChainCoverageTier::FullOrNearFull,
            accuracy_tier: StructuralAccuracyTier::HighResExperimental,
            source_rank: 0,
            exact_len_mismatch: 0,
            quality_key: 180,
            secondary_quality_penalty: 0,
            neg_span_len: std::cmp::Reverse(80),
            chain_id: 0,
        };
        // Populate 200 distinct T-topologies, each with 2 H-superfamilies:
        // H=10 has 2 S35 clusters, H=20 has ONLY 1 S35 cluster (previously leaked into train!).
        for topo in 1u16..=200 {
            for &(homol, n_s35) in &[(10u16, 2u32), (20u16, 1u32)] {
                let h_key = CathSuperfamilyKey {
                    class: 1,
                    arch: 10,
                    topo,
                    homol,
                };
                let doms: Vec<JoinedCathDomain> = (1..=n_s35)
                    .map(|s35_id| JoinedCathDomain {
                        slice: JoinedDomainSlice {
                            p3d_chain_id: dummy_cid,
                            dom_start0: 0,
                            dom_len: 80,
                            priority_key: dummy_priority,
                        },
                        pdb4_lower: *b"1abc",
                        h_key,
                        s35: CathS35ClusterId(s35_id),
                        resolution_hundredths: 180,
                    })
                    .collect();
                all_cath.insert(h_key, doms);
            }
        }

        let splits = split_cath_train_val_test(all_cath, 10, 10);
        let train_topos: HashSet<CathTopologyKey> =
            splits.train_cath.keys().map(|h| h.topology_key()).collect();
        let val_topos: HashSet<CathTopologyKey> = splits
            .raw_val_domains
            .iter()
            .map(|d| d.h_key.topology_key())
            .collect();
        let test_topos: HashSet<CathTopologyKey> = splits
            .raw_test_domains
            .iter()
            .map(|d| d.h_key.topology_key())
            .collect();

        assert!(!train_topos.is_empty());
        assert!(!val_topos.is_empty());
        assert!(!test_topos.is_empty());
        assert!(train_topos.is_disjoint(&val_topos), "Train/Val T-overlap");
        assert!(train_topos.is_disjoint(&test_topos), "Train/Test T-overlap");
        assert!(val_topos.is_disjoint(&test_topos), "Val/Test T-overlap");
        assert_eq!(train_topos.len() + val_topos.len() + test_topos.len(), 200);
    }

    #[test]
    fn test_held_out_seq_homology_index_diagonal_banded_resists_long_decoy_length_bias() {
        let mut idx = HeldOutSeqHomologyIndex::default();
        let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_0001);
        // Add 120 long unrelated 500-aa decoys (far beyond any small-N bypass).
        for _ in 0..120usize {
            let decoy: Vec<Residue> = (0..500).map(|_| Residue::ALL[rng.next_usize(20)]).collect();
            idx.push_domain_slice(&decoy);
        }
        // Add 1 held-out 100-aa target domain.
        let held_out_target: Vec<Residue> =
            (0..100).map(|_| Residue::ALL[rng.next_usize(20)]).collect();
        idx.push_domain_slice(&held_out_target);
        idx.rebuild_csr();
        assert_eq!(idx.num_domains(), 121);

        // Construct a realistic stochastic ~35%-ID twilight-zone homolog (preserving ~35% exact
        // amino acid identity and ~60% Murphy-8 biochemical group conservation, without artificial
        // periodic spacing that eliminates all k-mers).
        let mut homolog_35 = held_out_target.clone();
        for slot in &mut homolog_35 {
            let draw = rng.next_usize(100);
            if draw >= 36 {
                *slot = if draw < 62 {
                    match *slot {
                        Residue::L => Residue::I,
                        Residue::I => Residue::V,
                        Residue::V | Residue::M => Residue::L,
                        Residue::A => Residue::G,
                        Residue::G => Residue::A,
                        Residue::S => Residue::T,
                        Residue::T => Residue::S,
                        Residue::F => Residue::Y,
                        Residue::Y => Residue::W,
                        Residue::W => Residue::F,
                        Residue::D => Residue::E,
                        Residue::E => Residue::D,
                        Residue::N => Residue::Q,
                        Residue::Q => Residue::N,
                        Residue::K => Residue::R,
                        Residue::R | Residue::H => Residue::K,
                        other => Residue::ALL[(other.as_usize() + 5) % 20],
                    }
                } else {
                    Residue::ALL[(slot.as_usize() + 7) % 20]
                };
            }
        }
        let exact_matches = held_out_target
            .iter()
            .zip(homolog_35.iter())
            .filter(|(a, b)| a == b)
            .count();
        assert!(
            (30..=42).contains(&exact_matches),
            "test fixture must sit squarely in 30-42% twilight-zone ID (got {exact_matches}%)"
        );
        let unrelated: Vec<Residue> = (0..100).map(|_| Residue::ALL[rng.next_usize(20)]).collect();

        let mut scratch = SeqHomologyScreenScratch::new();
        assert!(
            idx.is_homologous(&homolog_35, &mut scratch),
            "diagonal-banded Stage-0 + Local SW must catch 35%-ID homolog despite 120 500-aa decoys"
        );
        assert!(
            !idx.is_homologous(&unrelated, &mut scratch),
            "unrelated 100-aa sequence must not be falsely excluded"
        );
    }

    fn build_pfam_clan_exclusion_fixture(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        let mk_seq = |r: &mut SplitMix64| -> Vec<Residue> {
            (0..90).map(|_| Residue::ALL[r.next_usize(20)]).collect()
        };
        let to_str = |s: &[Residue]| -> String {
            s.iter().map(|r| char::from(r.to_ascii_upper())).collect()
        };

        let held_val_seq = mk_seq(&mut rng);
        let pf_a_other_seq = mk_seq(&mut rng);
        let pf_b_clan_seq = mk_seq(&mut rng);
        let pf_c_clean_seq = mk_seq(&mut rng);
        let pf_d_clean_seq = mk_seq(&mut rng);
        let mut pf_d_homolog_seq = held_val_seq.clone();
        for (pos, slot) in pf_d_homolog_seq.iter_mut().enumerate() {
            if pos % 2 == 1 {
                *slot = Residue::ALL[(slot.as_usize() + 5) % 20];
            }
        }

        let p3d_path = dir.join("pfam_clan_excl.p3d");
        let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
        for spec in [
            TestChainSpec {
                acc: "2ABC_A",
                sec: Some("P11111"),
                src: StructureSource::WwPdb,
                res_ang: Some(1.6),
                seq: held_val_seq.clone(),
            },
            TestChainSpec {
                acc: "sp|P22222|PFA_OTHER",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: pf_a_other_seq.clone(),
            },
            TestChainSpec {
                acc: "sp|P33333|PFB_CLAN",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: pf_b_clan_seq.clone(),
            },
            TestChainSpec {
                acc: "sp|P44444|PFC_CLEAN",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: pf_c_clean_seq.clone(),
            },
            TestChainSpec {
                acc: "sp|P55555|PFD_HOM",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: pf_d_homolog_seq.clone(),
            },
            TestChainSpec {
                acc: "sp|P66666|PFD_CLEAN",
                sec: None,
                src: StructureSource::AfdbSwissProt,
                res_ang: None,
                seq: pf_d_clean_seq.clone(),
            },
        ] {
            push_test_chain(&mut pw, spec);
        }
        pw.finish(&p3d_path).expect("finish p3d");

        let stockholm = format!(
            "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF99001.1\nP11111/1-90 {}\nP22222/1-90 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF99002.1\nP33333/1-90 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FamC\n#=GF AC PF99003.1\nP44444/1-90 {}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FamD\n#=GF AC PF99004.1\nP55555/1-90 {}\nP66666/1-90 {}\n//\n",
            to_str(&held_val_seq),
            to_str(&pf_a_other_seq),
            to_str(&pf_b_clan_seq),
            to_str(&pf_c_clean_seq),
            to_str(&pf_d_homolog_seq),
            to_str(&pf_d_clean_seq),
        );
        let vault_path = dir.join("pfam_clan_excl.pvault");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| vw.add_cluster(c))
            .expect("parse stockholm");
        vw.finish(&vault_path).expect("finish vault");
        (p3d_path, vault_path)
    }

    #[test]
    fn test_pfam_family_clan_and_seq_homology_exclusion_inside_join_filtered() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (p3d_path, vault_path) = build_pfam_clan_exclusion_fixture(dir.path());
        let p3d = StructureVaultReader::open_path(&p3d_path).expect("open p3d");
        let vault = VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open"))
            .expect("open vault");
        let held_cid = p3d
            .resolve_primary_chain_id_for_selector("2ABC_A")
            .expect("2ABC_A");

        let mut exclusions = TrainingExclusionSet::default();
        exclusions.add_raw_held_out_cath_domains_for_split(
            &p3d,
            &[JoinedCathDomain {
                slice: JoinedDomainSlice {
                    p3d_chain_id: held_cid,
                    dom_start0: 0,
                    dom_len: 90,
                    priority_key: p3d.index_view().chain_priority_key(held_cid, Some(90)),
                },
                pdb4_lower: *b"2abc",
                h_key: CathSuperfamilyKey {
                    class: 1,
                    arch: 10,
                    topo: 8,
                    homol: 10,
                },
                s35: CathS35ClusterId(1),
                resolution_hundredths: 160,
            }],
            CathTopologySplit::Test,
        );

        let mut pfam_to_clan: HashMap<String, String> = HashMap::new();
        pfam_to_clan.insert("PF99001".to_owned(), "CL0001".to_owned());
        pfam_to_clan.insert("PF99002".to_owned(), "CL0001".to_owned());
        pfam_to_clan.insert("PF99003".to_owned(), "CL0002".to_owned());

        let mut stats = ZeroLeakageStats::default();
        let joined = join_p3d_with_pfam_vaults_filtered(
            &p3d,
            &[vault],
            &pfam_to_clan,
            70,
            &exclusions,
            &mut stats,
        );

        assert!(!joined.contains_key("PF99001"));
        assert!(!joined.contains_key("PF99002"));
        assert_eq!(joined.get("PF99003").map(Vec::len), Some(1));
        assert_eq!(joined.get("PF99004").map(Vec::len), Some(1));
        assert!(stats.excluded_cath_test_chains >= 1);
        assert!(stats.excluded_pfam_families >= 2);
        assert_eq!(stats.excluded_pfam_clans, 1);
        assert!(stats.excluded_p3d_chains_by_pfam_or_clan >= 2);
        assert_eq!(stats.excluded_p3d_chains_by_seq_homology, 1);
    }
}
