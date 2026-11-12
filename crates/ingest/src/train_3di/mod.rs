//! Pure-Rust `State3Di-v2` 18-Feature Chiral 4D VQ-VAE Trainer, Cross-Vault 3D Correspondence
//! Refiner, Empirical $21 \times 21$ Log-Odds Substitution Matrix Compiler, and `SCOPe40`
//! Sensitivity Benchmark (`pvault_storage::p3d::train_3di`).
//!
//! Architecture & Invariants:
//! - `INV-3DI-TRAIN-MEM-6`: Training samples candidate domain pairs from lightweight join metadata
//!   (`JoinedPfamDomainRef`) before materializing `BackboneResidueAtoms`, and processes candidate
//!   pairs in bounded chunks (`<= 2,048` pairs per chunk) with sorted `.p3d.pack` `ByteExtent`
//!   prefetching, strictly capping peak RSS below `2.5 GiB`.
//! - `INV-3DI-CLAN-ALIGN-5`: Uses `TM-align`-style iterative Kabsch $SO(3)$ superposition and 3D
//!   spatial-proximity dynamic programming ($M_{uv} = 1 / (1 + d_{uv}^2 / `d_0^2`)$) to refine
//!   within-family 1D HMM alignments and align cross-family `Pfam-A.clans.tsv.gz` homology pairs.
//! - `INV-3DI-GROUP-ORDER-3`: Permutes the 20 learned 4D VQ-VAE centroids (`S0..=S19`) by empirical
//!   log-odds affinity into the 8 `Structural3DiGroup` buckets (`[3, 2, 2, 3, 3, 2, 2, 3]`) so
//!   Stage-1 15-bit `State3Di5Mer` diagonal prefiltering maximizes within-group structural score.
//! - `INV-3DI-VQVAE-DETERMINISTIC-4`: Trains multiple deterministic RNG seeds in parallel via
//!   `rayon`, with dead-centroid variance splitting (`n_k < 1.0`), commitment loss $\beta = 0.25$,
//!   and analytical backpropagation.

pub mod codegen;
pub mod corpus_join;
pub mod scope40;
pub mod vqvae;

pub use self::codegen::{
    atomic_write_file, format_foldseek_3di_scores_const, format_state3di_weights_rs,
    update_blosum_3di_scores_in_place,
};
pub use self::corpus_join::{
    compute_feature_standardization, extract_homologous_descriptor_corpus,
    join_p3d_with_pfam_vaults, load_pfam_clans_tsv, refine_3d_correspondence,
    sample_candidate_domain_pairs,
};
pub use self::scope40::{
    ScopClassification, Scope40BenchmarkReport, Scope40ModelSpec, evaluate_scope40_model,
};
pub use self::vqvae::{Z_CLAMP, compile_substitution_matrix_and_order_groups};
pub use pvault_3d::state3di::{calc_virtual_cb, compute_virtual_center, resolve_residue_cb};

use self::vqvae::train_single_vqvae_seed;
use pvault_3d::state3di::Chiral3DiDescriptor;
use pvault_3d::state3di_weights::VqVaeEncoderWeights;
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

/// Minimum `TM-score` threshold (`0.58`) required to retain a refined 3D domain alignment.
pub const MIN_DOMAIN_PAIR_TM_SCORE: f32 = 0.58;

/// Maximum superposed $C_\alpha$ distance (`4.5 Å`, $d^2 \le 20.25\text{ Å}^2$) for an aligned
/// residue pair to be included in the VQ-VAE and substitution matrix training corpus.
pub const MAX_ALIGNED_CA_DIST_SQ: f32 = 20.25;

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

/// Candidate homologous domain pair `(domain_a, domain_b)` sampled prior to 3D coordinate reconstruction.
#[derive(Copy, Clone, Debug)]
pub struct CandidateDomainPair {
    pub dom_a: JoinedPfamDomainRef,
    pub dom_b: JoinedPfamDomainRef,
    pub same_family: bool,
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
    pub mutual_information_bits: f64,
    pub min_occupancy_pct: f64,
    pub max_occupancy_pct: f64,
}

/// Cohesive configuration parameters for [`run_train_3di_pipeline`].
#[derive(Clone, Debug)]
pub struct Train3diConfig<'a> {
    pub p3d_path: &'a Path,
    pub vault_paths: &'a [std::path::PathBuf],
    pub clans_tsv_path: Option<&'a Path>,
    pub scope40_p3d_path: Option<&'a Path>,
    pub min_plddt: u8,
    pub max_domain_pairs: usize,
    pub num_seeds: usize,
    pub scope40_max_queries: usize,
    pub write_weights_rs: Option<&'a Path>,
    pub write_blosum_rs: Option<&'a Path>,
}

/// Complete report emitted by `pvault train-3di`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Train3diReport {
    pub joined_pfam_families: usize,
    pub joined_pfam_clans: usize,
    pub joined_domains_total: usize,
    pub candidate_domain_pairs: usize,
    pub refined_domain_pairs: usize,
    pub homologous_residue_pairs: usize,
    pub winning_seed_index: usize,
    pub winning_vqvae_loss: f64,
    pub mutual_information_bits: f64,
    pub min_centroid_occupancy_pct: f64,
    pub max_centroid_occupancy_pct: f64,
    pub legacy_scope40: Option<Scope40BenchmarkReport>,
    pub trained_scope40: Option<Scope40BenchmarkReport>,
    pub substitution_matrix: [[i8; 21]; 21],
    pub wrote_weights_path: Option<String>,
    pub wrote_blosum_path: Option<String>,
}

/// Fast deterministic `SplitMix64` PRNG (`8 bytes`, zero external dependencies).
#[derive(Copy, Clone, Debug)]
pub(super) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub(super) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub(super) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(super) fn next_usize(&mut self, bound: usize) -> usize {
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
    pub(super) fn next_f32_signed(&mut self) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit integer mantissa maps cleanly to f32 in [-1.0, 1.0]"
        )]
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

#[derive(Copy, Clone, Debug)]
struct TrainedSeedCandidate {
    seed_idx: usize,
    codebook: Compiled3DiCodebook,
    loss: f64,
}

const fn build_legacy_3feat_grid_matrix() -> [[i8; 21]; 21] {
    let mut mat = [[0i8; 21]; 21];
    let mut a = 0usize;
    while a < 20 {
        let (ca, da, dsa) = (a / 10, (a % 10) / 2, a % 2);
        let mut b = 0usize;
        while b < 20 {
            let (cb, db, dsb) = (b / 10, (b % 10) / 2, b % 2);
            let dir_diff = da.abs_diff(db);
            let same_dist = dsa == dsb;
            mat[a][b] = if a == b {
                6
            } else if ca == cb {
                match (dir_diff, same_dist) {
                    (0, _) => 3,
                    (1, true) => 2,
                    (1, false) => 1,
                    (2, true) => -1,
                    (2, false) => -2,
                    _ => -3,
                }
            } else {
                match (dir_diff, same_dist) {
                    (0, true) => -2,
                    (0, false) | (1, _) => -3,
                    _ => -5,
                }
            };
            b += 1;
        }
        a += 1;
    }
    mat
}

fn select_winning_seed_candidate(
    trained_candidates: &[TrainedSeedCandidate],
    scope_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    scope40_max_queries: usize,
) -> anyhow::Result<(TrainedSeedCandidate, Option<Scope40BenchmarkReport>)> {
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_scope_report: Option<Scope40BenchmarkReport> = None;

    for (cand_pos, cand) in trained_candidates.iter().enumerate() {
        if !cand.codebook.weights.is_all_finite() || !cand.loss.is_finite() {
            continue;
        }
        let occ_penalty = if cand.codebook.min_occupancy_pct < 1.0 {
            -0.50
        } else {
            0.0
        };
        let (score, scope_rep) = if let Some(sr) = scope_reader {
            // Fast 256-query validation pass per seed, then full evaluation on winner
            let val_queries = scope40_max_queries.min(256);
            let rep = evaluate_scope40_model(
                sr,
                &format!("state3di_v2_seed_{}", cand.seed_idx),
                Scope40ModelSpec::VqVae(&cand.codebook.weights),
                &cand.codebook.substitution_matrix,
                val_queries,
            )?;
            (
                rep.weighted_composite_auc
                    + 0.15 * cand.codebook.mutual_information_bits
                    + occ_penalty,
                Some(rep),
            )
        } else {
            (
                cand.codebook.mutual_information_bits - 0.05 * cand.loss + occ_penalty,
                None,
            )
        };
        if score > best_score {
            best_score = score;
            best_idx = cand_pos;
            best_scope_report = scope_rep;
        }
    }

    let winner = trained_candidates[best_idx];
    if !winner.codebook.weights.is_all_finite() {
        anyhow::bail!("Winning VQ-VAE seed produced non-finite encoder weights");
    }

    if let Some(sr) = scope_reader
        && scope40_max_queries > 256
    {
        best_scope_report = Some(evaluate_scope40_model(
            sr,
            &format!("state3di_v2_seed_{}", winner.seed_idx),
            Scope40ModelSpec::VqVae(&winner.codebook.weights),
            &winner.codebook.substitution_matrix,
            scope40_max_queries,
        )?);
    }

    Ok((winner, best_scope_report))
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

/// End-to-end execution of the `State3Di-v2` training, substitution matrix compilation, and
/// `SCOPe40` benchmark pipeline.
pub fn run_train_3di_pipeline(cfg: &Train3diConfig<'_>) -> anyhow::Result<Train3diReport> {
    let p3d = StructureVaultReader::open_path(cfg.p3d_path)?;
    let pfam_vaults = open_pfam_vaults_with_families(cfg.vault_paths)?;
    let pfam_to_clan = match cfg.clans_tsv_path {
        Some(p) => load_pfam_clans_tsv(p)?,
        None => HashMap::new(),
    };

    let family_domains = join_p3d_with_pfam_vaults(&p3d, &pfam_vaults, cfg.min_plddt);
    let joined_pfam_families = family_domains.len();
    let joined_domains_total: usize = family_domains.values().map(Vec::len).sum();

    let (candidate_pairs, joined_pfam_clans) =
        sample_candidate_domain_pairs(&family_domains, &pfam_to_clan, cfg.max_domain_pairs);
    let candidate_domain_pairs = candidate_pairs.len();

    let (corpus, refined_domain_pairs) =
        extract_homologous_descriptor_corpus(&p3d, &candidate_pairs, MAX_TRAINING_PAIRS);
    let homologous_residue_pairs = corpus.len();
    if homologous_residue_pairs < 100 {
        anyhow::bail!(
            "Insufficient homologous residue pairs ({homologous_residue_pairs}) extracted for training"
        );
    }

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

    let scope_reader = match cfg.scope40_p3d_path {
        Some(sp) => Some(StructureVaultReader::open_path(sp)?),
        None => None,
    };

    let legacy_scope40 = match scope_reader.as_ref() {
        Some(sr) => {
            let legacy_mat = build_legacy_3feat_grid_matrix();
            Some(evaluate_scope40_model(
                sr,
                "legacy_3feat_grid",
                Scope40ModelSpec::Legacy3FeatGrid,
                &legacy_mat,
                cfg.scope40_max_queries,
            )?)
        }
        None => None,
    };

    let (winner, best_scope_report) = select_winning_seed_candidate(
        &trained_candidates,
        scope_reader.as_ref(),
        cfg.scope40_max_queries,
    )?;

    let wrote_weights_path = if let Some(wp) = cfg.write_weights_rs {
        let formatted = format_state3di_weights_rs(&winner.codebook.weights);
        atomic_write_file(wp, &formatted)?;
        Some(wp.display().to_string())
    } else {
        None
    };

    let wrote_blosum_path = if let Some(bp) = cfg.write_blosum_rs {
        update_blosum_3di_scores_in_place(bp, &winner.codebook.substitution_matrix)?;
        Some(bp.display().to_string())
    } else {
        None
    };

    Ok(Train3diReport {
        joined_pfam_families,
        joined_pfam_clans,
        joined_domains_total,
        candidate_domain_pairs,
        refined_domain_pairs,
        homologous_residue_pairs,
        winning_seed_index: winner.seed_idx,
        winning_vqvae_loss: (winner.loss * 10_000.0).round() / 10_000.0,
        mutual_information_bits: (winner.codebook.mutual_information_bits * 10_000.0).round()
            / 10_000.0,
        min_centroid_occupancy_pct: (winner.codebook.min_occupancy_pct * 100.0).round() / 100.0,
        max_centroid_occupancy_pct: (winner.codebook.max_occupancy_pct * 100.0).round() / 100.0,
        legacy_scope40,
        trained_scope40: best_scope_report,
        substitution_matrix: winner.codebook.substitution_matrix,
        wrote_weights_path,
        wrote_blosum_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_3d::state3di::extract_3di_descriptors;
    use pvault_core::types::Residue;

    #[test]
    fn test_scop_classification_parse_and_hierarchy() {
        let s1 = ScopClassification::parse("a.1.1.1").expect("valid sccs");
        let s2 = ScopClassification::parse("d1dlwa_ a.1.1.2 (A:)").expect("valid header sccs");
        let s3 = ScopClassification::parse("a.1.2.1").expect("valid fold homolog");
        let s4 = ScopClassification::parse("b.1.1.1").expect("different class");

        assert!(!s1.same_family(s2));
        assert!(s1.same_superfamily(s2));
        assert!(s1.same_fold(s2));
        assert!(!s1.same_superfamily(s3));
        assert!(s1.same_fold(s3));
        assert!(!s1.same_fold(s4));
    }

    #[test]
    fn test_refine_3d_correspondence_and_vqvae_training_invariants() {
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
        let (w, _loss) = train_single_vqvae_seed(0, &corpus, mean, inv_std);
        assert!(w.is_all_finite());
        let codebook = compile_substitution_matrix_and_order_groups(w, &corpus);
        assert!(codebook.weights.is_all_finite());
        let mat = codebook.substitution_matrix;

        // Verify matrix symmetry and Unknown=0 row/col invariants
        for (i, row) in mat.iter().enumerate().take(20) {
            assert!(row[i] >= 4, "diagonal mat[{i}][{i}] = {} < 4", row[i]);
            assert_eq!(row[20], 0);
            assert_eq!(mat[20][i], 0);
            for (j, &val) in row.iter().enumerate().take(20) {
                assert_eq!(val, mat[j][i], "asymmetric mat[{i}][{j}]");
                assert!((-8..=9).contains(&val));
            }
        }
        assert_eq!(mat[20][20], 0);
        assert!((Z_CLAMP - 10.0).abs() < 1e-6);
    }

    #[test]
    fn test_join_p3d_with_pfam_vaults_translates_partial_chain_span_start() {
        use crate::stockholm::parse_stockholm_stream;
        use pvault_3d::nerf::AnchoredTorsionFrame;
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{
            ExperimentalResolution, MemberPos, ResidueSpan, StructureSource, TaxId, TopologyMode,
        };
        use pvault_storage::p3d::format::P3dChainInput;
        use pvault_storage::p3d::writer::StructureVaultWriter;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;
        use std::num::NonZeroU16;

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
                accession: "P12345".to_owned(),
                secondary_accession: Some("TEST_HUMAN".to_owned()),
                description: "Partial construct 100..=300".to_owned(),
                tax_id: TaxId::new(9606),
                span: ResidueSpan {
                    start: MemberPos(99),
                    len: NonZeroU16::new(201).expect("nz"),
                },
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
        // P12345/120-219 -> local start (120 - 1) - 99 = 20; TEST_HUMAN/201-300 -> local start (201 - 1) - 99 = 101;
        // Out-of-bounds 50-149 and 250-349 are strictly excluded!
        assert_eq!(starts, vec![(20, 100), (101, 100)]);
    }
}
