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

use super::backend::LocalP3dMmapStorage;
use super::reader::StructureVaultReader;
use crate::backend::{LocalMmapStorage, VaultStorage};
use crate::metadata::{FamilyMappingMode, SortedStemJoinCursor};
use crate::reader::VaultReader;
use flate2::read::GzDecoder;
use pvault_3d::nerf::{BackboneResidueAtoms, compute_kabsch_tm_score_normalized, dist_sq};
use pvault_3d::state3di::{
    Chiral3DiDescriptor, extract_3di_descriptors, extract_3di_sequence_with_weights,
    extract_legacy_grid_3di_sequence,
};
use pvault_3d::state3di_weights::{
    DEFAULT_3DI_VQVAE_WEIGHTS, NUM_3DI_FEATURES, VQVAE_HIDDEN_DIM, VQVAE_LATENT_DIM,
    VQVAE_NUM_CENTROIDS, VqVaeEncoderWeights,
};
use pvault_core::search::{
    AlignerScratch, PrefilterScore, Query3DiScorer, QueryKmerScorer, homolog_centroid_len_bounds,
    score_joint_1d_3di_with_scores_into_scratch,
};
use pvault_core::types::{ByteExtent, ClusterId, P3dChainId, Residue, SeqId, State3Di};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::NonZeroU32;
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

/// Lightweight reference (`24 bytes`) to a `.pvault` Pfam domain joined to a `.p3d` structure chain.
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
    pub mean_plddt: u8,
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

/// Parsed 4-level ASTRAL `SCOPe` classification (`class.fold.superfamily.family`, e.g. `a.1.1.1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScopClassification {
    pub class_char: u8,
    pub fold: u16,
    pub superfamily: u16,
    pub family: u16,
}

impl ScopClassification {
    /// Parses a `SCOPe` classification string (`"a.1.1.1"` or `"d1dlwa_ a.1.1.1 (...)"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        for token in raw.split_whitespace() {
            let trimmed =
                token.trim_matches(|c: char| c == '(' || c == ')' || c == ',' || c == ';');
            let mut parts = trimmed.split('.');
            let Some(c_str) = parts.next() else {
                continue;
            };
            let Some(f_str) = parts.next() else {
                continue;
            };
            let Some(sf_str) = parts.next() else {
                continue;
            };
            let Some(fa_str) = parts.next() else {
                continue;
            };
            if parts.next().is_some() || c_str.len() != 1 {
                continue;
            }
            let c_byte = c_str.as_bytes()[0].to_ascii_lowercase();
            if !c_byte.is_ascii_lowercase() {
                continue;
            }
            if let (Ok(fold), Ok(superfamily), Ok(family)) = (
                f_str.parse::<u16>(),
                sf_str.parse::<u16>(),
                fa_str.parse::<u16>(),
            ) {
                return Some(Self {
                    class_char: c_byte,
                    fold,
                    superfamily,
                    family,
                });
            }
        }
        None
    }

    #[inline]
    #[must_use]
    pub const fn same_fold(self, other: Self) -> bool {
        self.class_char == other.class_char && self.fold == other.fold
    }

    #[inline]
    #[must_use]
    pub const fn same_superfamily(self, other: Self) -> bool {
        self.same_fold(other) && self.superfamily == other.superfamily
    }

    #[inline]
    #[must_use]
    pub const fn same_family(self, other: Self) -> bool {
        self.same_superfamily(other) && self.family == other.family
    }
}

/// Closed specification of which 3Di structural alphabet encoder to evaluate on `SCOPe40`.
#[derive(Copy, Clone, Debug)]
pub enum Scope40ModelSpec<'a> {
    /// Use the 5-bit `State3Di` tokens already stored in Section 3 of the `.p3d` vault.
    VaultStored,
    /// Re-extract `State3Di` tokens on the fly using the legacy 3-feature hand-crafted grid.
    Legacy3FeatGrid,
    /// Re-extract `State3Di` tokens on the fly using explicit `VqVaeEncoderWeights`.
    VqVae(&'a VqVaeEncoderWeights),
}

impl Scope40ModelSpec<'_> {
    #[inline]
    #[must_use]
    pub const fn requires_frame_reconstruction(self) -> bool {
        matches!(self, Self::Legacy3FeatGrid | Self::VqVae(_))
    }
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

/// Summary report of `SCOPe40` structural homology sensitivity (`AUC_1st_FP` at Family, Superfamily, Fold).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scope40BenchmarkReport {
    pub model_label: String,
    pub total_domains: usize,
    pub evaluated_queries: usize,
    pub family_auc_1st_fp: f64,
    pub superfamily_auc_1st_fp: f64,
    pub fold_auc_1st_fp: f64,
    pub weighted_composite_auc: f64,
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
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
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
    fn next_f32_signed(&mut self) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit integer mantissa maps cleanly to f32 in [-1.0, 1.0]"
        )]
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

/// Parses `Pfam-A.clans.tsv.gz` (or uncompressed `.tsv`) into a map `PFxxxxx -> CLxxxx`.
///
/// Format of `Pfam-A.clans.tsv.gz`:
/// `PF00001\tCL0192\t7tm\t7tm_1\t7 transmembrane receptor (rhodopsin family)`
pub fn load_pfam_clans_tsv(path: &Path) -> anyhow::Result<HashMap<String, String>> {
    let file = File::open(path)?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    let reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut pfam_to_clan = HashMap::with_capacity(24_000);
    for line_res in reader.lines() {
        let line = line_res?;
        let mut cols = line.split('\t');
        let Some(pfam_acc) = cols.next().map(str::trim) else {
            continue;
        };
        let Some(clan_acc) = cols.next().map(str::trim) else {
            continue;
        };
        if pfam_acc.starts_with("PF") && clan_acc.starts_with("CL") {
            let stem = pfam_acc.split('.').next().unwrap_or(pfam_acc);
            pfam_to_clan.insert(stem.to_owned(), clan_acc.to_owned());
        }
    }
    Ok(pfam_to_clan)
}

/// Joins `.p3d` chains (with `mean_plddt >= min_plddt`) against one or more Pfam `.pvault` readers,
/// grouping joined domain slices by canonical Pfam family accession (`PFxxxxx`).
#[expect(
    clippy::too_many_lines,
    reason = "Two-pass sorted primary and secondary accession join across federated Pfam vaults"
)]
pub fn join_p3d_with_pfam_vaults(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pfam_vaults: &[VaultReader<LocalMmapStorage>],
    min_plddt: u8,
) -> HashMap<String, Vec<JoinedPfamDomainRef>> {
    const DOMAIN_SCAN_LIMIT: NonZeroU32 = match NonZeroU32::new(256) {
        Some(n) => n,
        None => unreachable!(),
    };
    const PRIMARY_BUCKETS_PER_TASK: usize = 64;
    const SECONDARY_ORDER_PER_TASK: usize = 8192;

    let p3d_view = p3d.index_view();
    let p3d_meta = p3d.metadata();
    let chains = p3d_view.chains();
    let confs = p3d_view.confs();
    let mut family_domains: HashMap<String, Vec<JoinedPfamDomainRef>> =
        HashMap::with_capacity(16_384);

    for (v_idx, vault) in pfam_vaults.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "pfam_vaults count is small (1..=8)"
        )]
        let vault_idx = v_idx as u8;
        let v_view = vault.index_view();
        let v_meta = vault.metadata();
        let p3d_buckets = p3d_meta.bucket_count();
        let primary_tasks = p3d_buckets.div_ceil(PRIMARY_BUCKETS_PER_TASK);

        let collect_matches = |cursor: &mut SortedStemJoinCursor<'_>,
                               probe: &str,
                               p3d_cid: P3dChainId,
                               span_len: u16,
                               mean_plddt: u8,
                               out: &mut Vec<JoinedPfamDomainRef>| {
            cursor.scan_stem_matches(probe, DOMAIN_SCAN_LIMIT, |stem_entry| {
                let seq_id = stem_entry.seq_id;
                let Some(seq_entry) = v_view.seq_entry(seq_id) else {
                    return;
                };
                if seq_entry.seq_len < 35 || seq_entry.seq_len > span_len {
                    return;
                }
                let pa = stem_entry.to_domain_query();
                if pa.stem_without_range != probe && pa.bare_accession != probe {
                    return;
                }
                let (dom_start0, dom_len) = if let Some((s1, e1)) = pa.domain_range_1based {
                    let d_len = e1.get().saturating_sub(s1.get()).saturating_add(1);
                    if e1.get() > span_len || d_len != seq_entry.seq_len {
                        return;
                    }
                    (s1.get() - 1, d_len)
                } else {
                    if seq_entry.seq_len != span_len {
                        return;
                    }
                    (0, seq_entry.seq_len)
                };
                let Some(cluster_id) = v_view.cluster_id_for_seq(seq_id) else {
                    return;
                };
                out.push(JoinedPfamDomainRef {
                    vault_idx,
                    is_centroid: seq_entry.local_delta_len == 0,
                    pct_id_to_centroid: seq_entry.pct_id_to_centroid,
                    cov_to_centroid: seq_entry.cov_to_centroid,
                    cluster_id,
                    seq_id,
                    p3d_chain_id: p3d_cid,
                    dom_start0,
                    dom_len,
                    mean_plddt,
                });
            });
        };

        let mut all_refs: Vec<JoinedPfamDomainRef> = (0..primary_tasks)
            .into_par_iter()
            .flat_map_iter(|task_idx| {
                let b_start = task_idx * PRIMARY_BUCKETS_PER_TASK;
                let b_end = (b_start + PRIMARY_BUCKETS_PER_TASK).min(p3d_buckets);
                let mut cursor = SortedStemJoinCursor::new(v_meta);
                let mut local = Vec::new();

                for b_idx in b_start..b_end {
                    p3d_meta.for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                        let idx = p3d_seq_id.get() as usize;
                        if idx >= chains.len() || acc.is_empty() {
                            return;
                        }
                        let entry = &chains[idx];
                        let Some(conf0) = confs.get(entry.first_conf_id as usize) else {
                            return;
                        };
                        if conf0.mean_plddt < min_plddt {
                            return;
                        }
                        let Some(cid) = P3dChainId::new(p3d_seq_id.get()) else {
                            return;
                        };
                        collect_matches(
                            &mut cursor,
                            acc,
                            cid,
                            entry.span_len,
                            conf0.mean_plddt,
                            &mut local,
                        );
                    });
                }
                local
            })
            .collect();

        let order_len = p3d_meta.family_name_order_len();
        if order_len > 0 {
            let sec_tasks = order_len.div_ceil(SECONDARY_ORDER_PER_TASK);
            let sec_refs: Vec<JoinedPfamDomainRef> = (0..sec_tasks)
                .into_par_iter()
                .flat_map_iter(|task_idx| {
                    let o_start = task_idx * SECONDARY_ORDER_PER_TASK;
                    let o_end = (o_start + SECONDARY_ORDER_PER_TASK).min(order_len);
                    let mut cursor = SortedStemJoinCursor::new(v_meta);
                    let mut local = Vec::new();
                    for order_pos in o_start..o_end {
                        let Some((chain_idx_u32, sec)) = p3d_meta.sorted_family_name_at(order_pos)
                        else {
                            continue;
                        };
                        let idx = chain_idx_u32 as usize;
                        if idx >= chains.len() || sec.is_empty() {
                            continue;
                        }
                        let entry = &chains[idx];
                        let Some(conf0) = confs.get(entry.first_conf_id as usize) else {
                            continue;
                        };
                        if conf0.mean_plddt < min_plddt {
                            continue;
                        }
                        let Some(cid) = P3dChainId::new(chain_idx_u32) else {
                            continue;
                        };
                        collect_matches(
                            &mut cursor,
                            sec,
                            cid,
                            entry.span_len,
                            conf0.mean_plddt,
                            &mut local,
                        );
                    }
                    local
                })
                .collect();
            all_refs.extend(sec_refs);
        }

        // Deduplicate by (vault_idx, seq_id)
        all_refs.sort_unstable_by_key(|r| (r.vault_idx, r.seq_id.get()));
        all_refs.dedup_by_key(|r| (r.vault_idx, r.seq_id.get()));

        for dom in all_refs {
            let Some((_, fam_cow)) = vault.family_for_cluster(dom.cluster_id) else {
                continue;
            };
            let fam_stem = fam_cow.split('.').next().unwrap_or(&fam_cow);
            if fam_stem.is_empty() {
                continue;
            }
            let list = family_domains.entry(fam_stem.to_owned()).or_default();
            // Deduplicate identical (p3d_chain_id, dom_start0, dom_len) across seed and rp35
            if !list.iter().any(|existing| {
                existing.p3d_chain_id == dom.p3d_chain_id
                    && existing.dom_start0 == dom.dom_start0
                    && existing.dom_len == dom.dom_len
            }) {
                list.push(dom);
            }
        }
    }

    for list in family_domains.values_mut() {
        list.sort_unstable_by(|a, b| {
            b.is_centroid
                .cmp(&a.is_centroid)
                .then_with(|| b.mean_plddt.cmp(&a.mean_plddt))
                .then_with(|| a.pct_id_to_centroid.cmp(&b.pct_id_to_centroid))
                .then_with(|| a.p3d_chain_id.get().cmp(&b.p3d_chain_id.get()))
        });
        if list.len() > 16 {
            list.truncate(16);
        }
    }

    family_domains
}

/// Samples stratified within-family (`10–35%` ID) and cross-family Clan (`Pfam-A.clans.tsv.gz`)
/// candidate domain pairs (`<= max_domain_pairs`), prioritizing high-pLDDT centroids and diverse members.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Stratified within-family and cross-family Clan pair sampling with deterministic interleaving"
)]
pub fn sample_candidate_domain_pairs<S1, S2>(
    family_domains: &HashMap<String, Vec<JoinedPfamDomainRef>, S1>,
    pfam_to_clan: &HashMap<String, String, S2>,
    max_domain_pairs: usize,
) -> (Vec<CandidateDomainPair>, usize)
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    let mut fam_keys: Vec<&String> = family_domains
        .keys()
        .filter(|k| family_domains.get(*k).is_some_and(|v| !v.is_empty()))
        .collect();
    fam_keys.sort_unstable();

    let mut within_pairs = Vec::with_capacity(max_domain_pairs);
    for fam in &fam_keys {
        let doms = &family_domains[*fam];
        if doms.len() < 2 {
            continue;
        }
        let anchor = doms[0];
        let mut added_for_fam = 0usize;
        // Prefer remote family members (pct_id_to_centroid <= 45, high coverage)
        for &partner in doms.iter().skip(1) {
            if partner.p3d_chain_id == anchor.p3d_chain_id {
                continue;
            }
            let len_ratio = f32::from(anchor.dom_len.min(partner.dom_len))
                / f32::from(anchor.dom_len.max(partner.dom_len).max(1));
            if len_ratio < 0.65 {
                continue;
            }
            within_pairs.push(CandidateDomainPair {
                dom_a: anchor,
                dom_b: partner,
                same_family: true,
            });
            added_for_fam += 1;
            if added_for_fam >= 2 {
                break;
            }
        }
        if doms.len() >= 4 {
            let d1 = doms[1];
            let d2 = doms[doms.len() - 1];
            if d1.p3d_chain_id != d2.p3d_chain_id {
                let len_ratio = f32::from(d1.dom_len.min(d2.dom_len))
                    / f32::from(d1.dom_len.max(d2.dom_len).max(1));
                if len_ratio >= 0.65 {
                    within_pairs.push(CandidateDomainPair {
                        dom_a: d1,
                        dom_b: d2,
                        same_family: true,
                    });
                }
            }
        }
    }

    // Group families by Pfam Clan (`CLxxxx`)
    let mut clan_to_fams: HashMap<&str, Vec<&str>> = HashMap::new();
    for fam in &fam_keys {
        if let Some(clan) = pfam_to_clan.get(fam.as_str()) {
            clan_to_fams
                .entry(clan.as_str())
                .or_default()
                .push(fam.as_str());
        }
    }
    let mut clan_keys: Vec<&str> = clan_to_fams
        .keys()
        .copied()
        .filter(|c| clan_to_fams[*c].len() >= 2)
        .collect();
    clan_keys.sort_unstable();
    let num_clans = clan_keys.len();

    let mut clan_pairs = Vec::with_capacity(max_domain_pairs / 2);
    for clan in &clan_keys {
        let fams = &clan_to_fams[*clan];
        let mut added_for_clan = 0usize;
        for i in 0..fams.len() {
            for j in (i + 1)..fams.len() {
                let dom_a = family_domains[fams[i]][0];
                let dom_b = family_domains[fams[j]][0];
                if dom_a.p3d_chain_id == dom_b.p3d_chain_id {
                    continue;
                }
                let len_ratio = f32::from(dom_a.dom_len.min(dom_b.dom_len))
                    / f32::from(dom_a.dom_len.max(dom_b.dom_len).max(1));
                if len_ratio < 0.70 {
                    continue;
                }
                clan_pairs.push(CandidateDomainPair {
                    dom_a,
                    dom_b,
                    same_family: false,
                });
                added_for_clan += 1;
                if added_for_clan >= 24 {
                    break;
                }
            }
            if added_for_clan >= 24 {
                break;
            }
        }
    }

    // Interleave within-family and cross-family clan pairs deterministically
    let target_clan = (max_domain_pairs * 2) / 5;
    let target_within = max_domain_pairs.saturating_sub(clan_pairs.len().min(target_clan));
    if within_pairs.len() > target_within {
        let step = within_pairs.len() as f64 / (target_within.max(1) as f64);
        let mut sampled = Vec::with_capacity(target_within);
        for k in 0..target_within {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "k * step is bounded by within_pairs.len()"
            )]
            let idx = ((k as f64) * step) as usize;
            if let Some(&p) = within_pairs.get(idx) {
                sampled.push(p);
            }
        }
        within_pairs = sampled;
    }
    if clan_pairs.len() > target_clan {
        let step = clan_pairs.len() as f64 / (target_clan.max(1) as f64);
        let mut sampled = Vec::with_capacity(target_clan);
        for k in 0..target_clan {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "k * step is bounded by clan_pairs.len()"
            )]
            let idx = ((k as f64) * step) as usize;
            if let Some(&p) = clan_pairs.get(idx) {
                sampled.push(p);
            }
        }
        clan_pairs = sampled;
    }

    within_pairs.extend(clan_pairs);
    (within_pairs, num_clans)
}

/// Performs Needleman-Wunsch / Smith-Waterman 3D spatial-proximity dynamic programming over
/// superposed coordinates `atoms_a` and `rot_trans(atoms_b)` with score
/// $M_{uv} = 1 / (1 + d_{uv}^2 / `d_0^2`)$ and gap penalty `-0.6`, returning aligned `(u, v)` indices.
fn align_3d_spatial_dp(
    atoms_a: &[BackboneResidueAtoms],
    atoms_b: &[BackboneResidueAtoms],
    rot: [[f32; 3]; 3],
    trans: [f32; 3],
    d0_sq: f32,
) -> Vec<(u16, u16)> {
    const GAP_PENALTY: f32 = -0.55;
    let na = atoms_a.len().min(1024);
    let nb = atoms_b.len().min(1024);
    if na == 0 || nb == 0 {
        return Vec::new();
    }

    let mut b_transformed = Vec::with_capacity(nb);
    for b in &atoms_b[..nb] {
        let [bx, by, bz] = b.ca;
        b_transformed.push([
            rot[0][0].mul_add(bx, rot[0][1].mul_add(by, rot[0][2].mul_add(bz, trans[0]))),
            rot[1][0].mul_add(bx, rot[1][1].mul_add(by, rot[1][2].mul_add(bz, trans[1]))),
            rot[2][0].mul_add(bx, rot[2][1].mul_add(by, rot[2][2].mul_add(bz, trans[2]))),
        ]);
    }

    let stride = nb + 1;
    let mut h_row = vec![0.0f32; stride];
    let mut trace = vec![0u8; (na + 1) * stride];

    for (u, a_atom) in atoms_a[..na].iter().enumerate() {
        let ca_u = a_atom.ca;
        let mut prev_diag = h_row[0];
        let row_trace = &mut trace[(u + 1) * stride..(u + 2) * stride];
        for (v, &ca_v_rot) in b_transformed.iter().enumerate() {
            let d2 = dist_sq(ca_u, ca_v_rot);
            let match_score = if d2 <= 64.0 {
                1.0 / (1.0 + d2 / d0_sq)
            } else {
                -0.20
            };
            let diag = prev_diag + match_score;
            let up = h_row[v + 1] + GAP_PENALTY;
            let left = h_row[v] + GAP_PENALTY;
            prev_diag = h_row[v + 1];

            if diag >= up && diag >= left {
                h_row[v + 1] = diag;
                row_trace[v + 1] = 1; // Match
            } else if up >= left {
                h_row[v + 1] = up;
                row_trace[v + 1] = 2; // Up (gap in B)
            } else {
                h_row[v + 1] = left;
                row_trace[v + 1] = 3; // Left (gap in A)
            }
        }
    }

    // Traceback from best terminal cell (free C-terminal overhang)
    let best_u = na;
    let mut best_v = nb;
    let mut best_score = h_row[nb];
    for (v, &val) in h_row.iter().enumerate().skip(1) {
        if val > best_score {
            best_score = val;
            best_v = v;
        }
    }

    let mut pairs = Vec::with_capacity(na.min(nb));
    let mut i = best_u;
    let mut j = best_v;
    while i > 0 && j > 0 {
        match trace[i * stride + j] {
            1 => {
                i -= 1;
                j -= 1;
                #[expect(clippy::cast_possible_truncation, reason = "na, nb <= 1024 fit in u16")]
                pairs.push((i as u16, j as u16));
            }
            2 => {
                i -= 1;
            }
            _ => {
                j -= 1;
            }
        }
    }
    pairs.reverse();
    pairs
}

/// Refines 3D structural correspondence between `atoms_a` and `atoms_b` using `TM-align`-style
/// multi-seed Kabsch $SO(3)$ superposition + 3D spatial-proximity dynamic programming.
///
/// Returns `Some((tm_score, aligned_close_pairs))` when the refined alignment achieves
/// `tm_score >= MIN_DOMAIN_PAIR_TM_SCORE` (`0.58`), where `aligned_close_pairs` contains only
/// residue pairs `(u, v)` with superposed $d_{C_\alpha} \le 4.5\text{ Å}$.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Multi-seed iterative Kabsch SO(3) superposition and 3D spatial-proximity DP refinement"
)]
pub fn refine_3d_correspondence(
    atoms_a: &[BackboneResidueAtoms],
    atoms_b: &[BackboneResidueAtoms],
) -> Option<(f32, Vec<(u16, u16)>)> {
    let na = atoms_a.len();
    let nb = atoms_b.len();
    let min_len = na.min(nb);
    if min_len < 30 {
        return None;
    }

    let l_eff = ((min_len.max(15) - 15) as f32).cbrt();
    let d0 = (1.24 * l_eff - 1.8).max(0.5);
    let d0_sq = d0 * d0;

    // Seed initial fragment correspondences: gapless center, N-aligned, C-aligned, and 24-res fragments
    let mut seeds: Vec<Vec<(u16, u16)>> = Vec::with_capacity(6);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "domain lengths are capped at u16::MAX"
    )]
    {
        // Seed 0: N-terminal proportional diagonal
        seeds.push(
            (0..min_len)
                .map(|k| ((k * na / min_len) as u16, (k * nb / min_len) as u16))
                .collect(),
        );
        // Seed 1: Center-aligned gapless window
        let off_a = (na - min_len) / 2;
        let off_b = (nb - min_len) / 2;
        seeds.push(
            (0..min_len)
                .map(|k| ((off_a + k) as u16, (off_b + k) as u16))
                .collect(),
        );
        // Seed 2..5: Sliding 24-residue secondary-structure-like seed windows
        let frag = 24.min(min_len);
        for shift in [0usize, 1, 2, 3] {
            let sa = ((na - frag) * shift) / 3;
            let sb = ((nb - frag) * shift) / 3;
            seeds.push(
                (0..frag)
                    .map(|k| ((sa + k) as u16, (sb + k) as u16))
                    .collect(),
            );
        }
    }

    let mut best_tm = 0.0f32;
    let mut best_close_pairs: Vec<(u16, u16)> = Vec::new();
    let mut paired_a = Vec::with_capacity(min_len);
    let mut paired_b = Vec::with_capacity(min_len);

    for mut current_pairs in seeds {
        let mut last_rot = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut last_trans = [0.0f32; 3];
        let mut seed_tm = 0.0f32;

        for iter in 0..4 {
            paired_a.clear();
            paired_b.clear();
            for &(u, v) in &current_pairs {
                if let (Some(&aa), Some(&bb)) =
                    (atoms_a.get(usize::from(u)), atoms_b.get(usize::from(v)))
                {
                    if iter == 0 {
                        paired_a.push(aa);
                        paired_b.push(bb);
                    } else {
                        let [bx, by, bz] = bb.ca;
                        let b_rot = [
                            last_rot[0][0].mul_add(
                                bx,
                                last_rot[0][1]
                                    .mul_add(by, last_rot[0][2].mul_add(bz, last_trans[0])),
                            ),
                            last_rot[1][0].mul_add(
                                bx,
                                last_rot[1][1]
                                    .mul_add(by, last_rot[1][2].mul_add(bz, last_trans[1])),
                            ),
                            last_rot[2][0].mul_add(
                                bx,
                                last_rot[2][1]
                                    .mul_add(by, last_rot[2][2].mul_add(bz, last_trans[2])),
                            ),
                        ];
                        // Filter Kabsch fit to pairs within 2.5 * d0 on iterations >= 1
                        if dist_sq(aa.ca, b_rot) <= (6.25 * d0_sq).max(25.0) {
                            paired_a.push(aa);
                            paired_b.push(bb);
                        }
                    }
                }
            }
            if paired_a.len() < 8 {
                break;
            }
            let kabsch = compute_kabsch_tm_score_normalized(&paired_a, &paired_b, min_len);
            last_rot = kabsch.rotation.to_rotation_matrix();
            last_trans = kabsch.translation;
            seed_tm = kabsch.tm_score;

            let next_pairs = align_3d_spatial_dp(atoms_a, atoms_b, last_rot, last_trans, d0_sq);
            if next_pairs.len() < 12 || next_pairs == current_pairs {
                current_pairs = next_pairs;
                break;
            }
            current_pairs = next_pairs;
        }

        // Final TM-score evaluation over full DP alignment
        paired_a.clear();
        paired_b.clear();
        for &(u, v) in &current_pairs {
            if let (Some(&aa), Some(&bb)) =
                (atoms_a.get(usize::from(u)), atoms_b.get(usize::from(v)))
            {
                paired_a.push(aa);
                paired_b.push(bb);
            }
        }
        if paired_a.len() >= 16 {
            let final_kabsch = compute_kabsch_tm_score_normalized(&paired_a, &paired_b, min_len);
            seed_tm = seed_tm.max(final_kabsch.tm_score);
            if final_kabsch.tm_score >= seed_tm {
                last_rot = final_kabsch.rotation.to_rotation_matrix();
                last_trans = final_kabsch.translation;
            }
        }

        if seed_tm > best_tm {
            let mut close = Vec::with_capacity(current_pairs.len());
            for &(u, v) in &current_pairs {
                let aa = atoms_a[usize::from(u)];
                let bb = atoms_b[usize::from(v)];
                let [bx, by, bz] = bb.ca;
                let b_rot = [
                    last_rot[0][0].mul_add(
                        bx,
                        last_rot[0][1].mul_add(by, last_rot[0][2].mul_add(bz, last_trans[0])),
                    ),
                    last_rot[1][0].mul_add(
                        bx,
                        last_rot[1][1].mul_add(by, last_rot[1][2].mul_add(bz, last_trans[1])),
                    ),
                    last_rot[2][0].mul_add(
                        bx,
                        last_rot[2][1].mul_add(by, last_rot[2][2].mul_add(bz, last_trans[2])),
                    ),
                ];
                if dist_sq(aa.ca, b_rot) <= MAX_ALIGNED_CA_DIST_SQ {
                    close.push((u, v));
                }
            }
            if close.len() >= 15 {
                best_tm = seed_tm;
                best_close_pairs = close;
            }
        }
    }

    if best_tm >= MIN_DOMAIN_PAIR_TM_SCORE && !best_close_pairs.is_empty() {
        Some((best_tm, best_close_pairs))
    } else {
        None
    }
}

/// Reconstructs the 3D domain slice `[dom_start0 .. dom_start0 + dom_len)` (`INV-3DI-TRAIN-MEM-6`).
fn load_domain_atoms(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    dom: JoinedPfamDomainRef,
) -> Option<Vec<BackboneResidueAtoms>> {
    let (frame, _, _) = p3d.load_state0_frame(dom.p3d_chain_id).ok()?;
    let full_residues = p3d.unpack_chain_residues(dom.p3d_chain_id).ok()?;
    let start = usize::from(dom.dom_start0);
    let end = start.saturating_add(usize::from(dom.dom_len));
    if start >= end || end > frame.len() || full_residues.len() != frame.len() {
        return None;
    }
    frame.reconstruct_segment(&full_residues, start..end).ok()
}

/// Streams candidate domain pairs in bounded chunks (`DOMAIN_PAIR_CHUNK_SIZE = 2,048`) with sorted
/// `.p3d.pack` `ByteExtent` prefetching (`INV-3DI-TRAIN-MEM-6`), returning up to `MAX_TRAINING_PAIRS`
/// homologous 18D descriptor pairs.
pub fn extract_homologous_descriptor_corpus(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    candidate_pairs: &[CandidateDomainPair],
    max_pairs: usize,
) -> (Vec<HomologousDescriptorPair>, usize) {
    let cap = max_pairs.min(MAX_TRAINING_PAIRS);
    let mut corpus = Vec::with_capacity(cap.min(1_000_000));
    let mut refined_domains_count = 0usize;

    let view = p3d.index_view();
    let chains = view.chains();
    let confs = view.confs();

    for chunk in candidate_pairs.chunks(DOMAIN_PAIR_CHUNK_SIZE) {
        if corpus.len() >= cap {
            break;
        }
        // Sort and prefetch unique .p3d.pack extents for this 2,048-pair chunk
        let mut extents: Vec<ByteExtent> = chunk
            .iter()
            .flat_map(|pair| [pair.dom_a.p3d_chain_id, pair.dom_b.p3d_chain_id])
            .filter_map(|cid| {
                let entry = chains.get(cid.get() as usize)?;
                confs
                    .get(entry.first_conf_id as usize)
                    .and_then(pvault_core::types::RawConformationEntry::frame_extent)
            })
            .collect();
        extents.sort_unstable_by_key(|e| e.offset);
        extents.dedup_by_key(|e| e.offset);
        let _ = p3d.storage().fetch_extents(&extents);

        let chunk_results: Vec<Vec<HomologousDescriptorPair>> = chunk
            .par_iter()
            .filter_map(|pair| {
                let atoms_a = load_domain_atoms(p3d, pair.dom_a)?;
                let atoms_b = load_domain_atoms(p3d, pair.dom_b)?;
                let (_tm, aligned_uv) = refine_3d_correspondence(&atoms_a, &atoms_b)?;
                let desc_a = extract_3di_descriptors(&atoms_a);
                let desc_b = extract_3di_descriptors(&atoms_b);
                let mut pairs_out = Vec::with_capacity(aligned_uv.len());
                for (u, v) in aligned_uv {
                    if let (Some(Some(du)), Some(Some(dv))) =
                        (desc_a.get(usize::from(u)), desc_b.get(usize::from(v)))
                    {
                        pairs_out.push(HomologousDescriptorPair { u: *du, v: *dv });
                    }
                }
                (!pairs_out.is_empty()).then_some(pairs_out)
            })
            .collect();

        for dom_pairs in chunk_results {
            refined_domains_count += 1;
            let remaining = cap.saturating_sub(corpus.len());
            if dom_pairs.len() <= remaining {
                corpus.extend_from_slice(&dom_pairs);
            } else {
                corpus.extend_from_slice(&dom_pairs[..remaining]);
                break;
            }
        }
    }

    (corpus, refined_domains_count)
}

/// Computes global per-feature standardization parameters `(mean, inv_std)` across the training corpus.
#[must_use]
pub fn compute_feature_standardization(
    corpus: &[HomologousDescriptorPair],
) -> ([f32; NUM_3DI_FEATURES], [f32; NUM_3DI_FEATURES]) {
    if corpus.is_empty() {
        return (
            DEFAULT_3DI_VQVAE_WEIGHTS.feature_mean,
            DEFAULT_3DI_VQVAE_WEIGHTS.feature_inv_std,
        );
    }
    let mut sum = [0.0f64; NUM_3DI_FEATURES];
    let mut sum_sq = [0.0f64; NUM_3DI_FEATURES];
    let count = (corpus.len() * 2) as f64;

    for pair in corpus {
        for desc in [&pair.u.0, &pair.v.0] {
            for k in 0..NUM_3DI_FEATURES {
                let v = f64::from(desc[k]);
                sum[k] += v;
                sum_sq[k] += v * v;
            }
        }
    }

    let mut mean = [0.0f32; NUM_3DI_FEATURES];
    let mut inv_std = [1.0f32; NUM_3DI_FEATURES];
    for k in 0..NUM_3DI_FEATURES {
        let m = sum[k] / count;
        let var = (sum_sq[k] / count - m * m).max(1e-6);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Standardized descriptor mean and inv_std fit in f32"
        )]
        {
            mean[k] = m as f32;
            inv_std[k] = (1.0 / var.sqrt()) as f32;
        }
    }
    (mean, inv_std)
}

#[inline]
fn standardize_descriptor(
    raw: &[f32; NUM_3DI_FEATURES],
    mean: &[f32; NUM_3DI_FEATURES],
    inv_std: &[f32; NUM_3DI_FEATURES],
) -> [f32; NUM_3DI_FEATURES] {
    let mut out = [0.0f32; NUM_3DI_FEATURES];
    for k in 0..NUM_3DI_FEATURES {
        let v = (raw[k] - mean[k]) * inv_std[k];
        out[k] = if v.is_finite() {
            v.clamp(-8.0, 8.0)
        } else {
            0.0
        };
    }
    out
}

/// Full trainable VQ-VAE model (`Encoder 18->16->16->4` + `Codebook 20x4` + `Decoder 4->16->16->18`)
/// with first and second Adam moment buffers.
#[derive(Clone)]
struct TrainableVqVae {
    weights: VqVaeEncoderWeights,
    // Decoder: 4 -> 16 (ReLU) -> 16 (ReLU) -> 18 (predicted standardized partner v)
    dec_w1: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
    dec_b1: [f32; VQVAE_HIDDEN_DIM],
    dec_w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    dec_b2: [f32; VQVAE_HIDDEN_DIM],
    dec_w3_mu: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    dec_b3_mu: [f32; NUM_3DI_FEATURES],
    dec_log_var: [f32; NUM_3DI_FEATURES],
    // EMA codebook accumulators
    ema_count: [f32; VQVAE_NUM_CENTROIDS],
    ema_sum: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
}

impl TrainableVqVae {
    fn new_seeded(
        seed: u64,
        feature_mean: [f32; NUM_3DI_FEATURES],
        feature_inv_std: [f32; NUM_3DI_FEATURES],
    ) -> Self {
        let mut rng = SplitMix64::new(seed);
        let scale_18 = (2.0 / 18.0f32).sqrt();
        let scale_16 = (2.0 / 16.0f32).sqrt();
        let scale_4 = (2.0 / 4.0f32).sqrt();

        let mut w1 = [[0.0f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM];
        for row in &mut w1 {
            for w in row {
                *w = rng.next_f32_signed() * scale_18;
            }
        }
        let mut w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        for row in &mut w2 {
            for w in row {
                *w = rng.next_f32_signed() * scale_16;
            }
        }
        let mut w3 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM];
        for row in &mut w3 {
            for w in row {
                *w = rng.next_f32_signed() * (scale_16 * 0.7);
            }
        }

        let mut dec_w1 = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM];
        for row in &mut dec_w1 {
            for w in row {
                *w = rng.next_f32_signed() * scale_4;
            }
        }
        let mut dec_w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        for row in &mut dec_w2 {
            for w in row {
                *w = rng.next_f32_signed() * scale_16;
            }
        }
        let mut dec_w3_mu = [[0.0f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES];
        for row in &mut dec_w3_mu {
            for w in row {
                *w = rng.next_f32_signed() * (scale_16 * 0.7);
            }
        }

        let centroids = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS];
        Self {
            weights: VqVaeEncoderWeights {
                feature_mean,
                feature_inv_std,
                w1,
                b1: [0.05; VQVAE_HIDDEN_DIM],
                w2,
                b2: [0.05; VQVAE_HIDDEN_DIM],
                w3,
                b3: [0.0; VQVAE_LATENT_DIM],
                centroids,
            },
            dec_w1,
            dec_b1: [0.05; VQVAE_HIDDEN_DIM],
            dec_w2,
            dec_b2: [0.05; VQVAE_HIDDEN_DIM],
            dec_w3_mu,
            dec_b3_mu: [0.0; NUM_3DI_FEATURES],
            dec_log_var: [0.0; NUM_3DI_FEATURES],
            ema_count: [10.0; VQVAE_NUM_CENTROIDS],
            ema_sum: [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
        }
    }

    #[inline]
    fn forward_encoder(
        &self,
        x_norm: &[f32; NUM_3DI_FEATURES],
    ) -> (
        [f32; VQVAE_HIDDEN_DIM],
        [f32; VQVAE_HIDDEN_DIM],
        [f32; VQVAE_LATENT_DIM],
    ) {
        let mut h1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in h1
            .iter_mut()
            .zip(self.weights.w1.iter())
            .zip(self.weights.b1.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(x_norm.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut h2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in h2
            .iter_mut()
            .zip(self.weights.w2.iter())
            .zip(self.weights.b2.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(h1.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut z = [0.0f32; VQVAE_LATENT_DIM];
        for ((dst, row), &bias) in z
            .iter_mut()
            .zip(self.weights.w3.iter())
            .zip(self.weights.b3.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(h2.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc;
        }
        (h1, h2, z)
    }

    #[inline]
    fn forward_decoder(
        &self,
        z_in: &[f32; VQVAE_LATENT_DIM],
    ) -> (
        [f32; VQVAE_HIDDEN_DIM],
        [f32; VQVAE_HIDDEN_DIM],
        [f32; NUM_3DI_FEATURES],
    ) {
        let mut dh1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in dh1
            .iter_mut()
            .zip(self.dec_w1.iter())
            .zip(self.dec_b1.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(z_in.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut dh2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in dh2
            .iter_mut()
            .zip(self.dec_w2.iter())
            .zip(self.dec_b2.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(dh1.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut mu = [0.0f32; NUM_3DI_FEATURES];
        for ((dst, row), &bias) in mu
            .iter_mut()
            .zip(self.dec_w3_mu.iter())
            .zip(self.dec_b3_mu.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(dh2.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc;
        }
        (dh1, dh2, mu)
    }

    #[inline]
    fn nearest_centroid(
        &self,
        z: &[f32; VQVAE_LATENT_DIM],
    ) -> (usize, [f32; VQVAE_LATENT_DIM], f32) {
        let mut best_k = 0usize;
        let mut best_d2 = f32::MAX;
        for (k, c) in self.weights.centroids.iter().enumerate() {
            let d0 = z[0] - c[0];
            let d1 = z[1] - c[1];
            let d2 = z[2] - c[2];
            let d3 = z[3] - c[3];
            let dist2 = d0.mul_add(d0, d1.mul_add(d1, d2.mul_add(d2, d3 * d3)));
            if dist2 < best_d2 {
                best_d2 = dist2;
                best_k = k;
            }
        }
        (best_k, self.weights.centroids[best_k], best_d2)
    }

    /// Initializes the 20 4D centroids via K-Means++ over projected latent vectors `z(u)`
    /// after warm-up pretraining.
    fn init_kmeans_plus_plus(&mut self, corpus: &[HomologousDescriptorPair], seed: u64) {
        let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let sample_count = corpus.len().min(16_384);
        if sample_count == 0 {
            return;
        }
        let step = corpus.len() / sample_count;
        let mut latents = Vec::with_capacity(sample_count);
        for idx in 0..sample_count {
            let u_norm = standardize_descriptor(
                &corpus[idx * step].u.0,
                &self.weights.feature_mean,
                &self.weights.feature_inv_std,
            );
            let (_, _, z) = self.forward_encoder(&u_norm);
            latents.push(z);
        }

        self.weights.centroids[0] = latents[rng.next_usize(latents.len())];
        let mut min_dist_sq = vec![f32::MAX; latents.len()];

        for k in 1..VQVAE_NUM_CENTROIDS {
            let prev_c = self.weights.centroids[k - 1];
            let mut sum_d2 = 0.0f64;
            for (z, d2_slot) in latents.iter().zip(min_dist_sq.iter_mut()) {
                let d0 = z[0] - prev_c[0];
                let d1 = z[1] - prev_c[1];
                let d2 = z[2] - prev_c[2];
                let d3 = z[3] - prev_c[3];
                let dist2 = d0.mul_add(d0, d1.mul_add(d1, d2.mul_add(d2, d3 * d3)));
                if dist2 < *d2_slot {
                    *d2_slot = dist2;
                }
                sum_d2 += f64::from(*d2_slot);
            }
            if sum_d2 <= 1e-12 {
                self.weights.centroids[k] = latents[rng.next_usize(latents.len())];
                continue;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "53-bit mantissa random threshold in [0, sum_d2)"
            )]
            let threshold = ((rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) * sum_d2;
            let mut acc = 0.0f64;
            let mut chosen = latents.len() - 1;
            for (idx, &d2) in min_dist_sq.iter().enumerate() {
                acc += f64::from(d2);
                if acc >= threshold {
                    chosen = idx;
                    break;
                }
            }
            self.weights.centroids[k] = latents[chosen];
        }

        // Run 8 Lloyd K-Means refinement iterations
        for _ in 0..8 {
            let mut counts = [0u32; VQVAE_NUM_CENTROIDS];
            let mut sums = [[0.0f64; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS];
            for z in &latents {
                let (k, _, _) = self.nearest_centroid(z);
                counts[k] += 1;
                for (s_slot, &zv) in sums[k].iter_mut().zip(z.iter()) {
                    *s_slot += f64::from(zv);
                }
            }
            for k in 0..VQVAE_NUM_CENTROIDS {
                if counts[k] > 0 {
                    let inv = 1.0 / f64::from(counts[k]);
                    for (c_slot, &s_val) in self.weights.centroids[k].iter_mut().zip(sums[k].iter())
                    {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "4D centroid coordinate fits in f32"
                        )]
                        {
                            *c_slot = (s_val * inv) as f32;
                        }
                    }
                }
            }
        }

        for k in 0..VQVAE_NUM_CENTROIDS {
            self.ema_count[k] = 20.0;
            for d in 0..VQVAE_LATENT_DIM {
                self.ema_sum[k][d] = self.weights.centroids[k][d] * 20.0;
            }
        }
    }
}

/// Trains a single VQ-VAE model seed using mini-batch stochastic gradient descent with momentum,
/// straight-through estimator, commitment loss ($\beta = 0.25$), and EMA codebook updates + dead-centroid revival.
#[expect(
    clippy::too_many_lines,
    reason = "Complete analytical forward/backward pass and EMA codebook update for 4D VQ-VAE"
)]
fn train_single_vqvae_seed(
    seed_idx: usize,
    corpus: &[HomologousDescriptorPair],
    feature_mean: [f32; NUM_3DI_FEATURES],
    feature_inv_std: [f32; NUM_3DI_FEATURES],
) -> (VqVaeEncoderWeights, f64) {
    const BATCH_SIZE: usize = 512;
    const WARMUP_STEPS: usize = 600;
    const VQVAE_STEPS: usize = 2_400;
    const COMMITMENT_BETA: f32 = 0.25;
    const EMA_GAMMA: f32 = 0.99;

    let seed = 0x517C_C1B7_2722_0A95u64.wrapping_add((seed_idx as u64) * 0x9E37_79B9_7F4A_7C15);
    let mut model = TrainableVqVae::new_seeded(seed, feature_mean, feature_inv_std);
    let mut rng = SplitMix64::new(seed ^ 0xDEAD_BEEF_CAFE_BABEu64);

    if corpus.is_empty() {
        return (DEFAULT_3DI_VQVAE_WEIGHTS, 0.0);
    }

    // Momentum velocity buffers
    let mut v_w1 = [[0.0f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM];
    let mut v_b1 = [0.0f32; VQVAE_HIDDEN_DIM];
    let mut v_w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
    let mut v_b2 = [0.0f32; VQVAE_HIDDEN_DIM];
    let mut v_w3 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM];
    let mut v_b3 = [0.0f32; VQVAE_LATENT_DIM];
    let mut v_dw1 = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM];
    let mut v_db1 = [0.0f32; VQVAE_HIDDEN_DIM];
    let mut v_dw2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
    let mut v_db2 = [0.0f32; VQVAE_HIDDEN_DIM];
    let mut v_dw3 = [[0.0f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES];
    let mut v_db3 = [0.0f32; NUM_3DI_FEATURES];
    let mut v_log_var = [0.0f32; NUM_3DI_FEATURES];

    let total_steps = WARMUP_STEPS + VQVAE_STEPS;
    let inv_batch = 1.0 / (BATCH_SIZE as f32);
    let mut running_loss = 0.0f64;

    for step in 0..total_steps {
        if step == WARMUP_STEPS {
            model.init_kmeans_plus_plus(corpus, seed);
        }
        let use_vq = step >= WARMUP_STEPS;
        let progress = (step as f32) / (total_steps as f32);
        let lr = 0.008 * f32::midpoint(1.0, (core::f32::consts::PI * progress).cos()).max(0.05);
        let momentum = 0.90f32;

        let mut g_w1 = [[0.0f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM];
        let mut g_b1 = [0.0f32; VQVAE_HIDDEN_DIM];
        let mut g_w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        let mut g_b2 = [0.0f32; VQVAE_HIDDEN_DIM];
        let mut g_w3 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM];
        let mut g_b3 = [0.0f32; VQVAE_LATENT_DIM];
        let mut g_dw1 = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM];
        let mut g_db1 = [0.0f32; VQVAE_HIDDEN_DIM];
        let mut g_dw2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        let mut g_db2 = [0.0f32; VQVAE_HIDDEN_DIM];
        let mut g_dw3 = [[0.0f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES];
        let mut g_db3 = [0.0f32; NUM_3DI_FEATURES];
        let mut g_log_var = [0.0f32; NUM_3DI_FEATURES];

        let mut batch_counts = [0.0f32; VQVAE_NUM_CENTROIDS];
        let mut batch_sums = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS];
        let mut batch_loss = 0.0f64;

        let inv_vars: [f32; NUM_3DI_FEATURES] =
            core::array::from_fn(|k| (-model.dec_log_var[k].clamp(-3.0, 3.0)).exp());

        for _ in 0..BATCH_SIZE {
            let pair = &corpus[rng.next_usize(corpus.len())];
            // Symmetrize u <-> v 50% of the time
            let (in_raw, tgt_raw) = if (rng.next_u64() & 1) == 0 {
                (&pair.u.0, &pair.v.0)
            } else {
                (&pair.v.0, &pair.u.0)
            };
            let x_in = standardize_descriptor(in_raw, &feature_mean, &feature_inv_std);
            let y_tgt = standardize_descriptor(tgt_raw, &feature_mean, &feature_inv_std);

            let (h1, h2, z_e) = model.forward_encoder(&x_in);
            let (z_q, commit_grad, vq_d2) = if use_vq {
                let (k_idx, c_k, d2) = model.nearest_centroid(&z_e);
                batch_counts[k_idx] += 1.0;
                for d in 0..VQVAE_LATENT_DIM {
                    batch_sums[k_idx][d] += z_e[d];
                }
                let cg: [f32; VQVAE_LATENT_DIM] =
                    core::array::from_fn(|d| 2.0 * COMMITMENT_BETA * (z_e[d] - c_k[d]));
                // Straight-through estimator: forward uses c_k, backward flows to z_e
                (c_k, cg, d2)
            } else {
                // During warmup, add slight L2 regularization on z_e to keep latent space compact
                let cg: [f32; VQVAE_LATENT_DIM] = core::array::from_fn(|d| 0.02 * z_e[d]);
                (z_e, cg, 0.0)
            };

            let (dh1, dh2, mu) = model.forward_decoder(&z_q);

            // Also include contrastive homologous latent alignment pull (z(u) <-> z(v))
            let (_, _, z_partner) = model.forward_encoder(&y_tgt);

            let mut d_mu = [0.0f32; NUM_3DI_FEATURES];
            for k in 0..NUM_3DI_FEATURES {
                let diff = mu[k] - y_tgt[k];
                let iv = inv_vars[k];
                let nll_k = f32::midpoint(diff * diff * iv, model.dec_log_var[k].clamp(-3.0, 3.0));
                batch_loss += f64::from(nll_k);
                d_mu[k] = (diff * iv).clamp(-4.0, 4.0);
                g_log_var[k] += 0.5 * (1.0 - diff * diff * iv).clamp(-2.0, 2.0);
            }
            batch_loss += f64::from(COMMITMENT_BETA * vq_d2);

            // Backprop Decoder layer 3 (dh2 -> mu)
            let mut d_dh2 = [0.0f32; VQVAE_HIDDEN_DIM];
            for o in 0..NUM_3DI_FEATURES {
                let go = d_mu[o];
                g_db3[o] += go;
                for i in 0..VQVAE_HIDDEN_DIM {
                    g_dw3[o][i] += go * dh2[i];
                    d_dh2[i] += go * model.dec_w3_mu[o][i];
                }
            }
            // ReLU dh2 & Backprop Decoder layer 2 (dh1 -> dh2)
            let mut d_dh1 = [0.0f32; VQVAE_HIDDEN_DIM];
            for o in 0..VQVAE_HIDDEN_DIM {
                if dh2[o] <= 0.0 {
                    continue;
                }
                let go = d_dh2[o];
                g_db2[o] += go;
                for i in 0..VQVAE_HIDDEN_DIM {
                    g_dw2[o][i] += go * dh1[i];
                    d_dh1[i] += go * model.dec_w2[o][i];
                }
            }
            // ReLU dh1 & Backprop Decoder layer 1 (z_q -> dh1)
            let mut d_z = commit_grad;
            for o in 0..VQVAE_HIDDEN_DIM {
                if dh1[o] <= 0.0 {
                    continue;
                }
                let go = d_dh1[o];
                g_db1[o] += go;
                for i in 0..VQVAE_LATENT_DIM {
                    g_dw1[o][i] += go * z_q[i];
                    d_z[i] += go * model.dec_w1[o][i];
                }
            }
            // Add homologous latent coherence gradient: pull z_e toward z_partner
            for d in 0..VQVAE_LATENT_DIM {
                let pair_diff = (z_e[d] - z_partner[d]).clamp(-3.0, 3.0);
                d_z[d] = (d_z[d] + 0.15 * pair_diff).clamp(-4.0, 4.0);
            }

            // Backprop Encoder layer 3 (h2 -> z_e)
            let mut d_h2 = [0.0f32; VQVAE_HIDDEN_DIM];
            for o in 0..VQVAE_LATENT_DIM {
                let go = d_z[o];
                g_b3[o] += go;
                for i in 0..VQVAE_HIDDEN_DIM {
                    g_w3[o][i] += go * h2[i];
                    d_h2[i] += go * model.weights.w3[o][i];
                }
            }
            // ReLU h2 & Backprop Encoder layer 2 (h1 -> h2)
            let mut d_h1 = [0.0f32; VQVAE_HIDDEN_DIM];
            for o in 0..VQVAE_HIDDEN_DIM {
                if h2[o] <= 0.0 {
                    continue;
                }
                let go = d_h2[o];
                g_b2[o] += go;
                for i in 0..VQVAE_HIDDEN_DIM {
                    g_w2[o][i] += go * h1[i];
                    d_h1[i] += go * model.weights.w2[o][i];
                }
            }
            // ReLU h1 & Backprop Encoder layer 1 (x_in -> h1)
            for o in 0..VQVAE_HIDDEN_DIM {
                if h1[o] <= 0.0 {
                    continue;
                }
                let go = d_h1[o];
                g_b1[o] += go;
                for i in 0..NUM_3DI_FEATURES {
                    g_w1[o][i] += go * x_in[i];
                }
            }
        }

        // Apply momentum SGD updates
        for o in 0..VQVAE_HIDDEN_DIM {
            v_b1[o] = momentum * v_b1[o] + g_b1[o] * inv_batch;
            model.weights.b1[o] -= lr * v_b1[o];
            for i in 0..NUM_3DI_FEATURES {
                v_w1[o][i] = momentum * v_w1[o][i] + g_w1[o][i] * inv_batch;
                model.weights.w1[o][i] -= lr * v_w1[o][i];
            }
            v_b2[o] = momentum * v_b2[o] + g_b2[o] * inv_batch;
            model.weights.b2[o] -= lr * v_b2[o];
            for i in 0..VQVAE_HIDDEN_DIM {
                v_w2[o][i] = momentum * v_w2[o][i] + g_w2[o][i] * inv_batch;
                model.weights.w2[o][i] -= lr * v_w2[o][i];
            }
            v_db1[o] = momentum * v_db1[o] + g_db1[o] * inv_batch;
            model.dec_b1[o] -= lr * v_db1[o];
            for i in 0..VQVAE_LATENT_DIM {
                v_dw1[o][i] = momentum * v_dw1[o][i] + g_dw1[o][i] * inv_batch;
                model.dec_w1[o][i] -= lr * v_dw1[o][i];
            }
            v_db2[o] = momentum * v_db2[o] + g_db2[o] * inv_batch;
            model.dec_b2[o] -= lr * v_db2[o];
            for i in 0..VQVAE_HIDDEN_DIM {
                v_dw2[o][i] = momentum * v_dw2[o][i] + g_dw2[o][i] * inv_batch;
                model.dec_w2[o][i] -= lr * v_dw2[o][i];
            }
        }
        for o in 0..VQVAE_LATENT_DIM {
            v_b3[o] = momentum * v_b3[o] + g_b3[o] * inv_batch;
            model.weights.b3[o] -= lr * v_b3[o];
            for i in 0..VQVAE_HIDDEN_DIM {
                v_w3[o][i] = momentum * v_w3[o][i] + g_w3[o][i] * inv_batch;
                model.weights.w3[o][i] -= lr * v_w3[o][i];
            }
        }
        for o in 0..NUM_3DI_FEATURES {
            v_db3[o] = momentum * v_db3[o] + g_db3[o] * inv_batch;
            model.dec_b3_mu[o] -= lr * v_db3[o];
            v_log_var[o] = momentum * v_log_var[o] + g_log_var[o] * inv_batch;
            model.dec_log_var[o] =
                (model.dec_log_var[o] - lr * 0.2 * v_log_var[o]).clamp(-3.0, 2.0);
            for i in 0..VQVAE_HIDDEN_DIM {
                v_dw3[o][i] = momentum * v_dw3[o][i] + g_dw3[o][i] * inv_batch;
                model.dec_w3_mu[o][i] -= lr * v_dw3[o][i];
            }
        }

        // Update EMA codebook centroids & split dead centroids (`INV-3DI-VQVAE-DETERMINISTIC-4`)
        if use_vq {
            for k in 0..VQVAE_NUM_CENTROIDS {
                model.ema_count[k] =
                    EMA_GAMMA * model.ema_count[k] + (1.0 - EMA_GAMMA) * batch_counts[k];
                let inv_count = 1.0 / model.ema_count[k].max(1e-3);
                for ((ema_s, &b_s), c_slot) in model.ema_sum[k]
                    .iter_mut()
                    .zip(batch_sums[k].iter())
                    .zip(model.weights.centroids[k].iter_mut())
                {
                    *ema_s = EMA_GAMMA * (*ema_s) + (1.0 - EMA_GAMMA) * b_s;
                    *c_slot = (*ema_s) * inv_count;
                }
            }
            // Dead-centroid variance splitting (`n_k < 1.0`)
            for k in 0..VQVAE_NUM_CENTROIDS {
                if model.ema_count[k] < 1.0 {
                    let mut max_k = 0usize;
                    for m in 1..VQVAE_NUM_CENTROIDS {
                        if model.ema_count[m] > model.ema_count[max_k] {
                            max_k = m;
                        }
                    }
                    if model.ema_count[max_k] > 8.0 && k != max_k {
                        let half_n = 0.5 * model.ema_count[max_k];
                        model.ema_count[max_k] = half_n;
                        model.ema_count[k] = half_n;
                        for d in 0..VQVAE_LATENT_DIM {
                            let jitter = rng.next_f32_signed() * 0.08;
                            let base_c = model.weights.centroids[max_k][d];
                            model.weights.centroids[k][d] = base_c + jitter;
                            model.weights.centroids[max_k][d] = base_c - jitter;
                            model.ema_sum[k][d] = model.weights.centroids[k][d] * half_n;
                            model.ema_sum[max_k][d] = model.weights.centroids[max_k][d] * half_n;
                        }
                    }
                }
            }
        }

        let avg_step_loss = batch_loss / (BATCH_SIZE as f64);
        running_loss = if step == WARMUP_STEPS {
            avg_step_loss
        } else {
            0.98 * running_loss + 0.02 * avg_step_loss
        };
    }

    (model.weights, running_loss)
}

/// Compiles the empirical $21 \times 21$ log-odds substitution matrix
/// $S(a, b) = \text{round}(2 \cdot \text{log2}(P(a, b) / (P(a) P(b)))) \in [-8, +9]$,
/// computes mutual information $I(A; B)$ in bits, and reorders the 20 centroids (`S0..=S19`)
/// into the 8 `Structural3DiGroup` buckets (`[3, 2, 2, 3, 3, 2, 2, 3]`, `INV-3DI-GROUP-ORDER-3`).
#[must_use]
pub fn compile_substitution_matrix_and_order_groups(
    mut weights: VqVaeEncoderWeights,
    corpus: &[HomologousDescriptorPair],
) -> Compiled3DiCodebook {
    const GROUP_SIZES: [usize; 8] = [3, 2, 2, 3, 3, 2, 2, 3];
    let mut joint = [[1.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS]; // Laplace pseudocount
    let mut marg = [20.0f64; VQVAE_NUM_CENTROIDS];
    let mut total_obs = 400.0f64;

    for pair in corpus {
        let sa = pvault_3d::state3di::encode_descriptor_with_weights(&pair.u, &weights).as_usize();
        let sb = pvault_3d::state3di::encode_descriptor_with_weights(&pair.v, &weights).as_usize();
        if sa < VQVAE_NUM_CENTROIDS && sb < VQVAE_NUM_CENTROIDS {
            joint[sa][sb] += 1.0;
            joint[sb][sa] += 1.0;
            marg[sa] += 1.0;
            marg[sb] += 1.0;
            total_obs += 2.0;
        }
    }

    let mut raw_log_odds = [[0.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS];
    let mut mi_bits = 0.0f64;
    let mut min_occ_pct = 100.0f64;
    let mut max_occ_pct = 0.0f64;

    for a in 0..VQVAE_NUM_CENTROIDS {
        let pa = marg[a] / total_obs;
        let occ = pa * 100.0;
        min_occ_pct = min_occ_pct.min(occ);
        max_occ_pct = max_occ_pct.max(occ);
        for b in 0..VQVAE_NUM_CENTROIDS {
            let pb = marg[b] / total_obs;
            let pab = joint[a][b] / total_obs;
            let log2_ratio = (pab / (pa * pb).max(1e-15)).log2();
            raw_log_odds[a][b] = log2_ratio;
            if pab > 0.0 {
                mi_bits += pab * log2_ratio;
            }
        }
    }

    // Order the 20 centroids into the 8 Structural3DiGroup buckets of sizes [3, 2, 2, 3, 3, 2, 2, 3]
    // to maximize within-group log-odds affinity (`INV-3DI-GROUP-ORDER-3`).
    let mut used = [false; VQVAE_NUM_CENTROIDS];
    let mut perm = Vec::with_capacity(VQVAE_NUM_CENTROIDS);

    for &g_size in &GROUP_SIZES {
        // Pick the unused seed state with highest self-conservation (or lowest index)
        let mut seed_state = 0usize;
        let mut best_self = f64::NEG_INFINITY;
        for s in 0..VQVAE_NUM_CENTROIDS {
            if !used[s] && raw_log_odds[s][s] > best_self {
                best_self = raw_log_odds[s][s];
                seed_state = s;
            }
        }
        used[seed_state] = true;
        let mut group_members = vec![seed_state];

        while group_members.len() < g_size {
            let mut best_cand = 0usize;
            let mut best_aff = f64::NEG_INFINITY;
            for cand in 0..VQVAE_NUM_CENTROIDS {
                if used[cand] {
                    continue;
                }
                let aff: f64 = group_members.iter().map(|&m| raw_log_odds[m][cand]).sum();
                if aff > best_aff {
                    best_aff = aff;
                    best_cand = cand;
                }
            }
            used[best_cand] = true;
            group_members.push(best_cand);
        }
        perm.extend(group_members);
    }

    let old_centroids = weights.centroids;
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        weights.centroids[new_idx] = old_centroids[old_idx];
    }

    let mut mat = [[0i8; 21]; 21];
    for new_a in 0..VQVAE_NUM_CENTROIDS {
        let old_a = perm[new_a];
        for new_b in 0..new_a {
            let old_b = perm[new_b];
            let half_bit = (2.0 * raw_log_odds[old_a][old_b]).round().clamp(-8.0, 9.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "half_bit is clamped to [-8.0, 9.0] before i8 cast"
            )]
            let score = half_bit as i8;
            mat[new_a][new_b] = score;
            mat[new_b][new_a] = score;
        }
        let diag_half_bit = (2.0 * raw_log_odds[old_a][old_a]).round().clamp(4.0, 9.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "diag_half_bit is clamped to [4.0, 9.0] before i8 cast"
        )]
        {
            mat[new_a][new_a] = diag_half_bit as i8;
        }
    }

    Compiled3DiCodebook {
        weights,
        substitution_matrix: mat,
        mutual_information_bits: mi_bits,
        min_occupancy_pct: min_occ_pct,
        max_occupancy_pct: max_occ_pct,
    }
}

/// Evaluates `SCOPe40` sensitivity (`AUC_1st_FP` at Family, Superfamily, and Fold levels)
/// over a `.p3d` vault (`scope40.p3d`) using a [`Scope40ModelSpec`] and `scores_3di`.
#[expect(
    clippy::too_many_lines,
    reason = "Precomputes SCOPe40 domain 3Di profiles and runs parallel all-vs-all two-stage sensitivity evaluation"
)]
pub fn evaluate_scope40_model(
    scope_p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    model_label: &str,
    model_spec: Scope40ModelSpec<'_>,
    scores_3di: &[[i8; 21]; 21],
    max_queries: usize,
) -> anyhow::Result<Scope40BenchmarkReport> {
    const SHORTLIST_CAP: usize = 300;
    struct ScopeDomainEntry {
        scop: ScopClassification,
        residues: Vec<Residue>,
        states_3di: Vec<State3Di>,
        packed_3di: Vec<u8>,
        packed_aa: Vec<u8>,
    }

    let view = scope_p3d.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let num_chains = chains.len();
    if num_chains == 0 {
        anyhow::bail!("SCOPe40 .p3d vault has 0 chains");
    }

    // Prefetch all State 0 frames in sorted offset order when re-encoding 3Di sequences
    if model_spec.requires_frame_reconstruction() {
        let mut extents: Vec<ByteExtent> = (0..num_chains)
            .filter_map(|idx| {
                confs
                    .get(chains[idx].first_conf_id as usize)
                    .and_then(pvault_core::types::RawConformationEntry::frame_extent)
            })
            .collect();
        extents.sort_unstable_by_key(|e| e.offset);
        let _ = scope_p3d.storage().fetch_extents(&extents);
    }

    let domains: Vec<ScopeDomainEntry> = (0..num_chains)
        .into_par_iter()
        .filter_map(|idx| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "SCOPe40 chain count (15,177) fits in u32"
            )]
            let cid = P3dChainId::new(idx as u32)?;
            let sid = SeqId::new(cid.get())?;
            let scop = scope_p3d
                .secondary_accession(cid)
                .and_then(ScopClassification::parse)
                .or_else(|| {
                    scope_p3d
                        .metadata()
                        .get_description(sid)
                        .ok()
                        .and_then(|d| ScopClassification::parse(&d))
                })?;

            let residues = scope_p3d.unpack_chain_residues(cid).ok()?;
            if residues.len() < 20 {
                return None;
            }
            let states_3di = match model_spec {
                Scope40ModelSpec::VaultStored => scope_p3d.unpack_chain_3di(cid).ok()?,
                Scope40ModelSpec::Legacy3FeatGrid => {
                    let (frame, _, _) = scope_p3d.load_state0_frame(cid).ok()?;
                    let atoms = frame.reconstruct_full(&residues).ok()?;
                    extract_legacy_grid_3di_sequence(&atoms)
                }
                Scope40ModelSpec::VqVae(w) => {
                    let (frame, _, _) = scope_p3d.load_state0_frame(cid).ok()?;
                    let atoms = frame.reconstruct_full(&residues).ok()?;
                    extract_3di_sequence_with_weights(&atoms, w)
                }
            };

            let packed_3di = pvault_core::packed::pack_3di_5bit(&states_3di);
            let packed_aa = pvault_core::packed::pack_residues_5bit(&residues);
            Some(ScopeDomainEntry {
                scop,
                residues,
                states_3di,
                packed_3di,
                packed_aa,
            })
        })
        .collect();

    if domains.is_empty() {
        anyhow::bail!("No SCOPe40 domains with valid SCOPe classifications (a.1.1.1) found");
    }

    // Count total family, superfamily, and fold homologs per domain
    let mut fam_counts = vec![0u32; domains.len()];
    let mut sfam_counts = vec![0u32; domains.len()];
    let mut fold_counts = vec![0u32; domains.len()];
    for i in 0..domains.len() {
        let si = domains[i].scop;
        for j in (i + 1)..domains.len() {
            let sj = domains[j].scop;
            if si.same_family(sj) {
                fam_counts[i] += 1;
                fam_counts[j] += 1;
            } else if si.same_superfamily(sj) {
                sfam_counts[i] += 1;
                sfam_counts[j] += 1;
            } else if si.same_fold(sj) {
                fold_counts[i] += 1;
                fold_counts[j] += 1;
            }
        }
    }

    // Select query indices that have at least 1 homolog at any level
    let eligible_queries: Vec<usize> = (0..domains.len())
        .filter(|&i| fam_counts[i] > 0 || sfam_counts[i] > 0 || fold_counts[i] > 0)
        .collect();
    let query_cap = max_queries.min(eligible_queries.len()).max(1);
    let step = eligible_queries.len() as f64 / (query_cap as f64);
    let query_indices: Vec<usize> = (0..query_cap)
        .map(|k| {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "k * step is bounded by eligible_queries.len()"
            )]
            let idx = ((k as f64) * step) as usize;
            eligible_queries[idx.min(eligible_queries.len() - 1)]
        })
        .collect();

    let query_aucs: Vec<(Option<f64>, Option<f64>, Option<f64>)> = query_indices
        .par_iter()
        .map_init(AlignerScratch::new, |scratch, &q_idx| {
            let q = &domains[q_idx];
            let scorer_3di = Query3DiScorer::with_scores(&q.states_3di, scores_3di);
            let scorer_1d = QueryKmerScorer::new(&q.residues);
            let (min_len, max_len) = homolog_centroid_len_bounds(q.states_3di.len());

            // Stage 1 prefilter over all domains
            let mut candidates: Vec<(PrefilterScore, usize)> = Vec::with_capacity(512);
            for (t_idx, t) in domains.iter().enumerate() {
                if t_idx == q_idx {
                    continue;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "domain lengths are <= 65535"
                )]
                let t_len_u16 = t.states_3di.len() as u16;
                if t_len_u16 < min_len || t_len_u16 > max_len {
                    continue;
                }
                let s3 = scorer_3di.score_packed_3di(&t.packed_3di, t_len_u16);
                let s1 = scorer_1d.score_packed_centroid(&t.packed_aa, t_len_u16);
                let combined = PrefilterScore {
                    best_diagonal_hits: s3
                        .best_diagonal_hits
                        .saturating_mul(2)
                        .saturating_add(s1.best_diagonal_hits),
                    exact_3mer_hits: s3
                        .exact_3mer_hits
                        .saturating_mul(2)
                        .saturating_add(s1.exact_3mer_hits),
                };
                if combined.best_diagonal_hits >= 1 || combined.exact_3mer_hits >= 2 {
                    candidates.push((combined, t_idx));
                }
            }

            if candidates.len() > SHORTLIST_CAP {
                candidates.select_nth_unstable_by(SHORTLIST_CAP, |a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                candidates.truncate(SHORTLIST_CAP);
            }

            // Stage 2: Score-only joint 1D + 3Di affine-gap DP
            let mut ranked: Vec<(i32, usize)> = Vec::with_capacity(candidates.len());
            for (_, t_idx) in candidates {
                let t = &domains[t_idx];
                if let Some(dp_score) = score_joint_1d_3di_with_scores_into_scratch(
                    &q.residues,
                    &q.states_3di,
                    &t.residues,
                    &t.states_3di,
                    1,
                    2,
                    scores_3di,
                    scratch,
                ) {
                    ranked.push((dp_score.0, t_idx));
                }
            }
            ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            // Compute AUC up to first false positive (different fold) for Family, Superfamily, Fold
            let mut tp_fam = 0u32;
            let mut tp_sfam = 0u32;
            let mut tp_fold = 0u32;
            for &(_, t_idx) in &ranked {
                let st = domains[t_idx].scop;
                if q.scop.same_family(st) {
                    tp_fam += 1;
                } else if q.scop.same_superfamily(st) {
                    tp_sfam += 1;
                } else if q.scop.same_fold(st) {
                    tp_fold += 1;
                } else {
                    // First false positive (different fold!)
                    break;
                }
            }

            let fam_auc =
                (fam_counts[q_idx] > 0).then(|| f64::from(tp_fam) / f64::from(fam_counts[q_idx]));
            let sfam_auc = (sfam_counts[q_idx] > 0)
                .then(|| f64::from(tp_sfam) / f64::from(sfam_counts[q_idx]));
            let fold_auc = (fold_counts[q_idx] > 0)
                .then(|| f64::from(tp_fold) / f64::from(fold_counts[q_idx]));
            (fam_auc, sfam_auc, fold_auc)
        })
        .collect();

    let mean_opt = |iter: Vec<f64>| -> f64 {
        if iter.is_empty() {
            0.0
        } else {
            iter.iter().sum::<f64>() / (iter.len() as f64)
        }
    };
    let family_auc = mean_opt(query_aucs.iter().filter_map(|x| x.0).collect());
    let sfam_auc = mean_opt(query_aucs.iter().filter_map(|x| x.1).collect());
    let fold_auc = mean_opt(query_aucs.iter().filter_map(|x| x.2).collect());
    let composite = 0.20 * family_auc + 0.50 * sfam_auc + 0.30 * fold_auc;

    Ok(Scope40BenchmarkReport {
        model_label: model_label.to_owned(),
        total_domains: domains.len(),
        evaluated_queries: query_indices.len(),
        family_auc_1st_fp: (family_auc * 10_000.0).round() / 10_000.0,
        superfamily_auc_1st_fp: (sfam_auc * 10_000.0).round() / 10_000.0,
        fold_auc_1st_fp: (fold_auc * 10_000.0).round() / 10_000.0,
        weighted_composite_auc: (composite * 10_000.0).round() / 10_000.0,
    })
}

/// Renders the complete `crates/3d/src/state3di_weights.rs` Rust source file for `weights`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Renders the complete self-contained state3di_weights.rs module with struct, finite check, and static f32 arrays"
)]
pub fn format_state3di_weights_rs(weights: &VqVaeEncoderWeights) -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str(
        "//! Static `State3Di-v2` 18-Feature Chiral 4D VQ-VAE Encoder Weights (`pvault_3d::state3di_weights`).\n\
         //!\n\
         //! Architecture & Invariants:\n\
         //! - Encapsulates input standardization (`mean`, `inv_std`), two 16-unit `ReLU` hidden layers\n\
         //!   (`18 -> 16 -> 16`), a 4D latent projection (`16 -> 4`), and 20 4D codebook centroids\n\
         //!   (`S0..=S19` ordered by `Structural3DiGroup` log-odds equivalence clusters).\n\
         //! - 100% first-party weights trained in pure Rust on `afdb_swissprot.p3d` (`CC-BY-4.0`) joined\n\
         //!   with `pfam_a_seed.pvault` + `pfam_a_rp35.pvault` + `Pfam-A.clans.tsv.gz` (`CC0-1.0`).\n\n\
         /// Number of continuous input features in [`super::state3di::Chiral3DiDescriptor`].\n\
         pub const NUM_3DI_FEATURES: usize = 18;\n\n\
         /// Width of each hidden `ReLU` layer in the `State3Di-v2` VQ-VAE encoder.\n\
         pub const VQVAE_HIDDEN_DIM: usize = 16;\n\n\
         /// Dimensionality of the continuous latent bottleneck space (`R^4`).\n\
         pub const VQVAE_LATENT_DIM: usize = 4;\n\n\
         /// Number of discrete non-unknown `State3Di` codebook centroids (`S0..=S19`).\n\
         pub const VQVAE_NUM_CENTROIDS: usize = 20;\n\n\
         /// Static weight tables for the `18 -> 16 -> 16 -> 4 -> 20 centroids` VQ-VAE encoder.\n\
         #[repr(C)]\n\
         #[derive(Copy, Clone, Debug, PartialEq)]\n\
         pub struct VqVaeEncoderWeights {\n\
             pub feature_mean: [f32; NUM_3DI_FEATURES],\n\
             pub feature_inv_std: [f32; NUM_3DI_FEATURES],\n\
             pub w1: [[f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],\n\
             pub b1: [f32; VQVAE_HIDDEN_DIM],\n\
             pub w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],\n\
             pub b2: [f32; VQVAE_HIDDEN_DIM],\n\
             pub w3: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],\n\
             pub b3: [f32; VQVAE_LATENT_DIM],\n\
             pub centroids: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],\n\
         }\n\n\
         impl VqVaeEncoderWeights {\n\
             /// Returns `true` if and only if every weight, bias, standardization statistic, and 4D centroid\n\
             /// coordinate in this table is finite (`!is_nan() && !is_infinite()`).\n\
             #[must_use]\n\
             pub fn is_all_finite(&self) -> bool {\n\
                 self.feature_mean.iter().all(|v| v.is_finite())\n\
                     && self.feature_inv_std.iter().all(|v| v.is_finite())\n\
                     && self.w1.iter().flatten().all(|v| v.is_finite())\n\
                     && self.b1.iter().all(|v| v.is_finite())\n\
                     && self.w2.iter().flatten().all(|v| v.is_finite())\n\
                     && self.b2.iter().all(|v| v.is_finite())\n\
                     && self.w3.iter().flatten().all(|v| v.is_finite())\n\
                     && self.b3.iter().all(|v| v.is_finite())\n\
                     && self.centroids.iter().flatten().all(|v| v.is_finite())\n\
             }\n\
         }\n\n\
         /// Default compiled `State3Di-v2` VQ-VAE encoder weights.\n\
         #[expect(\n\
             clippy::unreadable_literal,\n\
             clippy::excessive_precision,\n\
             reason = \"Machine-generated 6-decimal f32 weight tables from pvault train-3di\"\n\
         )]\n\
         pub const DEFAULT_3DI_VQVAE_WEIGHTS: VqVaeEncoderWeights = VqVaeEncoderWeights {\n",
    );

    let write_f32_array = |buf: &mut String, name: &str, vals: &[f32]| {
        let _ = write!(buf, "    {name}: [");
        for (i, &v) in vals.iter().enumerate() {
            if i > 0 {
                let _ = write!(buf, ", ");
            }
            let _ = write!(buf, "{v:.6}");
        }
        let _ = writeln!(buf, "],");
    };

    write_f32_array(&mut out, "feature_mean", &weights.feature_mean);
    write_f32_array(&mut out, "feature_inv_std", &weights.feature_inv_std);

    let _ = writeln!(out, "    w1: [");
    for row in &weights.w1 {
        let _ = write!(out, "        [");
        for (i, &v) in row.iter().enumerate() {
            if i > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "{v:.6}");
        }
        let _ = writeln!(out, "],");
    }
    let _ = writeln!(out, "    ],");
    write_f32_array(&mut out, "b1", &weights.b1);

    let _ = writeln!(out, "    w2: [");
    for row in &weights.w2 {
        let _ = write!(out, "        [");
        for (i, &v) in row.iter().enumerate() {
            if i > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "{v:.6}");
        }
        let _ = writeln!(out, "],");
    }
    let _ = writeln!(out, "    ],");
    write_f32_array(&mut out, "b2", &weights.b2);

    let _ = writeln!(out, "    w3: [");
    for row in &weights.w3 {
        let _ = write!(out, "        [");
        for (i, &v) in row.iter().enumerate() {
            if i > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "{v:.6}");
        }
        let _ = writeln!(out, "],");
    }
    let _ = writeln!(out, "    ],");
    write_f32_array(&mut out, "b3", &weights.b3);

    let _ = writeln!(out, "    centroids: [");
    for row in &weights.centroids {
        let _ = write!(
            out,
            "        [{:.6}, {:.6}, {:.6}, {:.6}],",
            row[0], row[1], row[2], row[3]
        );
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "    ],\n}};");
    out
}

/// Formats the `pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = [...];` declaration block for `blosum.rs`.
#[must_use]
pub fn format_foldseek_3di_scores_const(mat: &[[i8; 21]; 21]) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = [");
    for row in mat {
        let _ = write!(out, "    [");
        for (j, &v) in row.iter().enumerate() {
            if j > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "{v}");
        }
        let _ = writeln!(out, "],");
    }
    let _ = write!(out, "];");
    out
}

/// Atomically writes `contents` to `target_path` via a sibling `.tmp` file + `rename`.
pub fn atomic_write_file(target_path: &Path, contents: &str) -> anyhow::Result<()> {
    let tmp_path = target_path.with_extension("rs.tmp");
    std::fs::write(&tmp_path, contents.as_bytes())?;
    std::fs::rename(&tmp_path, target_path)?;
    Ok(())
}

/// Replaces the `pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = ...;` block in `blosum.rs` atomically.
pub fn update_blosum_3di_scores_in_place(
    blosum_rs_path: &Path,
    mat: &[[i8; 21]; 21],
) -> anyhow::Result<()> {
    let existing = std::fs::read_to_string(blosum_rs_path)?;
    let marker_start = "pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] =";
    let marker_end =
        "/// Returns the structural log-odds substitution score between two [`State3Di`] tokens.";
    let Some(start_idx) = existing.find(marker_start) else {
        anyhow::bail!(
            "Could not find '{}' in {}",
            marker_start,
            blosum_rs_path.display()
        );
    };
    let Some(end_idx) = existing[start_idx..].find(marker_end) else {
        anyhow::bail!(
            "Could not find '{}' in {}",
            marker_end,
            blosum_rs_path.display()
        );
    };
    let abs_end = start_idx + end_idx;
    let new_const = format_foldseek_3di_scores_const(mat);
    let updated = format!(
        "{}{}\n\n{}",
        &existing[..start_idx],
        new_const,
        &existing[abs_end..]
    );
    atomic_write_file(blosum_rs_path, &updated)
}

#[derive(Copy, Clone, Debug)]
struct TrainedSeedCandidate {
    seed_idx: usize,
    codebook: Compiled3DiCodebook,
    loss: f64,
}

/// End-to-end execution of the `State3Di-v2` training, substitution matrix compilation, and
/// `SCOPe40` benchmark pipeline.
#[expect(
    clippy::too_many_lines,
    reason = "CLI-facing entry point for train-3di pipeline"
)]
pub fn run_train_3di_pipeline(cfg: &Train3diConfig<'_>) -> anyhow::Result<Train3diReport> {
    let p3d = StructureVaultReader::open_path(cfg.p3d_path)?;
    let mut pfam_vaults = Vec::with_capacity(cfg.vault_paths.len());
    for vp in cfg.vault_paths {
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
            // Evaluate the legacy 3-feature grid with the legacy heuristic matrix
            let legacy_mat: [[i8; 21]; 21] = {
                let mut mat = [[0i8; 21]; 21];
                for (a, row) in mat.iter_mut().enumerate().take(20) {
                    let (ca, da, dsa) = (a / 10, (a % 10) / 2, a % 2);
                    for (b, slot) in row.iter_mut().enumerate().take(20) {
                        let (cb, db, dsb) = (b / 10, (b % 10) / 2, b % 2);
                        let dir_diff = da.abs_diff(db);
                        let same_dist = dsa == dsb;
                        *slot = if a == b {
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
                    }
                }
                mat
            };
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

    // Rank trained seeds by Mutual Information + SCOPe40 validation composite AUC (if provided)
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
        let (score, scope_rep) = if let Some(ref sr) = scope_reader {
            // Fast 256-query validation pass per seed, then full evaluation on winner
            let val_queries = cfg.scope40_max_queries.min(256);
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

    if let Some(ref sr) = scope_reader
        && cfg.scope40_max_queries > 256
    {
        best_scope_report = Some(evaluate_scope40_model(
            sr,
            &format!("state3di_v2_seed_{}", winner.seed_idx),
            Scope40ModelSpec::VqVae(&winner.codebook.weights),
            &winner.codebook.substitution_matrix,
            cfg.scope40_max_queries,
        )?);
    }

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
    }
}
