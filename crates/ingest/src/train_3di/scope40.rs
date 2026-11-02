//! `SCOPe40` Structural Homology Sensitivity Benchmark (`AUC_1st_FP` at Family, Superfamily, and
//! Fold Levels) (`pvault_storage::p3d::train_3di::scope40`).

use pvault_3d::state3di::{extract_3di_sequence_with_weights, extract_legacy_grid_3di_sequence};
use pvault_3d::state3di_weights::VqVaeEncoderWeights;
use pvault_core::search::{
    AlignerScratch, JointScoringWeights, PrefilterScore, Query3DiScorer, QueryKmerScorer,
    homolog_centroid_len_bounds, score_joint_1d_3di_with_scores_into_scratch,
};
use pvault_core::types::{ByteExtent, P3dChainId, Residue, SeqId, State3Di};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const SHORTLIST_CAP: usize = 300;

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

struct ScopeDomainEntry {
    scop: ScopClassification,
    residues: Vec<Residue>,
    states_3di: Vec<State3Di>,
    packed_3di: Vec<u8>,
    packed_aa: Vec<u8>,
}

struct ScopeHomologCounts {
    fam_counts: Vec<u32>,
    sfam_counts: Vec<u32>,
    fold_counts: Vec<u32>,
    query_indices: Vec<usize>,
}

fn extract_scope40_domain_profiles(
    scope_p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    model_spec: Scope40ModelSpec<'_>,
) -> anyhow::Result<Vec<ScopeDomainEntry>> {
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
    Ok(domains)
}

fn tabulate_homolog_counts_and_queries(
    domains: &[ScopeDomainEntry],
    max_queries: usize,
) -> ScopeHomologCounts {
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

    ScopeHomologCounts {
        fam_counts,
        sfam_counts,
        fold_counts,
        query_indices,
    }
}

fn evaluate_single_scope40_query(
    q_idx: usize,
    domains: &[ScopeDomainEntry],
    counts: &ScopeHomologCounts,
    scores_3di: &[[i8; 21]; 21],
    scratch: &mut AlignerScratch,
) -> (Option<f64>, Option<f64>, Option<f64>) {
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
    let weights = JointScoringWeights {
        w_1d: 1,
        w_3di: 2,
        scores_3di,
    };
    let mut ranked: Vec<(i32, usize)> = Vec::with_capacity(candidates.len());
    for (_, t_idx) in candidates {
        let t = &domains[t_idx];
        if let Some(dp_score) = score_joint_1d_3di_with_scores_into_scratch(
            &q.residues,
            &q.states_3di,
            &t.residues,
            &t.states_3di,
            weights,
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
            break;
        }
    }

    let fam_auc = (counts.fam_counts[q_idx] > 0)
        .then(|| f64::from(tp_fam) / f64::from(counts.fam_counts[q_idx]));
    let sfam_auc = (counts.sfam_counts[q_idx] > 0)
        .then(|| f64::from(tp_sfam) / f64::from(counts.sfam_counts[q_idx]));
    let fold_auc = (counts.fold_counts[q_idx] > 0)
        .then(|| f64::from(tp_fold) / f64::from(counts.fold_counts[q_idx]));
    (fam_auc, sfam_auc, fold_auc)
}

/// Evaluates `SCOPe40` sensitivity (`AUC_1st_FP` at Family, Superfamily, and Fold levels)
/// over a `.p3d` vault (`scope40.p3d`) using a [`Scope40ModelSpec`] and `scores_3di`.
pub fn evaluate_scope40_model(
    scope_p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    model_label: &str,
    model_spec: Scope40ModelSpec<'_>,
    scores_3di: &[[i8; 21]; 21],
    max_queries: usize,
) -> anyhow::Result<Scope40BenchmarkReport> {
    let domains = extract_scope40_domain_profiles(scope_p3d, model_spec)?;
    let counts = tabulate_homolog_counts_and_queries(&domains, max_queries);

    let query_aucs: Vec<(Option<f64>, Option<f64>, Option<f64>)> = counts
        .query_indices
        .par_iter()
        .map_init(AlignerScratch::new, |scratch, &q_idx| {
            evaluate_single_scope40_query(q_idx, &domains, &counts, scores_3di, scratch)
        })
        .collect();

    let mean_opt = |vals: Vec<f64>| -> f64 {
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / (vals.len() as f64)
        }
    };
    let family_auc = mean_opt(query_aucs.iter().filter_map(|x| x.0).collect());
    let sfam_auc = mean_opt(query_aucs.iter().filter_map(|x| x.1).collect());
    let fold_auc = mean_opt(query_aucs.iter().filter_map(|x| x.2).collect());
    let composite = 0.20 * family_auc + 0.50 * sfam_auc + 0.30 * fold_auc;

    Ok(Scope40BenchmarkReport {
        model_label: model_label.to_owned(),
        total_domains: domains.len(),
        evaluated_queries: counts.query_indices.len(),
        family_auc_1st_fp: (family_auc * 10_000.0).round() / 10_000.0,
        superfamily_auc_1st_fp: (sfam_auc * 10_000.0).round() / 10_000.0,
        fold_auc_1st_fp: (fold_auc * 10_000.0).round() / 10_000.0,
        weighted_composite_auc: (composite * 10_000.0).round() / 10_000.0,
    })
}
