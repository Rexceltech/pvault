//! Pure-Rust, Zero-Copy, Unsupervised `PVVSHD01`/`PVVSHD02` Multimodal VEP Training Dataset Extractor
//! (`pvault-vep-train`).
//!
//! Materializes a strictly commercial-clean, unsupervised multimodal protein corpus
//! (`pdb100` experimental multi-conformer + non-overlapping `afdb_swissprot` + viral/disordered/long
//! `msa_only`) with:
//! - Deterministic 5-fold unseen-fold transitive CV closure + hub-cap guard (`INV-VEP-TRANSITIVE-CV-1`)
//! - Single-decode 3-tier nested phylogenetic MSA shells, bounded APC-MI CSR edges, diverse
//!   homologs, `tax.pvtax` clade-balanced deep AA + indel targets, and (`PVVSHD02`) non-anchor
//!   clade-jump/depth tracks and overhang-safe affine Durbin indel targets (`INV-VEP-PHYLO-MSA-1`, `INV-VEP-GRAPH-EDGES-1`)
//! - Privileged training-only auxiliary targets with strict missingness masks (`INV-VEP-PRIVILEGED-MASK-1`)
//!   plus (`PVVSHD02`) capped `BioAssembly` 1 partner backbones, AA-agnostic `PV3DCOF2` pockets, and
//!   sequence-free 3D closure/H-bond geometry
//! - 64B-aligned `PVVSHD01` (22-section) / `PVVSHD02` (33-section) shards with generation-scoped
//!   crash-atomic cutover and sequential one-shard-at-a-time read-back verification (`INV-VEP-PVVSHD01-LAYOUT-1`, `INV-VEP-ATOMIC-IO-1`).

#![deny(unsafe_code)]

pub mod candidate_select;
pub mod extract_targets;
pub mod folds;
pub mod gemme34_sidecar;
pub mod phylo_msa;
pub mod shard_io;
pub mod struct_aux;
pub mod types;

use crate::candidate_select::{
    CorpusSelectionBudgets, PhaseAEnrichmentPaths, PhaseASelectInputs, SelectedClusterCandidate,
    select_and_enrich_candidates,
};
use crate::folds::{FoldCandidateKey, assign_unseen_fold_cv};
use crate::phylo_msa::{PhyloMsaInputs, PhyloMsaScratch, extract_phylo_msa};
use crate::shard_io::{
    ExtractedVepItem, PvvshdShardBuilder, StagedVepShardSet, VepCoverageSummary,
    VepExtractionTelemetry, VepSkippedCounters, VepTrainManifest, read_proc_rss_anon_mib,
    read_proc_vmhwm_mib, verify_staged_shards_sequential,
};
use crate::struct_aux::{StructAuxInputs, StructAuxScratch, extract_struct_and_aux};
use crate::types::{
    AuxPresenceFlags, DEFAULT_MAX_SHARD_BYTES, FoldSplitPolicy, NUM_AUX_CONT_CHANNELS,
    RawVepRecord, StructureModality, UNKNOWN_OR_GAP_AA_U8, UNMAPPED_CLUSTER_ID, VepCorpusStratum,
    VepShardFormatVersion, residue_aux_bits,
};
use anyhow::{Context, Result, bail};
use pvault_core::biophysics::pvtopo::{AlignedPvTopoBuf, PvTopoWeightsView, validate_pvtopo_bytes};
use pvault_core::types::{Residue, SeqHash64};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use rayon::prelude::*;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Bounded Rayon wave size keeping anonymous worker heap RSS well below `4.0 GiB`.
const EXTRACT_WAVE_SIZE: usize = 256;
/// Default polite CPU thread count on 8-core hosts.
pub const DEFAULT_EXTRACT_THREADS: usize = 6;

/// Complete configuration for `pvault extract-vep-train`.
#[derive(Clone, Debug)]
pub struct VepExtractConfig<'a> {
    pub p3d_vault: &'a Path,
    pub u30_vault: &'a Path,
    pub sprot_vault: &'a Path,
    pub tax_pvtax: &'a Path,
    pub pfam_vault: Option<&'a Path>,
    pub pfam_pdom: Option<&'a Path>,
    pub pfam_clans_tsv_gz: Option<&'a Path>,
    pub cath_dir: Option<&'a Path>,
    pub sprot_dat_gz: Option<&'a Path>,
    pub pvtopo_weights: Option<&'a Path>,
    pub out_dir: &'a Path,
    pub budgets: CorpusSelectionBudgets,
    pub fold_policy: FoldSplitPolicy,
    pub max_shard_bytes: u64,
    pub threads: usize,
    pub limit: Option<usize>,
    pub format: VepShardFormatVersion,
}

impl<'a> VepExtractConfig<'a> {
    #[must_use]
    pub fn with_defaults(
        p3d_vault: &'a Path,
        u30_vault: &'a Path,
        sprot_vault: &'a Path,
        tax_pvtax: &'a Path,
        out_dir: &'a Path,
    ) -> Self {
        Self {
            p3d_vault,
            u30_vault,
            sprot_vault,
            tax_pvtax,
            pfam_vault: None,
            pfam_pdom: None,
            pfam_clans_tsv_gz: None,
            cath_dir: None,
            sprot_dat_gz: None,
            pvtopo_weights: None,
            out_dir,
            budgets: CorpusSelectionBudgets::default(),
            fold_policy: FoldSplitPolicy::default(),
            max_shard_bytes: DEFAULT_MAX_SHARD_BYTES,
            threads: DEFAULT_EXTRACT_THREADS,
            limit: None,
            format: VepShardFormatVersion::V1,
        }
    }
}

struct PhaseBVaults {
    p3d_reader: StructureVaultReader<LocalP3dMmapStorage>,
    u30_reader: VaultReader<LocalMmapStorage>,
    sprot_reader: VaultReader<LocalMmapStorage>,
    pfam_reader: Option<VaultReader<LocalMmapStorage>>,
    tax_view: TaxPvtaxView,
    pvtopo_buf: Option<AlignedPvTopoBuf>,
}

impl PhaseBVaults {
    fn open(cfg: &VepExtractConfig<'_>) -> Result<Self> {
        let p3d_reader = StructureVaultReader::<LocalP3dMmapStorage>::open_path(cfg.p3d_vault)
            .with_context(|| format!("Failed to open .p3d vault {}", cfg.p3d_vault.display()))?;
        let u30_storage = LocalMmapStorage::open(cfg.u30_vault)
            .with_context(|| format!("Failed to map UniRef30 vault {}", cfg.u30_vault.display()))?;
        let u30_reader = VaultReader::open(u30_storage).with_context(|| {
            format!("Failed to open UniRef30 vault {}", cfg.u30_vault.display())
        })?;
        let sprot_storage = LocalMmapStorage::open(cfg.sprot_vault).with_context(|| {
            format!(
                "Failed to map Swiss-Prot vault {}",
                cfg.sprot_vault.display()
            )
        })?;
        let sprot_reader = VaultReader::open(sprot_storage).with_context(|| {
            format!(
                "Failed to open Swiss-Prot vault {}",
                cfg.sprot_vault.display()
            )
        })?;
        let pfam_reader = if let Some(pf_path) = cfg.pfam_vault {
            let st = LocalMmapStorage::open(pf_path)
                .with_context(|| format!("Failed to map Pfam-A vault {}", pf_path.display()))?;
            let rdr = VaultReader::open(st)
                .with_context(|| format!("Failed to open Pfam-A vault {}", pf_path.display()))?;
            Some(rdr)
        } else {
            None
        };
        let tax_view = TaxPvtaxView::open(cfg.tax_pvtax, IntegrityPolicy::HeaderOnlyFastOpen)
            .with_context(|| format!("Failed to open .pvtax {}", cfg.tax_pvtax.display()))?;

        let pvtopo_buf = if let Some(weights_path) = cfg.pvtopo_weights {
            let raw = fs::read(weights_path).with_context(|| {
                format!("Failed to read PVTOPO01 weights {}", weights_path.display())
            })?;
            let aligned = AlignedPvTopoBuf::from_slice(&raw);
            // Validate weights fail-closed upfront before Phase A/B work begins.
            let _proof = validate_pvtopo_bytes(aligned.as_bytes()).map_err(|e| {
                anyhow::anyhow!(
                    "PVTOPO01 weights {} failed validation: {e:?}",
                    weights_path.display()
                )
            })?;
            Some(aligned)
        } else {
            None
        };

        Ok(Self {
            p3d_reader,
            u30_reader,
            sprot_reader,
            pfam_reader,
            tax_view,
            pvtopo_buf,
        })
    }
}

enum WaveItemOutcome {
    Ready(Box<ExtractedVepItem>),
    Skipped(SkipKind),
}

#[repr(u8)]
#[derive(Copy, Clone)]
enum SkipKind {
    DecodeFailed,
    LenBounds,
    NoCanonicalAa,
    Missing3d,
}

struct PhaseBOutputs {
    shard_manifests: Vec<crate::shard_io::ShardManifestEntry>,
    coverage: VepCoverageSummary,
    skipped: VepSkippedCounters,
    phase_b_secs: f64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Phase B extraction orchestrator receives validated pipeline context"
)]
fn run_phase_b_extraction(
    candidates: &[SelectedClusterCandidate],
    fold_ids: &[u8],
    vaults: &PhaseBVaults,
    budgets: CorpusSelectionBudgets,
    max_shard_bytes: u64,
    threads: usize,
    format: VepShardFormatVersion,
    staging: &mut StagedVepShardSet,
) -> Result<PhaseBOutputs> {
    let t_phase_b = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("vep-extract-{i}"))
        .build()
        .context("Failed to initialize Rayon worker pool")?;

    let pvtopo_view_opt: Option<PvTopoWeightsView<'_>> = match vaults.pvtopo_buf.as_ref() {
        Some(buf) => {
            let proof = validate_pvtopo_bytes(buf.as_bytes())
                .map_err(|e| anyhow::anyhow!("PVTOPO01 validation failed: {e:?}"))?;
            let view = PvTopoWeightsView::from_validated_bytes(buf.as_bytes(), proof)
                .map_err(|e| anyhow::anyhow!("PVTOPO01 view creation failed: {e:?}"))?;
            Some(view)
        }
        None => None,
    };

    let mut shard_index = 0u32;
    let mut builder = PvvshdShardBuilder::with_format(shard_index, format);
    let mut shard_manifests = Vec::new();
    let mut coverage = VepCoverageSummary::default();
    let mut skipped = VepSkippedCounters::default();

    let indexed_cands: Vec<(&SelectedClusterCandidate, u8)> =
        candidates.iter().zip(fold_ids.iter().copied()).collect();

    for wave in indexed_cands.chunks(EXTRACT_WAVE_SIZE) {
        let wave_results: Vec<WaveItemOutcome> = pool.install(|| {
            wave.par_iter()
                .map_init(
                    || (PhyloMsaScratch::new(), StructAuxScratch::new()),
                    |(msa_scratch, aux_scratch), &(cand, fold_id)| {
                        extract_one_candidate(
                            cand,
                            fold_id,
                            vaults,
                            pvtopo_view_opt.as_ref(),
                            budgets,
                            format,
                            msa_scratch,
                            aux_scratch,
                        )
                    },
                )
                .collect()
        });

        for outcome in wave_results {
            match outcome {
                WaveItemOutcome::Ready(item) => {
                    let apc_edges = item.apc_edge_dst_u16.len() as u64;
                    let gauss_dca_edges = item.gauss_dca_edge_dst_u16.len() as u64;
                    let pushed_rec = builder.push(&item)?;
                    coverage.observe_record_v4(&pushed_rec, apc_edges, gauss_dca_edges);
                    if builder.estimated_bytes() >= max_shard_bytes && builder.num_records() > 0 {
                        let entry = staging.stage_shard(&builder)?;
                        shard_manifests.push(entry);
                        shard_index += 1;
                        builder = PvvshdShardBuilder::with_format(shard_index, format);
                    }
                }
                WaveItemOutcome::Skipped(kind) => match kind {
                    SkipKind::DecodeFailed => skipped.skipped_decode_failed += 1,
                    SkipKind::LenBounds => skipped.skipped_len_bounds += 1,
                    SkipKind::NoCanonicalAa => skipped.skipped_no_canonical_aa += 1,
                    SkipKind::Missing3d => skipped.skipped_missing_3d_for_3d_stratum += 1,
                },
            }
        }
    }

    if builder.num_records() > 0 {
        let entry = staging.stage_shard(&builder)?;
        shard_manifests.push(entry);
    }

    Ok(PhaseBOutputs {
        shard_manifests,
        coverage,
        skipped,
        phase_b_secs: t_phase_b.elapsed().as_secs_f64(),
    })
}

/// Runs the complete `PVVSHD01` / `PVVSHD02` shard extraction pipeline end-to-end.
pub fn run_vep_extract_pipeline(cfg: &VepExtractConfig<'_>) -> Result<VepTrainManifest> {
    if cfg.max_shard_bytes < 1024 * 1024 {
        bail!("--max-shard-bytes must be >= 1 MiB");
    }
    if cfg.budgets.min_seq_len == 0 || cfg.budgets.min_seq_len > cfg.budgets.max_seq_len {
        bail!(
            "Invalid length bounds: min={} > max={}",
            cfg.budgets.min_seq_len,
            cfg.budgets.max_seq_len
        );
    }

    let t_total = Instant::now();
    let threads = cfg.threads.max(1);
    let budgets = cfg
        .limit
        .map_or(cfg.budgets, |lim| cfg.budgets.with_total_limit(lim));

    let mut staging = StagedVepShardSet::new(cfg.out_dir)?;
    let vaults = PhaseBVaults::open(cfg)?;

    let t_phase_a = Instant::now();
    let (candidates, selection_stats) = select_and_enrich_candidates(&PhaseASelectInputs {
        p3d_reader: &vaults.p3d_reader,
        u30_reader: &vaults.u30_reader,
        sprot_reader: &vaults.sprot_reader,
        pfam_reader: vaults.pfam_reader.as_ref(),
        tax_view: &vaults.tax_view,
        u30_vault_path: cfg.u30_vault,
        sprot_vault_path: cfg.sprot_vault,
        enrich: PhaseAEnrichmentPaths {
            cath_dir: cfg.cath_dir,
            pfam_clans_tsv_gz: cfg.pfam_clans_tsv_gz,
            pfam_vault: cfg.pfam_vault,
            pfam_pdom: cfg.pfam_pdom,
            sprot_dat_gz: cfg.sprot_dat_gz,
        },
        budgets,
    })?;
    let phase_a_secs = t_phase_a.elapsed().as_secs_f64();

    let fold_keys: Vec<FoldCandidateKey> = candidates
        .iter()
        .map(|c| FoldCandidateKey {
            cluster_key: c.cluster_key,
            u30_cid: c.u30_cid,
            sprot_cid: c.sprot_cid,
            seq_hash64: c.seq_hash64,
            cath_h_key: c.cath_h_key,
            pfam_fam_id: c.pfam_fam_id,
            pfam_clan_id: c.pfam_clan_id,
            stratum: c.stratum,
        })
        .collect();
    let fold_outcome = assign_unseen_fold_cv(&fold_keys, cfg.fold_policy);

    let phase_b = run_phase_b_extraction(
        &candidates,
        &fold_outcome.fold_ids,
        &vaults,
        budgets,
        cfg.max_shard_bytes,
        threads,
        cfg.format,
        &mut staging,
    )?;

    // Release ALL Phase B vault mmaps & candidate metadata BEFORE sequential read-back verification.
    drop(candidates);
    drop(vaults);

    let t_verify = Instant::now();
    let staged_refs = staging.staged_entries();
    let leakage_report = verify_staged_shards_sequential(&staged_refs, &fold_outcome.hub_cap)?;
    let verify_secs = t_verify.elapsed().as_secs_f64();

    let total_elapsed_secs = t_total.elapsed().as_secs_f64();
    let total_shard_bytes: u64 = phase_b.shard_manifests.iter().map(|s| s.byte_len).sum();
    let clusters_per_sec = if total_elapsed_secs > 0.0 {
        (phase_b.coverage.total_clusters as f64) / total_elapsed_secs
    } else {
        0.0
    };

    let manifest = VepTrainManifest {
        format_magic: cfg.format.magic_str().to_owned(),
        format_version: cfg.format.version_u32(),
        header_bytes: cfg.format.header_bytes(),
        record_bytes: cfg.format.record_bytes(),
        num_sections: cfg.format.num_sections(),
        unsupervised_only: true,
        selection: selection_stats,
        hub_cap: fold_outcome.hub_cap,
        cross_fold_leakage: leakage_report,
        coverage: phase_b.coverage,
        skipped: phase_b.skipped,
        telemetry: VepExtractionTelemetry {
            phase_a_secs,
            phase_b_secs: phase_b.phase_b_secs,
            verify_secs,
            total_elapsed_secs,
            clusters_per_sec,
            total_shard_bytes,
            peak_rss_mib: read_proc_vmhwm_mib(),
            anon_rss_mib: read_proc_rss_anon_mib(),
            threads_used: threads,
        },
        shards: phase_b.shard_manifests,
    };

    staging.commit(&manifest)?;
    Ok(manifest)
}

fn decode_anchor_sequence(
    cand: &SelectedClusterCandidate,
    vaults: &PhaseBVaults,
) -> Option<Vec<Residue>> {
    if let Some(cid) = cand.anchor_cid {
        if let Ok(seq) = vaults.p3d_reader.unpack_chain_residues(cid)
            && !seq.is_empty()
        {
            return Some(seq);
        }
        if let Ok(chain) = vaults.p3d_reader.load_chain(cid)
            && !chain.residues.is_empty()
        {
            return Some(chain.residues);
        }
    }
    if let Some(sid) = cand.u30_seq_id
        && let Ok(seq) = vaults.u30_reader.decode_sequence(sid)
    {
        return Some(seq);
    }
    if let Some(sid) = cand.sprot_seq_id
        && let Ok(seq) = vaults.sprot_reader.decode_sequence(sid)
    {
        return Some(seq);
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Per-candidate Rayon worker assembles complete PVVSHD01/PVVSHD02 ExtractedVepItem sequentially"
)]
fn extract_one_candidate(
    cand: &SelectedClusterCandidate,
    fold_id: u8,
    vaults: &PhaseBVaults,
    pvtopo_weights: Option<&PvTopoWeightsView<'_>>,
    budgets: CorpusSelectionBudgets,
    format: VepShardFormatVersion,
    msa_scratch: &mut PhyloMsaScratch,
    aux_scratch: &mut StructAuxScratch,
) -> WaveItemOutcome {
    let Some(anchor_seq) = decode_anchor_sequence(cand, vaults) else {
        return WaveItemOutcome::Skipped(SkipKind::DecodeFailed);
    };
    let l = anchor_seq.len();
    if l < usize::from(budgets.min_seq_len) || l > usize::from(budgets.max_seq_len) {
        return WaveItemOutcome::Skipped(SkipKind::LenBounds);
    }
    if !anchor_seq.iter().any(|r| r.as_usize() < 20) {
        return WaveItemOutcome::Skipped(SkipKind::NoCanonicalAa);
    }

    let seq_hash64 = SeqHash64::compute(&anchor_seq).get();
    let aa_u8: Vec<u8> = anchor_seq
        .iter()
        .map(|&r| {
            let idx = r.as_usize();
            if idx < 20 {
                u8::try_from(idx).unwrap_or(UNKNOWN_OR_GAP_AA_U8)
            } else {
                UNKNOWN_OR_GAP_AA_U8
            }
        })
        .collect();

    // 1. Single-decode nested 3-tier phylogenetic MSA + APC-MI + deep targets + homologs (+ V2 clade-jump/affine indel).
    let msa = extract_phylo_msa(
        &PhyloMsaInputs {
            anchor: &anchor_seq,
            anchor_tax_id: cand.tax_id,
            seq_hash64,
            u30_reader: &vaults.u30_reader,
            u30_cid: cand.u30_cid,
            u30_seq_id: cand.u30_seq_id,
            pfam_reader: vaults.pfam_reader.as_ref(),
            pfam_cid: cand.pfam_cid,
            tax_view: &vaults.tax_view,
        },
        format,
        msa_scratch,
    );

    // Decode canonical Swiss-Prot sequence only when reviewed FT sites are present so
    // `struct_aux` can project canonical UniProt coordinates onto the anchor frame without bias.
    let sprot_canon_seq = if cand.sprot_sites.is_some() {
        cand.sprot_seq_id
            .and_then(|sid| vaults.sprot_reader.decode_sequence(sid).ok())
    } else {
        None
    };

    // 2. 3D coordinates, secondary conformers + RMSF, B-factors, BioAssembly 1, BioLiP2, Swiss-Prot, PVTOPO01 (+ V2 partner/cofactor/closure).
    let mut s_aux = extract_struct_and_aux(
        &StructAuxInputs {
            anchor_seq: &anchor_seq,
            anchor_cid: cand.anchor_cid,
            secondary_cids: &cand.secondary_cids,
            p3d_reader: &vaults.p3d_reader,
            uniprot_stem: cand.uniprot_stem.as_deref(),
            sprot_sites: cand.sprot_sites.as_ref(),
            sprot_canonical_seq: sprot_canon_seq.as_deref(),
            coarse_tax: cand.coarse_tax,
            msa_profile_f32: &msa.pvtopo_msa_profile_f32,
            has_msa_col: &msa.has_msa_col,
            msa_n_eff: crate::types::f16_bits_to_f32(msa.n_eff_tier_f16[0]).max(1.0),
            pvtopo_weights,
        },
        format,
        aux_scratch,
    );

    if cand.stratum != VepCorpusStratum::MsaOnly && s_aux.modality == StructureModality::None {
        return WaveItemOutcome::Skipped(SkipKind::Missing3d);
    }

    // Merge MSA column validity into `aux_site_flags_u16` and pack `aux_cont_f16` [L, 4].
    let mut aux_flags: AuxPresenceFlags = s_aux.aux_flags;
    msa.apply_aux_flags(&mut aux_flags);

    let mut aux_cont_f16 = vec![0u16; l * NUM_AUX_CONT_CHANNELS];
    for i in 0..l {
        if msa.has_msa_col.get(i).copied().unwrap_or(false) {
            s_aux.aux_site_flags_u16[i] |= residue_aux_bits::HAS_MSA_COL;
        }
        let base = i * NUM_AUX_CONT_CHANNELS;
        aux_cont_f16[base] = s_aux.conformer_rmsf_f16[i];
        aux_cont_f16[base + 1] = s_aux.norm_bfactor_z_f16[i];
        aux_cont_f16[base + 2] = msa.deep_del_prob_f16.get(i).copied().unwrap_or(0);
        aux_cont_f16[base + 3] = msa.deep_ins_prob_f16.get(i).copied().unwrap_or(0);
    }

    let record = assemble_raw_record(cand, fold_id, l, budgets, &msa, &s_aux, aux_flags);
    WaveItemOutcome::Ready(Box::new(ExtractedVepItem {
        accession: cand.accession.clone(),
        record,
        aa_u8,
        aux_site_flags_u16: s_aux.aux_site_flags_u16,
        aux_cont_f16,
        coord_n_ca_c_o_f32: s_aux.coord_n_ca_c_o_f32,
        coord_mask_u8: s_aux.coord_mask_u8,
        coord_qual_f16: s_aux.coord_qual_f16,
        dssp_3di_u8: s_aux.dssp_3di_u8,
        hse_up_down_f16: s_aux.hse_up_down_f16,
        sec_conf_n_ca_c_o_f32: s_aux.sec_conf_n_ca_c_o_f32,
        sec_conf_mask_u8: s_aux.sec_conf_mask_u8,
        phylo_shells_u8: msa.phylo_shells_u8,
        phylo_tier_scalars_f16: msa.phylo_tier_scalars_f16,
        deep_aa_target_f16: msa.deep_aa_target_f16,
        phylo_kingdom_rate_f16: msa.phylo_kingdom_rate_f16,
        homolog_aa_u8: msa.homolog_aa_u8,
        apc_local_row_offsets: msa.apc_local_row_offsets,
        apc_edge_dst_u16: msa.apc_edge_dst_u16,
        apc_edge_val_f16: msa.apc_edge_val_f16,
        pvtopo_posteriors_f16: s_aux.pvtopo_posteriors_f16,
        evo_clade_jump_u8: msa.evo_clade_jump_u8,
        evo_clade_depth_u8: msa.evo_clade_depth_u8,
        indel_hmm_trans_f16: msa.affine_indel.trans_f16,
        indel_hmm_valid_u8: msa.affine_indel.valid_u8,
        indel_ins_aa_u8: msa.affine_indel.ins_aa_u8,
        partner_coord_n_ca_c_o_f32: s_aux.partner_crop.coord_n_ca_c_o_f32,
        partner_meta_u32: s_aux.partner_crop.meta_u32,
        cofactor_class_mask_u16: s_aux.cofactor_pocket.class_mask_u16,
        cofactor_geom_f16: s_aux.cofactor_pocket.geom_f16,
        closure_3d_f16: s_aux.closure_geom.closure_3d_f16,
        indel_ss_class_u8: s_aux.closure_geom.indel_ss_class_u8,
        evo_gemme_epi_f16: msa.evo_gemme_epi_f16,
        evo_gemme_ind_f16: msa.evo_gemme_ind_f16,
        shell_log1p_neff_v4_f16: msa.shell_log1p_neff_v4_f16,
        evo_boltz_loo_b4_f16: msa.evo_boltz_loo_b4_f16,
        evo_boltz_loo_b16_f16: msa.evo_boltz_loo_b16_f16,
        evo_tkf91_indel_f16: msa.evo_tkf91_indel_f16,
        gauss_dca_local_row_offsets: msa.gauss_dca_local_row_offsets,
        gauss_dca_edge_dst_u16: msa.gauss_dca_edge_dst_u16,
        gauss_dca_edge_frob_f16: msa.gauss_dca_edge_frob_f16,
        gauss_dca_j_pairs: msa.gauss_dca_j_pairs,
        gnm_dynamics_f16: s_aux.gnm_dynamics_f16,
        phys_ddg_f16: s_aux.phys_ddg_f16,
    }))
}

fn assemble_raw_record(
    cand: &SelectedClusterCandidate,
    fold_id: u8,
    seq_len: usize,
    budgets: CorpusSelectionBudgets,
    msa: &crate::phylo_msa::ExtractedPhyloMsa,
    s_aux: &crate::struct_aux::ExtractedStructAndAux,
    aux_flags: AuxPresenceFlags,
) -> RawVepRecord {
    RawVepRecord {
        seq_hash64: cand.seq_hash64,
        cath_h_key: cand.cath_h_key,
        u30_cid: cand.u30_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
        sprot_cid: cand.sprot_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
        pfam_fam_id: cand.pfam_fam_id,
        pfam_clan_id: cand.pfam_clan_id,
        tax_id: cand.tax_id,
        msa_depth_full: msa.msa_depth_full,
        aux_flags: aux_flags.bits(),
        seq_len: u16::try_from(seq_len).unwrap_or(budgets.max_seq_len),
        resolution_hundredths: s_aux.resolution_hundredths,
        mean_plddt_x100: s_aux.mean_plddt_x100,
        shell_present_mask: msa.shell_present_mask,
        n_eff_tier_f16: msa.n_eff_tier_f16,
        shell_log1p_neff_f16: msa.shell_log1p_neff_f16,
        fold_id,
        stratum: cand.stratum as u8,
        modality: s_aux.modality as u8,
        num_conformers: s_aux.num_conformers,
        num_distinct_tiers: msa.num_distinct_tiers,
        tier_dedup_map: msa.tier_dedup_map,
        homolog_count: msa.homolog_count,
        kingdom_breadth_mask: msa.kingdom_breadth_mask,
        coarse_tax: cand.coarse_tax as u8,
        msa_source: msa.msa_source as u8,
        ..RawVepRecord::default()
    }
}
