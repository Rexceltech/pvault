//! Targeted `PVVSHD01` Multimodal Feature Extractor for Arbitrary Evaluation Panels
//! (e.g., S669 thermostability + Disjoint `ClinVar` clinical panels).
//!
//! Reuses the exact [`extract_phylo_msa`], [`extract_struct_and_aux`], [`PvvshdShardBuilder`],
//! and [`StagedVepShardSet`] codepaths from `extract-vep-train` so pre-extracted evaluation
//! shards guarantee 100% bit-for-bit `PVVSHD01` feature parity with `VepPottsGnn` and
//! `MmapPvvepModel`.

use crate::candidate_select::CandidateSelectionStats;
use crate::folds::HubCapSummary;
use crate::phylo_msa::{ExtractedPhyloMsa, PhyloMsaInputs, PhyloMsaScratch, extract_phylo_msa};
use crate::shard_io::{
    ExtractedVepItem, PvvshdShardBuilder, StagedVepShardSet, VepCoverageSummary,
    VepExtractionTelemetry, VepSkippedCounters, VepTrainManifest, read_proc_rss_anon_mib,
    read_proc_vmhwm_mib, verify_staged_shards_sequential,
};
use crate::struct_aux::{
    ExtractedStructAndAux, StructAuxInputs, StructAuxScratch, extract_struct_and_aux,
};
use crate::types::{
    AuxPresenceFlags, DEFAULT_MAX_SHARD_BYTES, MAX_VEP_SEQ_LEN, MIN_VEP_SEQ_LEN,
    NUM_AUX_CONT_CHANNELS, RawVepRecord, StructureModality, UNKNOWN_OR_GAP_AA_U8,
    UNMAPPED_CLUSTER_ID, VepCorpusStratum, VepShardFormatVersion, f16_bits_to_f32,
    residue_aux_bits,
};
use anyhow::{Context, Result, bail};
use pvault_core::biophysics::pvtopo::CoarseTaxonomy;
use pvault_core::types::{ClusterId, P3dChainId, Residue, SeqHash64, SeqId, TaxId};
use pvault_query::dms_scoring::search_best_pfam_fallback_cluster;
use pvault_query::p3d_join::{
    P3dJoinIndex, P3dJoinParentStamp, p3djoin_companion_path, try_load_p3djoin_sidecar,
};
use pvault_query::reader::VaultSearchExt;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::CrossTableJoinKey;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

/// Minimum `UniRef30` cluster size before triggering SWAR homolog search / `Pfam-A` fallback.
const MIN_DIRECT_U30_MEMBERS: u32 = 5;

/// One target protein specification loaded from a `--targets-tsv` file.
#[derive(Clone, Debug)]
pub struct VepTargetSpec {
    pub accession: String,
    pub seq: String,
    pub p3d_hint: Option<String>,
    pub uniprot_ac: Option<String>,
    pub tax_id: u32,
}

/// Configuration for [`run_vep_extract_targets_pipeline`].
#[derive(Clone, Debug)]
pub struct VepExtractTargetsConfig<'a> {
    pub targets_tsv: &'a Path,
    pub p3d_vault: &'a Path,
    pub u30_vault: &'a Path,
    pub sprot_vault: &'a Path,
    pub tax_pvtax: &'a Path,
    pub pfam_vault: Option<&'a Path>,
    pub out_dir: &'a Path,
    pub max_shard_bytes: u64,
    pub threads: usize,
    pub format: VepShardFormatVersion,
}

/// Per-target resolution & feature coverage receipt persisted to `targets_report.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TargetResolutionReport {
    pub accession: String,
    pub seq_len: usize,
    pub seq_hash64: u64,
    pub has_3d: bool,
    pub modality: String,
    pub p3d_acc: Option<String>,
    pub resolution_path_3d: String,
    pub coord_modeled_residues: usize,
    pub coord_coverage: f32,
    pub has_msa: bool,
    pub msa_source: String,
    pub resolution_path_msa: String,
    pub msa_depth_full: u32,
    pub n_eff_full: f32,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub pfam_cid: Option<u32>,
}

/// Top-level output of [`run_vep_extract_targets_pipeline`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VepTargetsRunReport {
    pub total_targets: usize,
    pub extracted_targets: usize,
    pub with_3d: usize,
    pub with_msa: usize,
    pub with_both_3d_and_msa: usize,
    pub elapsed_secs: f64,
    pub targets: Vec<TargetResolutionReport>,
}

/// Parses a tab-separated targets file (`accession\tseq\tp3d_hint\tuniprot_ac\ttax_id`).
pub fn parse_targets_tsv(path: &Path) -> Result<Vec<VepTargetSpec>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read targets TSV {}", path.display()))?;
    let mut out = Vec::new();
    for (lineno, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if lineno == 0
            && cols
                .first()
                .is_some_and(|c| c.eq_ignore_ascii_case("accession"))
        {
            continue;
        }
        if cols.len() < 2 {
            bail!(
                "{}:{}: expected at least 2 tab-separated columns (accession, seq)",
                path.display(),
                lineno + 1
            );
        }
        let accession = cols[0].trim().to_owned();
        let seq = cols[1].trim().to_ascii_uppercase();
        if accession.is_empty() || seq.is_empty() {
            bail!(
                "{}:{}: empty accession or sequence",
                path.display(),
                lineno + 1
            );
        }
        let p3d_hint = cols
            .get(2)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let uniprot_ac = cols
            .get(3)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let tax_id = cols
            .get(4)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::parse::<u32>)
            .transpose()
            .with_context(|| format!("{}:{}: invalid tax_id", path.display(), lineno + 1))?
            .unwrap_or(0);
        out.push(VepTargetSpec {
            accession,
            seq,
            p3d_hint,
            uniprot_ac,
            tax_id,
        });
    }
    if out.is_empty() {
        bail!("No target rows found in {}", path.display());
    }
    Ok(out)
}

fn load_optional_p3djoin(
    vault_path: &Path,
    vault_reader: &VaultReader<LocalMmapStorage>,
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
) -> Option<P3dJoinIndex> {
    let sidecar = p3djoin_companion_path(vault_path);
    if !sidecar.exists() {
        return None;
    }
    let stamp = P3dJoinParentStamp::from_readers(vault_reader, p3d_reader);
    try_load_p3djoin_sidecar(&sidecar, &stamp)
}

fn resolve_coarse_tax(tax_view: &TaxPvtaxView, tax_id: u32) -> CoarseTaxonomy {
    let sk = TaxId::new(tax_id)
        .and_then(|t| tax_view.superkingdom_tax_id(t))
        .map(TaxId::get);
    CoarseTaxonomy::from_superkingdom_id(sk)
}

fn encode_anchor_residues(seq: &str) -> Vec<Residue> {
    seq.bytes()
        .map(|b| Residue::from_ascii(b).unwrap_or(Residue::X))
        .collect()
}

struct TargetVaults {
    p3d_reader: StructureVaultReader<LocalP3dMmapStorage>,
    u30_reader: VaultReader<LocalMmapStorage>,
    sprot_reader: VaultReader<LocalMmapStorage>,
    pfam_reader: Option<VaultReader<LocalMmapStorage>>,
    u30_join: Option<P3dJoinIndex>,
    sprot_join: Option<P3dJoinIndex>,
    pfam_join: Option<P3dJoinIndex>,
    tax_view: TaxPvtaxView,
}

impl TargetVaults {
    fn open(cfg: &VepExtractTargetsConfig<'_>) -> Result<Self> {
        let p3d_reader = StructureVaultReader::<LocalP3dMmapStorage>::open_path(cfg.p3d_vault)
            .with_context(|| format!("Failed to open .p3d vault {}", cfg.p3d_vault.display()))?;
        let u30_reader =
            VaultReader::open(LocalMmapStorage::open(cfg.u30_vault).with_context(|| {
                format!("Failed to map UniRef30 vault {}", cfg.u30_vault.display())
            })?)?;
        let sprot_reader =
            VaultReader::open(LocalMmapStorage::open(cfg.sprot_vault).with_context(|| {
                format!(
                    "Failed to map Swiss-Prot vault {}",
                    cfg.sprot_vault.display()
                )
            })?)?;
        let pfam_reader = if let Some(pf_path) = cfg.pfam_vault {
            Some(VaultReader::open(
                LocalMmapStorage::open(pf_path)
                    .with_context(|| format!("Failed to map Pfam-A vault {}", pf_path.display()))?,
            )?)
        } else {
            None
        };
        let u30_join = load_optional_p3djoin(cfg.u30_vault, &u30_reader, &p3d_reader);
        let sprot_join = load_optional_p3djoin(cfg.sprot_vault, &sprot_reader, &p3d_reader);
        let pfam_join = cfg
            .pfam_vault
            .zip(pfam_reader.as_ref())
            .and_then(|(p, r)| load_optional_p3djoin(p, r, &p3d_reader));
        let tax_view = TaxPvtaxView::open(cfg.tax_pvtax, IntegrityPolicy::HeaderOnlyFastOpen)
            .with_context(|| format!("Failed to open .pvtax {}", cfg.tax_pvtax.display()))?;

        Ok(Self {
            p3d_reader,
            u30_reader,
            sprot_reader,
            pfam_reader,
            u30_join,
            sprot_join,
            pfam_join,
            tax_view,
        })
    }
}

fn resolve_anchor_3d(
    spec: &VepTargetSpec,
    seq_hash: SeqHash64,
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
) -> (Option<P3dChainId>, &'static str) {
    if let Some(ref hint) = spec.p3d_hint
        && let Some(cid) = p3d_reader.resolve_primary_chain_id_for_selector(hint)
    {
        return (Some(cid), "p3d_hint");
    }
    if let Some(ref ac) = spec.uniprot_ac
        && let Some(cid) = p3d_reader.resolve_primary_chain_id_for_selector(ac)
    {
        return (Some(cid), "uniprot_ac");
    }
    if let Some(cid) = p3d_reader
        .resolve_join(CrossTableJoinKey::BySeqHash(seq_hash))
        .into_iter()
        .next()
    {
        return (Some(cid), "seq_hash64");
    }
    (None, "none")
}

fn u30_cluster_members(vaults: &TargetVaults, cid_raw: u32) -> u32 {
    ClusterId::new(cid_raw)
        .and_then(|c| vaults.u30_reader.cluster_meta(c))
        .map_or(0, |m| m.member_count)
}

fn resolve_u30_cluster(
    spec: &VepTargetSpec,
    anchor_seq: &[Residue],
    anchor_cid: Option<P3dChainId>,
    vaults: &TargetVaults,
) -> (Option<SeqId>, Option<u32>, &'static str) {
    let u30_view = vaults.u30_reader.index_view();
    let mut direct: Option<(Option<SeqId>, u32, &'static str)> = None;

    if let Some(cid) = anchor_cid
        && let Some(sid) = vaults
            .u30_join
            .as_ref()
            .and_then(|j| j.seq_id_for_chain(cid))
        && let Some(ucid) = u30_view.cluster_id_for_seq(sid)
    {
        direct = Some((Some(sid), ucid.get(), "u30_p3djoin"));
    }

    if direct.is_none()
        && let Some(ref ac) = spec.uniprot_ac
    {
        if let Some(sid) = vaults.u30_reader.metadata().lookup_accession(ac)
            && let Some(ucid) = u30_view.cluster_id_for_seq(sid)
        {
            direct = Some((Some(sid), ucid.get(), "u30_acc_exact"));
        } else if let Some(lim) = NonZeroU32::new(8) {
            for (sid, _) in vaults.u30_reader.metadata().lookup_accession_stem(ac, lim) {
                if let Some(ucid) = u30_view.cluster_id_for_seq(sid) {
                    direct = Some((Some(sid), ucid.get(), "u30_acc_stem"));
                    break;
                }
            }
        }
    }

    if let Some((sid, cid_raw, path)) = direct
        && u30_cluster_members(vaults, cid_raw) >= MIN_DIRECT_U30_MEMBERS
    {
        return (sid, Some(cid_raw), path);
    }

    if let Some(best) = vaults
        .u30_reader
        .search_homologous_clusters(anchor_seq, 30, None)
        .into_iter()
        .max_by_key(|h| h.alignment_score)
    {
        let best_members = u30_cluster_members(vaults, best.cluster_id.get());
        let direct_members = direct.map_or(0, |(_, c, _)| u30_cluster_members(vaults, c));
        if best_members > direct_members {
            return (None, Some(best.cluster_id.get()), "u30_swar_search");
        }
    }

    match direct {
        Some((sid, cid_raw, path)) => (sid, Some(cid_raw), path),
        None => (None, None, "none"),
    }
}

fn resolve_sprot_cluster(
    spec: &VepTargetSpec,
    anchor_cid: Option<P3dChainId>,
    vaults: &TargetVaults,
) -> Option<u32> {
    let sp_view = vaults.sprot_reader.index_view();
    if let Some(cid) = anchor_cid
        && let Some(sid) = vaults
            .sprot_join
            .as_ref()
            .and_then(|j| j.seq_id_for_chain(cid))
        && let Some(scid) = sp_view.cluster_id_for_seq(sid)
    {
        return Some(scid.get());
    }
    if let Some(ref ac) = spec.uniprot_ac {
        if let Some(sid) = vaults.sprot_reader.metadata().lookup_accession(ac)
            && let Some(scid) = sp_view.cluster_id_for_seq(sid)
        {
            return Some(scid.get());
        }
        if let Some(lim) = NonZeroU32::new(8) {
            for (sid, _) in vaults
                .sprot_reader
                .metadata()
                .lookup_accession_stem(ac, lim)
            {
                if let Some(scid) = sp_view.cluster_id_for_seq(sid) {
                    return Some(scid.get());
                }
            }
        }
    }
    None
}

fn resolve_pfam_cluster(
    anchor_seq: &[Residue],
    anchor_cid: Option<P3dChainId>,
    u30_cid: Option<u32>,
    vaults: &TargetVaults,
) -> Option<u32> {
    let pfam_reader = vaults.pfam_reader.as_ref()?;
    let pfam_view = pfam_reader.index_view();
    if let Some(cid) = anchor_cid
        && let Some(sid) = vaults
            .pfam_join
            .as_ref()
            .and_then(|j| j.seq_id_for_chain(cid))
        && let Some(pcid) = pfam_view.cluster_id_for_seq(sid)
    {
        return Some(pcid.get());
    }
    let u30_shallow =
        u30_cid.is_none_or(|c| u30_cluster_members(vaults, c) < MIN_DIRECT_U30_MEMBERS);
    if u30_shallow {
        return search_best_pfam_fallback_cluster(pfam_reader, anchor_seq).map(ClusterId::get);
    }
    None
}

struct TargetLookupIds {
    seq_hash64: u64,
    tax_id: u32,
    coarse_tax: CoarseTaxonomy,
    p3d_acc: Option<String>,
    res_path_3d: &'static str,
    res_path_msa: &'static str,
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
    pfam_cid: Option<u32>,
}

#[expect(
    clippy::too_many_lines,
    reason = "Assembles complete PVVSHD01/PVVSHD02 ExtractedVepItem and TargetResolutionReport together"
)]
fn build_target_item_and_report(
    spec: &VepTargetSpec,
    aa_u8: Vec<u8>,
    ids: TargetLookupIds,
    msa: ExtractedPhyloMsa,
    mut s_aux: ExtractedStructAndAux,
) -> (ExtractedVepItem, TargetResolutionReport) {
    let l = aa_u8.len();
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

    let stratum = match s_aux.modality {
        StructureModality::Experimental => VepCorpusStratum::Pdb100,
        StructureModality::AlphaFold => VepCorpusStratum::AfdbSwissProt,
        StructureModality::None => VepCorpusStratum::MsaOnly,
    };
    let coord_modeled = s_aux.coord_mask_u8.iter().filter(|&&b| b != 0).count();
    let coord_cov = if l > 0 {
        (coord_modeled as f32) / (l as f32)
    } else {
        0.0
    };
    let n_eff_full = f16_bits_to_f32(msa.n_eff_tier_f16[2]);

    let record = RawVepRecord {
        seq_hash64: ids.seq_hash64,
        cath_h_key: 0,
        u30_cid: ids.u30_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
        sprot_cid: ids.sprot_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
        pfam_fam_id: 0,
        pfam_clan_id: 0,
        tax_id: ids.tax_id,
        msa_depth_full: msa.msa_depth_full,
        aux_flags: aux_flags.bits(),
        seq_len: u16::try_from(l).unwrap_or(MAX_VEP_SEQ_LEN),
        resolution_hundredths: s_aux.resolution_hundredths,
        mean_plddt_x100: s_aux.mean_plddt_x100,
        shell_present_mask: msa.shell_present_mask,
        n_eff_tier_f16: msa.n_eff_tier_f16,
        shell_log1p_neff_f16: msa.shell_log1p_neff_f16,
        fold_id: 1,
        stratum: stratum as u8,
        modality: s_aux.modality as u8,
        num_conformers: s_aux.num_conformers,
        num_distinct_tiers: msa.num_distinct_tiers,
        tier_dedup_map: msa.tier_dedup_map,
        homolog_count: msa.homolog_count,
        kingdom_breadth_mask: msa.kingdom_breadth_mask,
        coarse_tax: ids.coarse_tax as u8,
        msa_source: msa.msa_source as u8,
        ..RawVepRecord::default()
    };

    let item = ExtractedVepItem {
        accession: spec.accession.clone(),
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
    };

    let report = TargetResolutionReport {
        accession: spec.accession.clone(),
        seq_len: l,
        seq_hash64: ids.seq_hash64,
        has_3d: s_aux.modality != StructureModality::None && coord_modeled > 0,
        modality: format!("{:?}", s_aux.modality),
        p3d_acc: ids.p3d_acc,
        resolution_path_3d: ids.res_path_3d.to_owned(),
        coord_modeled_residues: coord_modeled,
        coord_coverage: coord_cov,
        has_msa: msa.has_msa,
        msa_source: format!("{:?}", msa.msa_source),
        resolution_path_msa: ids.res_path_msa.to_owned(),
        msa_depth_full: msa.msa_depth_full,
        n_eff_full,
        u30_cid: ids.u30_cid,
        sprot_cid: ids.sprot_cid,
        pfam_cid: ids.pfam_cid,
    };
    (item, report)
}

fn extract_one_target(
    spec: &VepTargetSpec,
    vaults: &TargetVaults,
    format: VepShardFormatVersion,
    msa_scratch: &mut PhyloMsaScratch,
    aux_scratch: &mut StructAuxScratch,
) -> Result<(ExtractedVepItem, TargetResolutionReport)> {
    let anchor_seq = encode_anchor_residues(&spec.seq);
    let l = anchor_seq.len();
    if l < usize::from(MIN_VEP_SEQ_LEN) || l > usize::from(MAX_VEP_SEQ_LEN) {
        bail!(
            "Target '{}' length {} out of PVVSHD01 bounds {}..={}",
            spec.accession,
            l,
            MIN_VEP_SEQ_LEN,
            MAX_VEP_SEQ_LEN
        );
    }
    if !anchor_seq.iter().any(|r| r.as_usize() < 20) {
        bail!("Target '{}' has zero canonical amino acids", spec.accession);
    }

    let seq_hash = SeqHash64::compute(&anchor_seq);
    let seq_hash64 = seq_hash.get();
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

    let (anchor_cid, res_path_3d) = resolve_anchor_3d(spec, seq_hash, &vaults.p3d_reader);
    let p3d_acc = anchor_cid.and_then(|cid| {
        SeqId::new(cid.get()).and_then(|sid| vaults.p3d_reader.metadata().get_accession(sid).ok())
    });
    let (u30_seq_id, u30_cid, res_path_msa) =
        resolve_u30_cluster(spec, &anchor_seq, anchor_cid, vaults);
    let sprot_cid = resolve_sprot_cluster(spec, anchor_cid, vaults);
    let pfam_cid = resolve_pfam_cluster(&anchor_seq, anchor_cid, u30_cid, vaults);

    let tax_id = if spec.tax_id != 0 {
        spec.tax_id
    } else if let Some(sid) = u30_seq_id {
        vaults
            .u30_reader
            .metadata()
            .seq_tax_id(sid)
            .map_or(0, TaxId::get)
    } else {
        0
    };
    let coarse_tax = resolve_coarse_tax(&vaults.tax_view, tax_id);

    let msa = extract_phylo_msa(
        &PhyloMsaInputs {
            anchor: &anchor_seq,
            anchor_tax_id: tax_id,
            seq_hash64,
            u30_reader: &vaults.u30_reader,
            u30_cid,
            u30_seq_id,
            pfam_reader: vaults.pfam_reader.as_ref(),
            pfam_cid,
            tax_view: &vaults.tax_view,
        },
        format,
        msa_scratch,
    );

    let s_aux = extract_struct_and_aux(
        &StructAuxInputs {
            anchor_seq: &anchor_seq,
            anchor_cid,
            secondary_cids: &[],
            p3d_reader: &vaults.p3d_reader,
            uniprot_stem: spec.uniprot_ac.as_deref(),
            sprot_sites: None,
            sprot_canonical_seq: None,
            coarse_tax,
            msa_profile_f32: &msa.pvtopo_msa_profile_f32,
            has_msa_col: &msa.has_msa_col,
            msa_n_eff: f16_bits_to_f32(msa.n_eff_tier_f16[0]).max(1.0),
            pvtopo_weights: None,
        },
        format,
        aux_scratch,
    );

    let ids = TargetLookupIds {
        seq_hash64,
        tax_id,
        coarse_tax,
        p3d_acc,
        res_path_3d,
        res_path_msa,
        u30_cid,
        sprot_cid,
        pfam_cid,
    };
    Ok(build_target_item_and_report(spec, aa_u8, ids, msa, s_aux))
}

fn stage_extracted_targets(
    results: Vec<Result<(ExtractedVepItem, TargetResolutionReport)>>,
    max_shard_bytes: u64,
    format: VepShardFormatVersion,
    staging: &mut StagedVepShardSet,
) -> Result<(
    Vec<crate::shard_io::ShardManifestEntry>,
    VepCoverageSummary,
    Vec<TargetResolutionReport>,
)> {
    let mut shard_index = 0u32;
    let mut builder = PvvshdShardBuilder::with_format(shard_index, format);
    let mut shard_manifests = Vec::new();
    let mut coverage = VepCoverageSummary::default();
    let mut reports = Vec::with_capacity(results.len());

    for res in results {
        let (item, rep) = res?;
        let apc_edges = item.apc_edge_dst_u16.len() as u64;
        let gauss_dca_edges = item.gauss_dca_edge_dst_u16.len() as u64;
        let pushed = builder.push(&item)?;
        coverage.observe_record_v4(&pushed, apc_edges, gauss_dca_edges);
        reports.push(rep);
        if builder.estimated_bytes() >= max_shard_bytes && builder.num_records() > 0 {
            let entry = staging.stage_shard(&builder)?;
            shard_manifests.push(entry);
            shard_index += 1;
            builder = PvvshdShardBuilder::with_format(shard_index, format);
        }
    }
    if builder.num_records() > 0 {
        let entry = staging.stage_shard(&builder)?;
        shard_manifests.push(entry);
    }
    Ok((shard_manifests, coverage, reports))
}

/// Runs targeted `PVVSHD01` / `PVVSHD02` multimodal feature extraction for all proteins listed in `--targets-tsv`.
pub fn run_vep_extract_targets_pipeline(
    cfg: &VepExtractTargetsConfig<'_>,
) -> Result<(VepTrainManifest, VepTargetsRunReport)> {
    let t_total = Instant::now();
    let specs = parse_targets_tsv(cfg.targets_tsv)?;
    let threads = cfg.threads.max(1);
    let max_shard_bytes = cfg
        .max_shard_bytes
        .max(DEFAULT_MAX_SHARD_BYTES.min(1024 * 1024));

    let mut staging = StagedVepShardSet::new(cfg.out_dir)?;
    let vaults = TargetVaults::open(cfg)?;

    let t_b = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("vep-tgt-{i}"))
        .build()
        .context("Failed to initialize Rayon worker pool")?;

    let results: Vec<Result<(ExtractedVepItem, TargetResolutionReport)>> = pool.install(|| {
        specs
            .par_iter()
            .map_init(
                || (PhyloMsaScratch::new(), StructAuxScratch::new()),
                |(msa_sc, aux_sc), spec| {
                    extract_one_target(spec, &vaults, cfg.format, msa_sc, aux_sc)
                },
            )
            .collect()
    });
    let (shard_manifests, coverage, reports) =
        stage_extracted_targets(results, max_shard_bytes, cfg.format, &mut staging)?;
    let phase_b_secs = t_b.elapsed().as_secs_f64();
    drop(vaults);

    let t_v = Instant::now();
    let hub_cap = HubCapSummary::default();
    let staged_refs = staging.staged_entries();
    let leakage_report = verify_staged_shards_sequential(&staged_refs, &hub_cap)?;
    let verify_secs = t_v.elapsed().as_secs_f64();

    let total_elapsed_secs = t_total.elapsed().as_secs_f64();
    let total_shard_bytes: u64 = shard_manifests.iter().map(|s| s.byte_len).sum();
    let clusters_per_sec = if total_elapsed_secs > 0.0 {
        (coverage.total_clusters as f64) / total_elapsed_secs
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
        selection: CandidateSelectionStats::default(),
        hub_cap,
        cross_fold_leakage: leakage_report,
        coverage,
        skipped: VepSkippedCounters::default(),
        telemetry: VepExtractionTelemetry {
            phase_a_secs: 0.0,
            phase_b_secs,
            verify_secs,
            total_elapsed_secs,
            clusters_per_sec,
            total_shard_bytes,
            peak_rss_mib: read_proc_vmhwm_mib(),
            anon_rss_mib: read_proc_rss_anon_mib(),
            threads_used: threads,
        },
        shards: shard_manifests,
    };
    staging.commit(&manifest)?;

    let with_3d = reports.iter().filter(|r| r.has_3d).count();
    let with_msa = reports.iter().filter(|r| r.has_msa).count();
    let with_both = reports.iter().filter(|r| r.has_3d && r.has_msa).count();
    let run_report = VepTargetsRunReport {
        total_targets: specs.len(),
        extracted_targets: reports.len(),
        with_3d,
        with_msa,
        with_both_3d_and_msa: with_both,
        elapsed_secs: total_elapsed_secs,
        targets: reports,
    };

    let rep_path = cfg.out_dir.join("targets_report.json");
    let rep_json = serde_json::to_string_pretty(&run_report)?;
    fs::write(&rep_path, rep_json)
        .with_context(|| format!("Failed to write {}", rep_path.display()))?;

    Ok((manifest, run_report))
}
