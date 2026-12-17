//! Stratified Multimodal Corpus Selection (`pdb100` + non-overlapping `afdb_swissprot` +
//! viral/disordered/long `msa_only`), 1:N Protein-to-Pfam/Clan Join, CATH v4.3.0 Superfamily
//! Resolution, and Streaming Swiss-Prot `FT ACT_SITE`/`BINDING` Enrichment
//! (`INV-VEP-LICENSE-CLEAN-1`, `INV-VEP-TRANSITIVE-CV-1`, `INV-VEP-LEN-BOUNDS-1`).

use crate::struct_aux::SwissProtSiteMask;
use crate::types::{
    CanonicalClusterKey, MAX_CONFORMERS, MAX_VEP_SEQ_LEN, MIN_VEP_SEQ_LEN, VepCorpusStratum,
    pack_cath_h_key, parse_pfam_clan_id, parse_pfam_fam_id,
};
use anyhow::{Context, Result, bail};
use flate2::read::MultiGzDecoder;
use pvault_3d_train::cath::{
    extract_pdb4_from_p3d_acc, normalize_uniprot_ac_for_exclusion, parse_cath_domain_specs,
};
use pvault_core::biophysics::pvtopo::CoarseTaxonomy;
use pvault_core::types::{
    ClusterId, FamilyId, P3dChainId, Residue, SeqHash64, SeqId, StructureSource, TaxId,
};
use pvault_query::p3d_join::{
    P3dJoinEntriesView, P3dJoinEntry, P3dJoinIndex, P3dJoinParentStamp, p3djoin_companion_path,
    try_load_p3djoin_sidecar,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::dom_sidecar_companion_path;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::pdom::DomainSidecarView;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::NonZeroU32;
use std::path::Path;

/// Maximum experimental resolution in hundredths of an Angstrom (`3.50 Å`).
pub const MAX_PDB_RESOLUTION_HUNDREDTHS: u16 = 350;
/// Minimum AFDB Swiss-Prot mean pLDDT (`70`).
pub const MIN_AFDB_MEAN_PLDDT: u8 = 70;
/// Default stratum quotas targeting `~115k` clusters (`25k` PDB + `68k` AFDB + `22k` MSA-only).
pub const DEFAULT_TARGET_PDB_CLUSTERS: usize = 25_000;
pub const DEFAULT_TARGET_AFDB_CLUSTERS: usize = 68_000;
pub const DEFAULT_TARGET_MSA_ONLY_CLUSTERS: usize = 22_000;
/// NCBI Taxonomy ID for Viruses superkingdom.
const NCBI_VIRUSES: u32 = 10_239;

/// Stratified corpus size caps (`--limit` proportionally scales all three strata).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusSelectionBudgets {
    pub target_pdb_clusters: usize,
    pub target_afdb_clusters: usize,
    pub target_msa_only_clusters: usize,
    pub min_seq_len: u16,
    pub max_seq_len: u16,
    pub max_pdb_resolution_hundredths: u16,
    pub min_afdb_mean_plddt: u8,
}

impl Default for CorpusSelectionBudgets {
    fn default() -> Self {
        Self {
            target_pdb_clusters: DEFAULT_TARGET_PDB_CLUSTERS,
            target_afdb_clusters: DEFAULT_TARGET_AFDB_CLUSTERS,
            target_msa_only_clusters: DEFAULT_TARGET_MSA_ONLY_CLUSTERS,
            min_seq_len: MIN_VEP_SEQ_LEN,
            max_seq_len: MAX_VEP_SEQ_LEN,
            max_pdb_resolution_hundredths: MAX_PDB_RESOLUTION_HUNDREDTHS,
            min_afdb_mean_plddt: MIN_AFDB_MEAN_PLDDT,
        }
    }
}

impl CorpusSelectionBudgets {
    /// Scales budgets proportionally when `--limit` is requested (e.g. `1,000`-cluster smoke test).
    #[must_use]
    pub fn with_total_limit(mut self, total_limit: usize) -> Self {
        let orig_total = self
            .target_pdb_clusters
            .saturating_add(self.target_afdb_clusters)
            .saturating_add(self.target_msa_only_clusters)
            .max(1);
        if total_limit < orig_total {
            let pdb = ((total_limit.saturating_mul(25)) / 100).max(1);
            let msa = ((total_limit.saturating_mul(20)) / 100).max(1);
            let afdb = total_limit.saturating_sub(pdb).saturating_sub(msa);
            self.target_pdb_clusters = pdb;
            self.target_afdb_clusters = afdb;
            self.target_msa_only_clusters = msa;
        }
        self
    }
}

/// Phase A selection & enrichment telemetry persisted into `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CandidateSelectionStats {
    pub p3d_chains_scanned: usize,
    pub pdb_clusters_found: usize,
    pub pdb_clusters_selected: usize,
    pub afdb_clusters_found: usize,
    pub afdb_clusters_selected: usize,
    pub msa_only_viral_selected: usize,
    pub msa_only_long_selected: usize,
    pub msa_only_disordered_or_other_selected: usize,
    pub cath_annotated_count: usize,
    pub pfam_fam_annotated_count: usize,
    pub pfam_clan_annotated_count: usize,
    pub sprot_sites_annotated_count: usize,
}

/// One admitted cluster representative ready for 5-fold CV assignment and Phase B extraction.
#[derive(Clone, Debug)]
pub struct SelectedClusterCandidate {
    pub accession: String,
    pub uniprot_stem: Option<String>,
    pub stratum: VepCorpusStratum,
    pub cluster_key: CanonicalClusterKey,
    pub seq_hash64: u64,
    pub seq_len: u16,
    pub tax_id: u32,
    pub coarse_tax: CoarseTaxonomy,
    pub anchor_cid: Option<P3dChainId>,
    pub secondary_cids: Vec<P3dChainId>,
    pub u30_seq_id: Option<SeqId>,
    pub u30_cid: Option<u32>,
    pub sprot_seq_id: Option<SeqId>,
    pub sprot_cid: Option<u32>,
    pub pfam_fam_id: u32,
    pub pfam_clan_id: u32,
    pub pfam_cid: Option<u32>,
    pub cath_h_key: u64,
    pub sprot_sites: Option<SwissProtSiteMask>,
}

/// Optional Phase A enrichment paths (fail closed when explicitly supplied and unreadable).
pub struct PhaseAEnrichmentPaths<'a> {
    pub cath_dir: Option<&'a Path>,
    pub pfam_clans_tsv_gz: Option<&'a Path>,
    pub pfam_vault: Option<&'a Path>,
    pub pfam_pdom: Option<&'a Path>,
    pub sprot_dat_gz: Option<&'a Path>,
}

/// Inputs for Phase A stratified selection & annotation.
pub struct PhaseASelectInputs<'a> {
    pub p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub u30_reader: &'a VaultReader<LocalMmapStorage>,
    pub sprot_reader: &'a VaultReader<LocalMmapStorage>,
    pub pfam_reader: Option<&'a VaultReader<LocalMmapStorage>>,
    pub tax_view: &'a TaxPvtaxView,
    pub u30_vault_path: &'a Path,
    pub sprot_vault_path: &'a Path,
    pub enrich: PhaseAEnrichmentPaths<'a>,
    pub budgets: CorpusSelectionBudgets,
}

#[derive(Clone)]
struct PdbChainRank {
    cid: P3dChainId,
    res_h: u16,
    span_len: u16,
    seq_hash64: u64,
    u30_seq_id: Option<SeqId>,
    u30_cid: Option<u32>,
    sprot_seq_id: Option<SeqId>,
    sprot_cid: Option<u32>,
    pdb4: Option<[u8; 4]>,
}

#[derive(Clone)]
struct AfdbChainRank {
    cid: P3dChainId,
    mean_plddt: u8,
    span_len: u16,
    seq_hash64: u64,
    u30_seq_id: Option<SeqId>,
    u30_cid: Option<u32>,
    sprot_seq_id: Option<SeqId>,
    sprot_cid: Option<u32>,
}

/// Runs Phase A stratified selection + 1:N Pfam/Clan + CATH v4.3.0 + Swiss-Prot `FT ACT_SITE`/`BINDING`
/// enrichment. All Phase A-only join structures (`p3djoin`, `pdom`, CATH tables) are dropped
/// before returning so Phase B runs with minimal resident memory (`INV-VEP-ATOMIC-IO-1`).
pub fn select_and_enrich_candidates(
    inp: &PhaseASelectInputs<'_>,
) -> Result<(Vec<SelectedClusterCandidate>, CandidateSelectionStats)> {
    let mut stats = CandidateSelectionStats::default();

    // Load `.p3djoin` sidecars for UniRef30 and Swiss-Prot for O(1) chain -> cluster resolution.
    let u30_join = load_optional_p3djoin(inp.u30_vault_path, inp.u30_reader, inp.p3d_reader);
    let sprot_join = load_optional_p3djoin(inp.sprot_vault_path, inp.sprot_reader, inp.p3d_reader);

    // 1. Single linear pass over `structures.p3d` collecting PDB100 & AFDB Swiss-Prot clusters.
    let (pdb_groups, afdb_groups, scanned) = scan_p3d_strata(
        inp.p3d_reader,
        inp.u30_reader,
        inp.sprot_reader,
        u30_join.as_ref(),
        sprot_join.as_ref(),
        inp.budgets,
    );
    stats.p3d_chains_scanned = scanned;
    stats.pdb_clusters_found = pdb_groups.len();
    stats.afdb_clusters_found = afdb_groups.len();

    let mut dedup = ClusterDedupSets::default();
    let mut selected: Vec<SelectedClusterCandidate> = Vec::with_capacity(
        inp.budgets
            .target_pdb_clusters
            .saturating_add(inp.budgets.target_afdb_clusters)
            .saturating_add(inp.budgets.target_msa_only_clusters),
    );

    // 2. Select Stratum 1 (`pdb100`, up to 4 conformers per cluster).
    let pdb_selected = select_pdb_stratum(pdb_groups, inp, &mut dedup);
    stats.pdb_clusters_selected = pdb_selected.len();
    selected.extend(pdb_selected);

    // 3. Select Stratum 2 (`afdb_swissprot`, strictly non-overlapping with Stratum 1).
    let afdb_selected = select_afdb_stratum(afdb_groups, inp, &mut dedup);
    stats.afdb_clusters_selected = afdb_selected.len();
    selected.extend(afdb_selected);

    // Release 3D join sidecars before MSA-only scan.
    drop(u30_join);
    drop(sprot_join);

    // 4. Select Stratum 3 (`msa_only`: viral + long-domain + disordered/other clusters).
    let (msa_only, n_viral, n_long, n_other) = select_msa_only_stratum(inp, &mut dedup);
    stats.msa_only_viral_selected = n_viral;
    stats.msa_only_long_selected = n_long;
    stats.msa_only_disordered_or_other_selected = n_other;
    selected.extend(msa_only);

    // 5. Enrich CATH v4.3.0 H-superfamily (`cath_h_key`, fail closed if supplied & malformed).
    if let Some(cath_dir) = inp.enrich.cath_dir {
        stats.cath_annotated_count = enrich_cath_superfamilies(cath_dir, &mut selected)?;
    }

    // 6. Enrich Pfam-A dominant `(pfam_fam_id, pfam_clan_id, pfam_cid)` via 1:N `pfam_a.p3djoin`
    //    + `pfam_a.pvault` / `pfam_a.pdom` + 5-column `Pfam-A.clans.tsv.gz`.
    let fam_to_clan = if let Some(clans_path) = inp.enrich.pfam_clans_tsv_gz {
        parse_pfam_clans_tsv_gz(clans_path)?
    } else {
        HashMap::new()
    };

    if let Some(pfam_reader) = inp.pfam_reader
        && let Some(pfam_vault_path) = inp.enrich.pfam_vault
    {
        enrich_pfam_1_to_n(
            pfam_vault_path,
            pfam_reader,
            inp.p3d_reader,
            inp.enrich.pfam_pdom,
            &fam_to_clan,
            &mut selected,
        )?;
    } else if inp.enrich.pfam_pdom.is_some() {
        bail!("--pfam-pdom requires --pfam-vault to be supplied");
    }

    // 7. Stream `uniprot_sprot.dat.gz` filtered to admitted UniProt stems for FT ACT_SITE / BINDING
    //    and backup DR Pfam family annotations on reviewed entries.
    if let Some(sprot_dat_path) = inp.enrich.sprot_dat_gz {
        stats.sprot_sites_annotated_count =
            enrich_sprot_active_and_binding_sites(sprot_dat_path, &fam_to_clan, &mut selected)?;
    }

    stats.pfam_fam_annotated_count = selected.iter().filter(|c| c.pfam_fam_id != 0).count();
    stats.pfam_clan_annotated_count = selected.iter().filter(|c| c.pfam_clan_id != 0).count();

    // Deterministic canonical ordering across strata and accessions.
    selected.sort_unstable_by(|a, b| {
        a.stratum
            .cmp(&b.stratum)
            .then_with(|| a.accession.cmp(&b.accession))
            .then_with(|| a.seq_hash64.cmp(&b.seq_hash64))
    });

    Ok((selected, stats))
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

#[inline]
fn is_commercial_pdb(src: StructureSource) -> bool {
    matches!(src, StructureSource::WwPdb)
}

#[inline]
fn is_commercial_afdb(src: StructureSource) -> bool {
    matches!(src, StructureSource::AfdbSwissProt)
}

fn scan_p3d_strata(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    u30_reader: &VaultReader<LocalMmapStorage>,
    sprot_reader: &VaultReader<LocalMmapStorage>,
    u30_join: Option<&P3dJoinIndex>,
    sprot_join: Option<&P3dJoinIndex>,
    budgets: CorpusSelectionBudgets,
) -> (
    HashMap<CanonicalClusterKey, Vec<PdbChainRank>>,
    HashMap<CanonicalClusterKey, AfdbChainRank>,
    usize,
) {
    let view = p3d_reader.index_view();
    let chains = view.chains();
    let soa = view.soa_3d();
    let u30_view = u30_reader.index_view();
    let sprot_view = sprot_reader.index_view();

    let mut pdb_groups: HashMap<CanonicalClusterKey, Vec<PdbChainRank>> = HashMap::new();
    let mut afdb_groups: HashMap<CanonicalClusterKey, AfdbChainRank> = HashMap::new();

    for (c_idx, entry) in chains.iter().enumerate() {
        let Ok(raw_cid) = u32::try_from(c_idx) else {
            continue;
        };
        let Some(cid) = P3dChainId::new(raw_cid) else {
            continue;
        };
        if entry.span_len < budgets.min_seq_len || entry.span_len > budgets.max_seq_len {
            continue;
        }
        let Some(src) = soa.source(c_idx) else {
            continue;
        };
        let is_pdb = is_commercial_pdb(src);
        let is_afdb = is_commercial_afdb(src);
        if !is_pdb && !is_afdb {
            continue;
        }

        if is_pdb {
            let res_h = soa.resolution_hundredths_at(c_idx);
            // Exclude structures without resolution or coarser than 3.50 A.
            if res_h == 0 || res_h > budgets.max_pdb_resolution_hundredths {
                continue;
            }
            let u30_seq_id = u30_join.and_then(|j| j.seq_id_for_chain(cid));
            let u30_cid = u30_seq_id
                .and_then(|sid| u30_view.cluster_id_for_seq(sid))
                .map(ClusterId::get);
            let sprot_seq_id = sprot_join.and_then(|j| j.seq_id_for_chain(cid));
            let sprot_cid = sprot_seq_id
                .and_then(|sid| sprot_view.cluster_id_for_seq(sid))
                .map(ClusterId::get);
            let ckey = CanonicalClusterKey::resolve(u30_cid, sprot_cid, entry.seq_hash64);
            let pdb4 = SeqId::new(cid.get())
                .and_then(|sid| p3d_reader.metadata().get_accession(sid).ok())
                .and_then(|acc| extract_pdb4_from_p3d_acc(&acc));

            let cand = PdbChainRank {
                cid,
                res_h,
                span_len: entry.span_len,
                seq_hash64: entry.seq_hash64,
                u30_seq_id,
                u30_cid,
                sprot_seq_id,
                sprot_cid,
                pdb4,
            };
            let grp = pdb_groups.entry(ckey).or_default();
            insert_ranked_pdb_conformer(grp, cand);
        } else {
            let Some(mean_plddt) = soa.predicted_mean_plddt_at(c_idx) else {
                continue;
            };
            if mean_plddt < budgets.min_afdb_mean_plddt {
                continue;
            }
            let u30_seq_id = u30_join.and_then(|j| j.seq_id_for_chain(cid));
            let u30_cid = u30_seq_id
                .and_then(|sid| u30_view.cluster_id_for_seq(sid))
                .map(ClusterId::get);
            let sprot_seq_id = sprot_join.and_then(|j| j.seq_id_for_chain(cid));
            let sprot_cid = sprot_seq_id
                .and_then(|sid| sprot_view.cluster_id_for_seq(sid))
                .map(ClusterId::get);
            let ckey = CanonicalClusterKey::resolve(u30_cid, sprot_cid, entry.seq_hash64);
            let cand = AfdbChainRank {
                cid,
                mean_plddt,
                span_len: entry.span_len,
                seq_hash64: entry.seq_hash64,
                u30_seq_id,
                u30_cid,
                sprot_seq_id,
                sprot_cid,
            };
            afdb_groups
                .entry(ckey)
                .and_modify(|best| {
                    if (
                        cand.mean_plddt,
                        cand.span_len,
                        core::cmp::Reverse(cand.cid.get()),
                    ) > (
                        best.mean_plddt,
                        best.span_len,
                        core::cmp::Reverse(best.cid.get()),
                    ) {
                        *best = cand.clone();
                    }
                })
                .or_insert(cand);
        }
    }

    (pdb_groups, afdb_groups, chains.len())
}

/// Keeps up to `MAX_CONFORMERS * 2 = 8` top-ranked PDB candidates per cluster (preferring distinct
/// PDB 4-char entry stems so real multi-conformer ensembles span distinct crystal forms/states).
fn insert_ranked_pdb_conformer(grp: &mut Vec<PdbChainRank>, cand: PdbChainRank) {
    // Avoid keeping multiple chains from the exact same PDB 4-char entry when better resolution exists.
    if let Some(pdb4) = cand.pdb4
        && let Some(existing) = grp.iter_mut().find(|x| x.pdb4 == Some(pdb4))
    {
        if (
            cand.res_h,
            core::cmp::Reverse(cand.span_len),
            cand.cid.get(),
        ) < (
            existing.res_h,
            core::cmp::Reverse(existing.span_len),
            existing.cid.get(),
        ) {
            *existing = cand;
        }
        return;
    }
    grp.push(cand);
    grp.sort_unstable_by(|a, b| {
        a.res_h
            .cmp(&b.res_h)
            .then_with(|| b.span_len.cmp(&a.span_len))
            .then_with(|| a.cid.get().cmp(&b.cid.get()))
    });
    grp.truncate(MAX_CONFORMERS.saturating_mul(2));
}

#[derive(Default)]
struct ClusterDedupSets {
    u30_cids: HashSet<u32>,
    sprot_cids: HashSet<u32>,
    seq_hashes: HashSet<u64>,
}

fn select_pdb_stratum(
    pdb_groups: HashMap<CanonicalClusterKey, Vec<PdbChainRank>>,
    inp: &PhaseASelectInputs<'_>,
    dedup: &mut ClusterDedupSets,
) -> Vec<SelectedClusterCandidate> {
    let p3d_reader = inp.p3d_reader;
    let u30_reader = inp.u30_reader;
    let sprot_reader = inp.sprot_reader;
    let tax_view = inp.tax_view;
    let budget = inp.budgets.target_pdb_clusters;
    let used_u30 = &mut dedup.u30_cids;
    let used_sprot = &mut dedup.sprot_cids;
    let used_hashes = &mut dedup.seq_hashes;
    let mut ranked: Vec<(CanonicalClusterKey, Vec<PdbChainRank>)> = pdb_groups
        .into_iter()
        .filter(|(_, v)| !v.is_empty())
        .collect();
    // Prefer multi-conformer clusters with high resolution and strong coverage deterministically.
    ranked.sort_unstable_by(|(ka, va), (kb, vb)| {
        let a0 = &va[0];
        let b0 = &vb[0];
        b0.u30_cid
            .is_some()
            .cmp(&a0.u30_cid.is_some())
            .then_with(|| {
                vb.len()
                    .min(MAX_CONFORMERS)
                    .cmp(&va.len().min(MAX_CONFORMERS))
            })
            .then_with(|| a0.res_h.cmp(&b0.res_h))
            .then_with(|| b0.span_len.cmp(&a0.span_len))
            .then_with(|| ka.cmp(kb))
    });

    let mut out = Vec::with_capacity(budget.min(ranked.len()));
    for (ckey, group) in ranked {
        if out.len() >= budget {
            break;
        }
        let anchor = &group[0];
        if anchor.u30_cid.is_some_and(|c| used_u30.contains(&c))
            || anchor.sprot_cid.is_some_and(|c| used_sprot.contains(&c))
            || used_hashes.contains(&anchor.seq_hash64)
        {
            continue;
        }
        let Some(sid) = SeqId::new(anchor.cid.get()) else {
            continue;
        };
        let Ok(acc) = p3d_reader.metadata().get_accession(sid) else {
            continue;
        };
        let uniprot_stem = resolve_p3d_uniprot_stem(p3d_reader, anchor.cid, false);
        let tax_id = resolve_candidate_tax_id(
            p3d_reader.metadata().seq_tax_id(sid),
            anchor.sprot_seq_id,
            anchor.u30_seq_id,
            sprot_reader,
            u30_reader,
        );
        let coarse_tax = resolve_coarse_tax(tax_view, tax_id);
        let secondary_cids: Vec<P3dChainId> = group
            .iter()
            .skip(1)
            .take(MAX_CONFORMERS.saturating_mul(2).saturating_sub(1))
            .map(|c| c.cid)
            .collect();

        if let Some(c) = anchor.u30_cid {
            used_u30.insert(c);
        }
        if let Some(c) = anchor.sprot_cid {
            used_sprot.insert(c);
        }
        used_hashes.insert(anchor.seq_hash64);

        out.push(SelectedClusterCandidate {
            accession: acc,
            uniprot_stem,
            stratum: VepCorpusStratum::Pdb100,
            cluster_key: ckey,
            seq_hash64: anchor.seq_hash64,
            seq_len: anchor.span_len,
            tax_id,
            coarse_tax,
            anchor_cid: Some(anchor.cid),
            secondary_cids,
            u30_seq_id: anchor.u30_seq_id,
            u30_cid: anchor.u30_cid,
            sprot_seq_id: anchor.sprot_seq_id,
            sprot_cid: anchor.sprot_cid,
            pfam_fam_id: 0,
            pfam_clan_id: 0,
            pfam_cid: None,
            cath_h_key: 0,
            sprot_sites: None,
        });
    }
    out
}

fn select_afdb_stratum(
    afdb_groups: HashMap<CanonicalClusterKey, AfdbChainRank>,
    inp: &PhaseASelectInputs<'_>,
    dedup: &mut ClusterDedupSets,
) -> Vec<SelectedClusterCandidate> {
    let p3d_reader = inp.p3d_reader;
    let u30_reader = inp.u30_reader;
    let sprot_reader = inp.sprot_reader;
    let tax_view = inp.tax_view;
    let budget = inp.budgets.target_afdb_clusters;
    let used_u30 = &mut dedup.u30_cids;
    let used_sprot = &mut dedup.sprot_cids;
    let used_hashes = &mut dedup.seq_hashes;
    let mut ranked: Vec<(CanonicalClusterKey, AfdbChainRank)> = afdb_groups.into_iter().collect();
    ranked.sort_unstable_by(|(ka, a), (kb, b)| {
        b.u30_cid
            .is_some()
            .cmp(&a.u30_cid.is_some())
            .then_with(|| b.mean_plddt.cmp(&a.mean_plddt))
            .then_with(|| b.span_len.cmp(&a.span_len))
            .then_with(|| ka.cmp(kb))
    });

    let mut out = Vec::with_capacity(budget.min(ranked.len()));
    for (ckey, cand) in ranked {
        if out.len() >= budget {
            break;
        }
        if cand.u30_cid.is_some_and(|c| used_u30.contains(&c))
            || cand.sprot_cid.is_some_and(|c| used_sprot.contains(&c))
            || used_hashes.contains(&cand.seq_hash64)
        {
            continue;
        }
        let Some(sid) = SeqId::new(cand.cid.get()) else {
            continue;
        };
        let Ok(acc) = p3d_reader.metadata().get_accession(sid) else {
            continue;
        };
        let uniprot_stem = resolve_p3d_uniprot_stem(p3d_reader, cand.cid, true);
        let tax_id = resolve_candidate_tax_id(
            p3d_reader.metadata().seq_tax_id(sid),
            cand.sprot_seq_id,
            cand.u30_seq_id,
            sprot_reader,
            u30_reader,
        );
        let coarse_tax = resolve_coarse_tax(tax_view, tax_id);

        if let Some(c) = cand.u30_cid {
            used_u30.insert(c);
        }
        if let Some(c) = cand.sprot_cid {
            used_sprot.insert(c);
        }
        used_hashes.insert(cand.seq_hash64);

        out.push(SelectedClusterCandidate {
            accession: acc,
            uniprot_stem,
            stratum: VepCorpusStratum::AfdbSwissProt,
            cluster_key: ckey,
            seq_hash64: cand.seq_hash64,
            seq_len: cand.span_len,
            tax_id,
            coarse_tax,
            anchor_cid: Some(cand.cid),
            secondary_cids: Vec::new(),
            u30_seq_id: cand.u30_seq_id,
            u30_cid: cand.u30_cid,
            sprot_seq_id: cand.sprot_seq_id,
            sprot_cid: cand.sprot_cid,
            pfam_fam_id: 0,
            pfam_clan_id: 0,
            pfam_cid: None,
            cath_h_key: 0,
            sprot_sites: None,
        });
    }
    out
}

/// Selects Stratum 3 (`msa_only`: viral, long-domain, and disordered/other MSA clusters) by
/// streaming cluster centroids from `sprot2503` + `uniref30_2601` without overlap with 3D strata.
fn select_msa_only_stratum(
    inp: &PhaseASelectInputs<'_>,
    dedup: &mut ClusterDedupSets,
) -> (Vec<SelectedClusterCandidate>, usize, usize, usize) {
    let budgets = inp.budgets;
    let total_budget = budgets.target_msa_only_clusters;
    if total_budget == 0 {
        return (Vec::new(), 0, 0, 0);
    }
    let viral_quota = total_budget / 3;
    let long_quota = total_budget / 3;
    let other_quota = total_budget
        .saturating_sub(viral_quota)
        .saturating_sub(long_quota);

    let mut viral_out = Vec::with_capacity(viral_quota);
    let mut long_out = Vec::with_capacity(long_quota);
    let mut other_out = Vec::with_capacity(other_quota);

    let u30_view = inp.u30_reader.index_view();
    let num_clusters = usize::try_from(u30_view.header().num_clusters).unwrap_or(0);
    if num_clusters > 0 {
        let stride = choose_coprime_stride(num_clusters);
        let mut cursor = 0usize;
        let max_probes = (total_budget.saturating_mul(512)).min(num_clusters);

        for _ in 0..max_probes {
            if viral_out.len() >= viral_quota
                && long_out.len() >= long_quota
                && other_out.len() >= other_quota
            {
                break;
            }
            let raw_cid = u32::try_from(cursor).unwrap_or(0);
            cursor = (cursor + stride) % num_clusters;
            let want_buckets = [
                viral_out.len() < viral_quota,
                long_out.len() < long_quota,
                other_out.len() < other_quota,
            ];
            let require_disorder = other_out.len() < (other_quota * 3) / 4;
            if let Some((bucket, cand)) =
                try_admit_msa_only_cluster(raw_cid, inp, dedup, want_buckets, require_disorder)
            {
                match bucket {
                    0 => viral_out.push(cand),
                    1 => long_out.push(cand),
                    _ => other_out.push(cand),
                }
            }
        }
    }

    let n_viral = viral_out.len();
    let n_long = long_out.len();
    let n_other = other_out.len();
    let mut combined = Vec::with_capacity(n_viral + n_long + n_other);
    combined.extend(viral_out);
    combined.extend(long_out);
    combined.extend(other_out);
    (combined, n_viral, n_long, n_other)
}

fn try_admit_msa_only_cluster(
    raw_cid: u32,
    inp: &PhaseASelectInputs<'_>,
    dedup: &mut ClusterDedupSets,
    want_buckets: [bool; 3],
    require_disorder: bool,
) -> Option<(u8, SelectedClusterCandidate)> {
    if dedup.u30_cids.contains(&raw_cid) {
        return None;
    }
    let cid = ClusterId::new(raw_cid)?;
    let meta = inp.u30_reader.index_view().cluster_meta(cid)?;
    let budgets = inp.budgets;
    if meta.member_count < 4
        || meta.centroid_len < budgets.min_seq_len
        || meta.centroid_len > budgets.max_seq_len
    {
        return None;
    }
    let cent_sid = SeqId::new(meta.first_seq_id)?;
    let tax_id = inp
        .u30_reader
        .metadata()
        .seq_tax_id(cent_sid)
        .map_or(0, TaxId::get);
    let is_viral = TaxId::new(tax_id)
        .and_then(|t| inp.tax_view.superkingdom_tax_id(t))
        .is_some_and(|sk| sk.get() == NCBI_VIRUSES);
    let is_long = meta.centroid_len >= 600;

    let bucket = if is_viral && want_buckets[0] {
        0u8
    } else if is_long && want_buckets[1] {
        1u8
    } else if want_buckets[2] {
        2u8
    } else {
        return None;
    };

    let seq = inp.u30_reader.decode_sequence(cent_sid).ok()?;
    if seq.len() < usize::from(budgets.min_seq_len)
        || seq.len() > usize::from(budgets.max_seq_len)
        || !seq.iter().any(|r| r.as_usize() < 20)
    {
        return None;
    }
    if bucket == 2 && require_disorder && !is_disorder_enriched(&seq) {
        return None;
    }

    let seq_hash64 = SeqHash64::compute(&seq).get();
    if dedup.seq_hashes.contains(&seq_hash64) {
        return None;
    }
    let acc = inp.u30_reader.metadata().get_accession(cent_sid).ok()?;
    let stem = normalize_uniprot_ac_for_exclusion(&acc);
    let sprot_hit = stem.as_deref().and_then(|st| {
        let sid = inp
            .sprot_reader
            .metadata()
            .lookup_accession(st)
            .or_else(|| {
                NonZeroU32::new(1).and_then(|lim| {
                    inp.sprot_reader
                        .metadata()
                        .lookup_accession_stem_fast(st, lim)
                        .into_iter()
                        .next()
                        .map(|(s, _)| s)
                })
            })?;
        let cid = inp.sprot_reader.index_view().cluster_id_for_seq(sid)?.get();
        Some((sid, cid))
    });
    if sprot_hit.is_some_and(|(_, sc)| dedup.sprot_cids.contains(&sc)) {
        return None;
    }

    dedup.u30_cids.insert(raw_cid);
    if let Some((_, sc)) = sprot_hit {
        dedup.sprot_cids.insert(sc);
    }
    dedup.seq_hashes.insert(seq_hash64);

    let coarse_tax = resolve_coarse_tax(inp.tax_view, tax_id);
    Some((
        bucket,
        SelectedClusterCandidate {
            accession: acc,
            uniprot_stem: stem,
            stratum: VepCorpusStratum::MsaOnly,
            cluster_key: CanonicalClusterKey::UniRef30(raw_cid),
            seq_hash64,
            seq_len: u16::try_from(seq.len()).unwrap_or(budgets.max_seq_len),
            tax_id,
            coarse_tax,
            anchor_cid: None,
            secondary_cids: Vec::new(),
            u30_seq_id: Some(cent_sid),
            u30_cid: Some(raw_cid),
            sprot_seq_id: sprot_hit.map(|(s, _)| s),
            sprot_cid: sprot_hit.map(|(_, c)| c),
            pfam_fam_id: 0,
            pfam_clan_id: 0,
            pfam_cid: None,
            cath_h_key: 0,
            sprot_sites: None,
        },
    ))
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn choose_coprime_stride(n: usize) -> usize {
    if n <= 3 {
        return 1;
    }
    let mut s = (n / 37).max(1) | 1;
    while gcd_usize(s, n) != 1 {
        s += 2;
    }
    s
}

/// Disorder-promoting residue enrichment heuristic (TOP-IDP / Campen et al. 2008: P, E, S, Q, K, A, G).
fn is_disorder_enriched(seq: &[Residue]) -> bool {
    if seq.is_empty() {
        return false;
    }
    let dp = seq
        .iter()
        .filter(|&&r| {
            matches!(
                r,
                Residue::P
                    | Residue::E
                    | Residue::S
                    | Residue::Q
                    | Residue::K
                    | Residue::G
                    | Residue::D
            )
        })
        .count();
    dp.saturating_mul(100) >= seq.len().saturating_mul(44)
}

pub(crate) fn resolve_p3d_uniprot_stem(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    is_afdb: bool,
) -> Option<String> {
    if is_afdb {
        let sid = SeqId::new(cid.get())?;
        let prim = p3d_reader.metadata().get_accession(sid).ok()?;
        return normalize_uniprot_ac_for_exclusion(&prim);
    }
    if let Some(sec) = p3d_reader.secondary_accession(cid)
        && let Some(norm) = normalize_uniprot_ac_for_exclusion(sec)
    {
        return Some(norm);
    }
    for seg in p3d_reader.chain_ref_segments(cid) {
        if let Some(norm) = normalize_uniprot_ac_for_exclusion(seg.ref_accession_str()) {
            return Some(norm);
        }
    }
    None
}

fn resolve_candidate_tax_id(
    p3d_tid: Option<TaxId>,
    sprot_sid: Option<SeqId>,
    u30_sid: Option<SeqId>,
    sprot_reader: &VaultReader<LocalMmapStorage>,
    u30_reader: &VaultReader<LocalMmapStorage>,
) -> u32 {
    p3d_tid
        .or_else(|| sprot_sid.and_then(|s| sprot_reader.metadata().seq_tax_id(s)))
        .or_else(|| u30_sid.and_then(|s| u30_reader.metadata().seq_tax_id(s)))
        .map_or(0, TaxId::get)
}

fn resolve_coarse_tax(tax_view: &TaxPvtaxView, tax_id: u32) -> CoarseTaxonomy {
    let sk = TaxId::new(tax_id)
        .and_then(|t| tax_view.superkingdom_tax_id(t))
        .map(TaxId::get);
    CoarseTaxonomy::from_superkingdom_id(sk)
}

/// Parses `CATH v4.3.0` domain specs (`cath-domain-list-v4_3_0.txt` +
/// `cath-domain-boundaries-seqreschopping-v4_3_0.txt`) and attaches each PDB100 chain's single
/// longest-coverage `C.A.T.H` superfamily key (`INV-VEP-TRANSITIVE-CV-1`).
fn enrich_cath_superfamilies(
    cath_dir: &Path,
    selected: &mut [SelectedClusterCandidate],
) -> Result<usize> {
    let list_path = cath_dir.join("cath-domain-list-v4_3_0.txt");
    let chop_path = cath_dir.join("cath-domain-boundaries-seqreschopping-v4_3_0.txt");
    let specs = parse_cath_domain_specs(&list_path, &chop_path).with_context(|| {
        format!(
            "Failed to parse CATH v4.3.0 tables in {}",
            cath_dir.display()
        )
    })?;

    // Map `(pdb4_upper, chain_char)` -> `(best_domain_len, cath_h_key)`.
    let mut best_by_chain: HashMap<([u8; 4], u8), (u32, u64)> = HashMap::new();
    for spec in &specs {
        let mut pdb4 = spec.pdb4_lower;
        for b in &mut pdb4 {
            *b = b.to_ascii_uppercase();
        }
        let chain_byte = spec.chain_byte;
        let h_key = pack_cath_h_key(
            u16::from(spec.h_key.class),
            spec.h_key.arch,
            spec.h_key.topo,
            spec.h_key.homol,
        );
        let dom_len = u32::from(
            spec.seqres_end1
                .saturating_sub(spec.seqres_start1)
                .saturating_add(1),
        );
        best_by_chain
            .entry((pdb4, chain_byte))
            .and_modify(|cur| {
                if dom_len > cur.0 || (dom_len == cur.0 && h_key < cur.1) {
                    *cur = (dom_len, h_key);
                }
            })
            .or_insert((dom_len, h_key));
    }

    let mut annotated = 0usize;
    for cand in selected.iter_mut() {
        if cand.stratum != VepCorpusStratum::Pdb100 {
            continue;
        }
        let Some(mut pdb4) = extract_pdb4_from_p3d_acc(&cand.accession) else {
            continue;
        };
        for b in &mut pdb4 {
            *b = b.to_ascii_uppercase();
        }
        // Extract exact 1-byte chain identifier after `_` (e.g. `1abc_A` -> `b'A'`).
        // Reject multi-character mmCIF chain IDs (e.g. `6ABC_AA`) to match `cath.rs:553`.
        let Some(chain_byte) = cand
            .accession
            .split('_')
            .nth(1)
            .filter(|s| s.len() == 1)
            .and_then(|s| s.as_bytes().first().copied())
        else {
            continue;
        };
        if let Some(&(_, h_key)) = best_by_chain.get(&(pdb4, chain_byte)) {
            cand.cath_h_key = h_key;
            annotated += 1;
        }
    }
    Ok(annotated)
}

/// Parses 5-column `Pfam-A.clans.tsv.gz` (`PFxxxxx`, `CLxxxx`, `clan_name`, `fam_name`, `desc`)
/// into `pfam_fam_id -> pfam_clan_id` (`0` when un-clanned, `~67.3%` of Pfam-A).
pub fn parse_pfam_clans_tsv_gz(path: &Path) -> Result<HashMap<u32, u32>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open Pfam-A clans TSV {}", path.display()))?;
    let reader = BufReader::new(MultiGzDecoder::new(file));
    let mut map = HashMap::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| {
            format!(
                "I/O error reading Pfam-A clans TSV {} at line {}",
                path.display(),
                line_no + 1
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let Some(pf_str) = cols.next() else {
            continue;
        };
        let Some(fam_id) = parse_pfam_fam_id(pf_str) else {
            continue;
        };
        let clan_id = cols.next().and_then(parse_pfam_clan_id).unwrap_or(0);
        map.insert(fam_id, clan_id);
    }
    if map.is_empty() {
        bail!(
            "Pfam-A clans TSV {} contained 0 valid PFxxxxx entries",
            path.display()
        );
    }
    Ok(map)
}

/// 1:N protein-to-Pfam domain join enumerating ALL Pfam domains per candidate via:
/// 1. Single streaming pass over `pfam_a.p3djoin`'s `1:N` `seq_to_chain` table for 3D chains.
/// 2. Zero-copy `pfam_a.pvault` + `pfam_a.pdom` (`DomainSidecarView::protein_loci`) probe for
///    MSA-only or unjoined candidates.
///
/// Picks the single dominant (longest-coverage, tie-broken by lowest `pfam_fam_id`) family/clan.
fn enrich_pfam_1_to_n(
    pfam_vault_path: &Path,
    pfam_reader: &VaultReader<LocalMmapStorage>,
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    pfam_pdom_path: Option<&Path>,
    fam_to_clan: &HashMap<u32, u32>,
    selected: &mut [SelectedClusterCandidate],
) -> Result<()> {
    let cid_to_fam = build_pfam_cluster_to_fam_lut(pfam_reader);
    let mut best_dom: Vec<(u16, u32, Option<u32>)> = vec![(0, 0, None); selected.len()];

    if let Some(pfam_join) = load_optional_p3djoin(pfam_vault_path, pfam_reader, p3d_reader) {
        scan_pfam_p3djoin_1_to_n(
            &pfam_join,
            pfam_reader,
            &cid_to_fam,
            selected,
            &mut best_dom,
        );
    }

    let pdom_view: Option<DomainSidecarView<'_>> = pfam_reader.domain_sidecar();
    if let Some(pdom_path) = pfam_pdom_path {
        if !pdom_path.exists() {
            bail!(
                "Supplied --pfam-pdom path does not exist: {}",
                pdom_path.display()
            );
        }
        let expected_companion = dom_sidecar_companion_path(pfam_vault_path);
        let supplied_canon = std::fs::canonicalize(pdom_path).with_context(|| {
            format!(
                "Failed to canonicalize --pfam-pdom path {}",
                pdom_path.display()
            )
        })?;
        let expected_canon = std::fs::canonicalize(&expected_companion).with_context(|| {
            format!(
                "Companion .pdom path {} for {} does not exist",
                expected_companion.display(),
                pfam_vault_path.display()
            )
        })?;
        if supplied_canon != expected_canon {
            bail!(
                "Supplied --pfam-pdom {} does not match validated companion sidecar {} for {}",
                pdom_path.display(),
                expected_companion.display(),
                pfam_vault_path.display()
            );
        }
        if pdom_view.is_none() {
            bail!(
                "Supplied --pfam-pdom {} could not be validated as companion sidecar for {}",
                pdom_path.display(),
                pfam_vault_path.display()
            );
        }
    }

    probe_pfam_pdom_fallback(
        pfam_reader,
        pdom_view.as_ref(),
        &cid_to_fam,
        selected,
        &mut best_dom,
    );

    for (idx, cand) in selected.iter_mut().enumerate() {
        let (_, fam, cid_opt) = best_dom[idx];
        if fam != 0 {
            cand.pfam_fam_id = fam;
            cand.pfam_clan_id = fam_to_clan.get(&fam).copied().unwrap_or(0);
            cand.pfam_cid = cid_opt;
        }
    }
    Ok(())
}

pub(crate) fn build_pfam_cluster_to_fam_lut(
    pfam_reader: &VaultReader<LocalMmapStorage>,
) -> Vec<u32> {
    let pfam_view = pfam_reader.index_view();
    let num_pfam_clusters = usize::try_from(pfam_view.header().num_clusters).unwrap_or(0);
    let mut cid_to_fam = vec![0u32; num_pfam_clusters];
    for (c_idx, slot) in cid_to_fam.iter_mut().enumerate() {
        let Ok(raw_cid) = u32::try_from(c_idx) else {
            continue;
        };
        let Some(cid) = ClusterId::new(raw_cid) else {
            continue;
        };
        if let Some((_, fam_name)) = pfam_reader.family_for_cluster(cid)
            && let Some(fam) = extract_pfam_fam_from_vault_acc(fam_name.as_ref())
        {
            *slot = fam;
            continue;
        }
        let Some(meta) = pfam_view.cluster_meta(cid) else {
            continue;
        };
        if let Some(sid) = SeqId::new(meta.first_seq_id)
            && let Ok(acc) = pfam_reader.metadata().get_accession(sid)
            && let Some(fam) = extract_pfam_fam_from_vault_acc(&acc)
        {
            *slot = fam;
        }
    }
    cid_to_fam
}

fn scan_pfam_p3djoin_1_to_n(
    pfam_join: &P3dJoinIndex,
    pfam_reader: &VaultReader<LocalMmapStorage>,
    cid_to_fam: &[u32],
    selected: &[SelectedClusterCandidate],
    best_dom: &mut [(u16, u32, Option<u32>)],
) {
    let mut cid_to_cand: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, cand) in selected.iter().enumerate() {
        if let Some(cid) = cand.anchor_cid {
            cid_to_cand.entry(cid.get()).or_default().push(idx);
        }
    }
    if cid_to_cand.is_empty() {
        return;
    }
    let pfam_view = pfam_reader.index_view();
    let mut observe_entry = |e: P3dJoinEntry| {
        let Some(cand_indices) = cid_to_cand.get(&e.chain_id.get()) else {
            return;
        };
        let Some(seq_id) = SeqId::new(e.pvault_seq_id) else {
            return;
        };
        let Some(pfam_cid) = pfam_view.cluster_id_for_seq(seq_id) else {
            return;
        };
        let fam = cid_to_fam
            .get(pfam_cid.get() as usize)
            .copied()
            .unwrap_or(0);
        if fam == 0 {
            return;
        }
        let span_len = e.chain_atom_len;
        for &idx in cand_indices {
            let cur = &mut best_dom[idx];
            if span_len > cur.0 || (span_len == cur.0 && (cur.1 == 0 || fam < cur.1)) {
                *cur = (span_len, fam, Some(pfam_cid.get()));
            }
        }
    };
    match pfam_join.seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(slice) => {
            for &e in slice {
                observe_entry(e);
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for &ch in chunks {
                if let Some(e) = P3dJoinEntry::from_le_bytes(ch) {
                    observe_entry(e);
                }
            }
        }
    }
}

fn probe_pfam_pdom_fallback(
    pfam_reader: &VaultReader<LocalMmapStorage>,
    pdom_view: Option<&DomainSidecarView<'_>>,
    cid_to_fam: &[u32],
    selected: &[SelectedClusterCandidate],
    best_dom: &mut [(u16, u32, Option<u32>)],
) {
    let pfam_view = pfam_reader.index_view();
    let Some(stem_limit) = NonZeroU32::new(8) else {
        return;
    };
    for (idx, cand) in selected.iter().enumerate() {
        if best_dom[idx].1 != 0 {
            continue;
        }
        let Some(ref stem) = cand.uniprot_stem else {
            continue;
        };
        let mut seed_sids: Vec<SeqId> = Vec::new();
        if let Some(exact) = pfam_reader.metadata().lookup_accession(stem) {
            seed_sids.push(exact);
        } else {
            for (sid, _) in pfam_reader
                .metadata()
                .lookup_accession_stem_fast(stem, stem_limit)
            {
                seed_sids.push(sid);
            }
        }
        if seed_sids.is_empty() {
            continue;
        }
        let mut found_via_pdom = false;
        if let Some(dv) = pdom_view {
            for &seed_sid in &seed_sids {
                let Some(prot_id) = dv.protein_id_for_seq(seed_sid) else {
                    continue;
                };
                for locus in dv.protein_loci(prot_id) {
                    let rep_cid = SeqId::new(locus.rep_seq_id)
                        .and_then(|sid| pfam_view.cluster_id_for_seq(sid))
                        .map(ClusterId::get);
                    let fam = FamilyId::new(locus.family_id)
                        .and_then(|fid| pfam_reader.metadata().family_name(fid))
                        .and_then(extract_pfam_fam_from_vault_acc)
                        .or_else(|| rep_cid.and_then(|rc| cid_to_fam.get(rc as usize).copied()))
                        .unwrap_or(0);
                    if fam == 0 {
                        continue;
                    }
                    let span_len = locus
                        .canonical_end_1based
                        .saturating_sub(locus.canonical_start_1based)
                        .saturating_add(1);
                    let cur = &mut best_dom[idx];
                    if span_len > cur.0 || (span_len == cur.0 && (cur.1 == 0 || fam < cur.1)) {
                        *cur = (span_len, fam, rep_cid);
                    }
                    found_via_pdom = true;
                }
                if found_via_pdom {
                    break;
                }
            }
        }
        if !found_via_pdom {
            for &seed_sid in &seed_sids {
                let Some(pfam_cid) = pfam_view.cluster_id_for_seq(seed_sid) else {
                    continue;
                };
                let fam = cid_to_fam
                    .get(pfam_cid.get() as usize)
                    .copied()
                    .unwrap_or(0);
                if fam != 0 {
                    let cur = &mut best_dom[idx];
                    if cand.seq_len > cur.0
                        || (cand.seq_len == cur.0 && (cur.1 == 0 || fam < cur.1))
                    {
                        *cur = (cand.seq_len, fam, Some(pfam_cid.get()));
                    }
                }
            }
        }
    }
}

pub(crate) fn extract_pfam_fam_from_vault_acc(acc: &str) -> Option<u32> {
    if let Some(id) = parse_pfam_fam_id(acc) {
        return Some(id);
    }
    for tok in acc.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        if let Some(id) = parse_pfam_fam_id(tok) {
            return Some(id);
        }
    }
    None
}

/// Single streaming pass over `uniprot_sprot.dat.gz` filtered strictly to admitted `UniProt` stems,
/// extracting `FT ACT_SITE` and `FT BINDING` 0-based positions and optional backup `DR Pfam` IDs.
fn enrich_sprot_active_and_binding_sites(
    sprot_dat_gz: &Path,
    fam_to_clan: &HashMap<u32, u32>,
    selected: &mut [SelectedClusterCandidate],
) -> Result<usize> {
    let mut stem_to_indices: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, cand) in selected.iter().enumerate() {
        if let Some(ref stem) = cand.uniprot_stem {
            stem_to_indices.entry(stem.clone()).or_default().push(idx);
        }
    }
    if stem_to_indices.is_empty() {
        return Ok(0);
    }

    let file = File::open(sprot_dat_gz).with_context(|| {
        format!(
            "Failed to open Swiss-Prot dat.gz {}",
            sprot_dat_gz.display()
        )
    })?;
    let mut reader = BufReader::with_capacity(256 * 1024, MultiGzDecoder::new(file));
    let mut line = String::with_capacity(256);

    let mut acc = SprotEntryAcc::default();
    let mut annotated = 0usize;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).with_context(|| {
            format!("I/O error streaming Swiss-Prot {}", sprot_dat_gz.display())
        })?;
        if n == 0 {
            break;
        }
        if line.starts_with("//") {
            annotated += acc.flush_into(selected, fam_to_clan);
            acc.clear();
            continue;
        }
        if let Some(ac_rest) = line.strip_prefix("AC   ") {
            for tok in ac_rest.split(';') {
                if let Some(indices) = stem_to_indices.get(tok.trim()) {
                    for &idx in indices {
                        if !acc.matched_indices.contains(&idx) {
                            acc.matched_indices.push(idx);
                        }
                    }
                }
            }
            continue;
        }
        if acc.matched_indices.is_empty() {
            continue;
        }
        acc.observe_feature_line(&line);
    }
    Ok(annotated)
}

#[derive(Default)]
struct SprotEntryAcc {
    matched_indices: Vec<usize>,
    act_sites: Vec<u16>,
    bind_sites: Vec<u16>,
    disulfid_sites: Vec<u16>,
    ptm_sites: Vec<u16>,
    nucleic_bind_sites: Vec<u16>,
    dr_pfam_first: u32,
    canonical_len: u16,
}

impl SprotEntryAcc {
    fn clear(&mut self) {
        self.matched_indices.clear();
        self.act_sites.clear();
        self.bind_sites.clear();
        self.disulfid_sites.clear();
        self.ptm_sites.clear();
        self.nucleic_bind_sites.clear();
        self.dr_pfam_first = 0;
        self.canonical_len = 0;
    }

    fn observe_feature_line(&mut self, line: &str) {
        if let Some(rest) = line.strip_prefix("FT   ACT_SITE") {
            parse_sprot_ft_positions(rest, 64, &mut self.act_sites);
        } else if let Some(rest) = line.strip_prefix("FT   BINDING") {
            parse_sprot_ft_positions(rest, 64, &mut self.bind_sites);
        } else if let Some(rest) = line.strip_prefix("FT   DISULFID") {
            parse_sprot_disulfid_endpoints(rest, &mut self.disulfid_sites);
        } else if let Some(rest) = line
            .strip_prefix("FT   CARBOHYD")
            .or_else(|| line.strip_prefix("FT   MOD_RES"))
            .or_else(|| line.strip_prefix("FT   LIPID"))
        {
            parse_sprot_ft_positions(rest, 16, &mut self.ptm_sites);
        } else if let Some(rest) = line
            .strip_prefix("FT   DNA_BIND")
            .or_else(|| line.strip_prefix("FT   ZN_FING"))
            .or_else(|| line.strip_prefix("FT   NP_BIND"))
        {
            parse_sprot_ft_positions(rest, 256, &mut self.nucleic_bind_sites);
        } else if self.dr_pfam_first == 0
            && let Some(rest) = line.strip_prefix("DR   Pfam;")
            && let Some(pf_tok) = rest.split(';').next()
            && let Some(fam_id) = parse_pfam_fam_id(pf_tok)
        {
            self.dr_pfam_first = fam_id;
        } else if let Some(rest) = line.strip_prefix("SQ   SEQUENCE")
            && let Some(len_tok) = rest.split_whitespace().next()
            && let Ok(parsed) = len_tok.parse::<u16>()
        {
            self.canonical_len = parsed;
        }
    }

    fn flush_into(
        &mut self,
        selected: &mut [SelectedClusterCandidate],
        fam_to_clan: &HashMap<u32, u32>,
    ) -> usize {
        if self.matched_indices.is_empty() {
            return 0;
        }
        for v in [
            &mut self.act_sites,
            &mut self.bind_sites,
            &mut self.disulfid_sites,
            &mut self.ptm_sites,
            &mut self.nucleic_bind_sites,
        ] {
            v.sort_unstable();
            v.dedup();
        }
        let mut newly_annotated = 0usize;
        for &idx in &self.matched_indices {
            let cand = &mut selected[idx];
            if cand.sprot_sites.is_none() {
                cand.sprot_sites = Some(SwissProtSiteMask {
                    canonical_len: self.canonical_len,
                    act_site_pos0: self.act_sites.clone(),
                    binding_pos0: self.bind_sites.clone(),
                    disulfid_pos0: self.disulfid_sites.clone(),
                    ptm_pos0: self.ptm_sites.clone(),
                    nucleic_bind_pos0: self.nucleic_bind_sites.clone(),
                });
                newly_annotated += 1;
            }
            if cand.pfam_fam_id == 0 && self.dr_pfam_first != 0 {
                cand.pfam_fam_id = self.dr_pfam_first;
                cand.pfam_clan_id = fam_to_clan.get(&self.dr_pfam_first).copied().unwrap_or(0);
            }
        }
        newly_annotated
    }
}

fn parse_sprot_ft_positions(rest: &str, max_span: u16, out: &mut Vec<u16>) {
    let loc = rest.trim();
    if loc.is_empty() {
        return;
    }
    // Handles single residue `123`, range `123..126`, ignoring uncertain `<` / `>` / `?` markers.
    if let Some((a, b)) = loc.split_once("..") {
        if let (Ok(s1), Ok(e1)) = (a.trim().parse::<u16>(), b.trim().parse::<u16>())
            && s1 >= 1
            && e1 >= s1
            && e1.saturating_sub(s1) <= max_span
        {
            for p1 in s1..=e1 {
                out.push(p1 - 1);
            }
        }
    } else if let Ok(p1) = loc.parse::<u16>()
        && p1 >= 1
    {
        out.push(p1 - 1);
    }
}

/// Parses Swiss-Prot `FT DISULFID` records: for an intramolecular bond `s1..e1`, ONLY the two
/// bonded endpoint Cys residues (`s1 - 1`, `e1 - 1`) are marked (never intervening loop residues);
/// single-position interchain disulfides (`p1`) mark `p1 - 1`.
fn parse_sprot_disulfid_endpoints(rest: &str, out: &mut Vec<u16>) {
    let loc = rest.trim();
    if loc.is_empty() {
        return;
    }
    if let Some((a, b)) = loc.split_once("..") {
        if let (Ok(s1), Ok(e1)) = (a.trim().parse::<u16>(), b.trim().parse::<u16>())
            && s1 >= 1
            && e1 >= s1
        {
            out.push(s1 - 1);
            if e1 != s1 {
                out.push(e1 - 1);
            }
        }
    } else if let Ok(p1) = loc.parse::<u16>()
        && p1 >= 1
    {
        out.push(p1 - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn parse_pfam_clans_5col_handles_clanned_and_unclanned() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("Pfam-A.clans.tsv.gz");
        {
            let f = File::create(&p)?;
            let mut enc = GzEncoder::new(f, Compression::default());
            writeln!(
                enc,
                "PF00001\tCL0192\tGPCR_A\t7tm_1\t7 transmembrane receptor"
            )?;
            writeln!(enc, "PF00002\t\t\t7tm_2\tUnclanned family")?;
            writeln!(enc, "PF00071\tCL0023\tP-loop_NTPase\tRas\tRas family")?;
            enc.finish()?;
        }
        let map = parse_pfam_clans_tsv_gz(&p)?;
        assert_eq!(map.get(&1), Some(&192));
        assert_eq!(map.get(&2), Some(&0));
        assert_eq!(map.get(&71), Some(&23));
        Ok(())
    }

    #[test]
    fn parse_sprot_ft_positions_handles_single_ranges_and_disulfid_endpoints() {
        let mut pos = Vec::new();
        parse_sprot_ft_positions("  42\n", 64, &mut pos);
        parse_sprot_ft_positions("100..103\n", 64, &mut pos);
        parse_sprot_ft_positions("<10..20\n", 64, &mut pos);
        assert_eq!(pos, vec![41, 99, 100, 101, 102]);

        let mut dis = Vec::new();
        parse_sprot_disulfid_endpoints("  41..77\n", &mut dis);
        parse_sprot_disulfid_endpoints("  95\n", &mut dis);
        parse_sprot_disulfid_endpoints("<5..20\n", &mut dis);
        // Only the bonded endpoints 41 & 77 (0-based 40 & 76) and interchain 95 (94) are marked.
        assert_eq!(dis, vec![40, 76, 94]);
    }
}
