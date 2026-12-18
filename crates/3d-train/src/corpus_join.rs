//! Cross-Vault Pfam Domain Joining, Stratified Homology Pair Sampling, and `TM-align`-Style 3D
//! Correspondence Refinement (`pvault_storage::p3d::train_3di::corpus_join`).

use super::cath::{
    ChainExclusionReason, SeqHomologyScreenScratch, TrainingExclusionSet, ZeroLeakageStats,
    positive_pfam_probe_stems,
};
use super::{
    CandidateDomainPair, DOMAIN_PAIR_CHUNK_SIZE, DomainPairOrigin, HomologousDescriptorPair,
    JoinedDomainSlice, JoinedPfamDomainRef, MAX_ALIGNED_CA_DIST_SQ, MAX_TRAINING_PAIRS,
    MIN_DOMAIN_PAIR_TM_SCORE,
};
use flate2::read::GzDecoder;
use pvault_3d::metrics::compute_kabsch_tm_score_normalized;
use pvault_3d::nerf::{BackboneResidueAtoms, dist_sq};
use pvault_3d::state3di::extract_3di_descriptors_with_gaps;
use pvault_3d::state3di_weights::{DEFAULT_3DI_VQVAE_WEIGHTS, NUM_3DI_FEATURES};
use pvault_core::types::{
    ByteExtent, P3dChainId, PolymerGapRun, SeqHash64, SoaStructure3dView, StructureSource,
};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::SortedStemJoinCursor;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::{P3dCanonicalSpan, P3dPinnedIndexView};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const DOMAIN_SCAN_LIMIT: NonZeroU32 = match NonZeroU32::new(256) {
    Some(n) => n,
    None => unreachable!(),
};
const PRIMARY_BUCKETS_PER_TASK: usize = 64;
const SECONDARY_ORDER_PER_TASK: usize = 8192;

#[derive(Copy, Clone)]
struct ChainJoinProbe<'a> {
    vault_idx: u8,
    probe: &'a str,
    p3d_cid: P3dChainId,
    span_start: u16,
    span_len: u16,
}

#[inline]
fn passes_train_3di_quality_gate(soa: &SoaStructure3dView<'_>, idx: usize, min_plddt: u8) -> bool {
    let src = soa.source(idx).unwrap_or(StructureSource::AfdbSwissProt);
    if src.is_experimental() {
        let res_h = soa.resolution_hundredths_at(idx);
        res_h == 0 || res_h <= 350
    } else {
        min_plddt == 0
            || soa
                .predicted_mean_plddt_at(idx)
                .is_some_and(|p| p >= min_plddt)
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

fn collect_stem_matches_for_chain(
    cursor: &mut SortedStemJoinCursor<'_>,
    p3d_view: &P3dPinnedIndexView<'_>,
    v_view: &PinnedIndexView<'_>,
    query: ChainJoinProbe<'_>,
    out: &mut Vec<JoinedPfamDomainRef>,
) {
    cursor.scan_stem_matches(query.probe, DOMAIN_SCAN_LIMIT, |stem_entry| {
        let seq_id = stem_entry.seq_id;
        let Some(seq_entry) = v_view.seq_entry(seq_id) else {
            return;
        };
        if seq_entry.seq_len < 35 || seq_entry.seq_len > query.span_len {
            return;
        }
        let pa = stem_entry.to_domain_query();
        if pa.stem_without_range != query.probe && pa.bare_accession != query.probe {
            return;
        }
        let Some(chain_span) = P3dCanonicalSpan::from_raw(query.span_start, query.span_len) else {
            return;
        };
        let (dom_start0, dom_len) = if let Some((s1, e1)) = pa.domain_range_1based {
            let gap_runs = p3d_view
                .soa_3d()
                .chain_gap_runs(query.p3d_cid.get() as usize);
            let Some(local_range) =
                chain_span.translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
            else {
                return;
            };
            if local_range.len() != usize::from(seq_entry.seq_len) {
                return;
            }
            let Ok(local_s0) = u16::try_from(local_range.start) else {
                return;
            };
            (local_s0, seq_entry.seq_len)
        } else {
            if query.span_start != 0 || seq_entry.seq_len != query.span_len {
                return;
            }
            (0, seq_entry.seq_len)
        };
        let Some(cluster_id) = v_view.cluster_id_for_seq(seq_id) else {
            return;
        };
        out.push(JoinedPfamDomainRef {
            vault_idx: query.vault_idx,
            is_centroid: seq_entry.local_delta_len == 0,
            pct_id_to_centroid: seq_entry.pct_id_to_centroid,
            cov_to_centroid: seq_entry.cov_to_centroid,
            cluster_id,
            seq_id,
            p3d_chain_id: query.p3d_cid,
            dom_start0,
            dom_len,
            priority_key: p3d_view.chain_priority_key(query.p3d_cid, Some(dom_len)),
        });
    });
}

struct AtomicExclusionCounters {
    pdb: AtomicUsize,
    uniprot: AtomicUsize,
    seq_hash: AtomicUsize,
    cath_val: AtomicUsize,
    cath_test: AtomicUsize,
}

impl AtomicExclusionCounters {
    const fn new() -> Self {
        Self {
            pdb: AtomicUsize::new(0),
            uniprot: AtomicUsize::new(0),
            seq_hash: AtomicUsize::new(0),
            cath_val: AtomicUsize::new(0),
            cath_test: AtomicUsize::new(0),
        }
    }

    fn record(&self, reason: ChainExclusionReason) {
        match reason {
            ChainExclusionReason::ExcludedPdb4 => {
                self.pdb.fetch_add(1, Ordering::Relaxed);
            }
            ChainExclusionReason::ExcludedUniProtAc => {
                self.uniprot.fetch_add(1, Ordering::Relaxed);
            }
            ChainExclusionReason::ExcludedSeqHash => {
                self.seq_hash.fetch_add(1, Ordering::Relaxed);
            }
            ChainExclusionReason::HeldOutCathValChain => {
                self.cath_val.fetch_add(1, Ordering::Relaxed);
            }
            ChainExclusionReason::HeldOutCathTestChain => {
                self.cath_test.fetch_add(1, Ordering::Relaxed);
            }
            ChainExclusionReason::ExcludedPfamFamilyOrClan
            | ChainExclusionReason::ExcludedSeqHomology30Pct => {}
        }
    }

    fn merge_into(&self, stats: &mut ZeroLeakageStats) {
        stats.excluded_p3d_chains_by_pdb += self.pdb.load(Ordering::Relaxed);
        stats.excluded_p3d_chains_by_uniprot += self.uniprot.load(Ordering::Relaxed);
        stats.excluded_p3d_chains_by_seq_hash += self.seq_hash.load(Ordering::Relaxed);
        stats.excluded_cath_val_chains += self.cath_val.load(Ordering::Relaxed);
        stats.excluded_cath_test_chains += self.cath_test.load(Ordering::Relaxed);
    }
}

struct VaultJoinScanCtx<'a> {
    p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    vault: &'a VaultReader<LocalMmapStorage>,
    vault_idx: u8,
    min_plddt: u8,
    exclusions: &'a TrainingExclusionSet,
    counters: &'a AtomicExclusionCounters,
}

fn scan_vault_primary_joins(ctx: &VaultJoinScanCtx<'_>) -> Vec<JoinedPfamDomainRef> {
    let p3d_view = ctx.p3d.index_view();
    let p3d_meta = ctx.p3d.metadata();
    let chains = p3d_view.chains();
    let soa = p3d_view.soa_3d();
    let v_view = ctx.vault.index_view();
    let v_meta = ctx.vault.metadata();
    let p3d_buckets = p3d_meta.bucket_count();
    let primary_tasks = p3d_buckets.div_ceil(PRIMARY_BUCKETS_PER_TASK);

    (0..primary_tasks)
        .into_par_iter()
        .flat_map_iter(|task_idx| {
            let b_start = task_idx * PRIMARY_BUCKETS_PER_TASK;
            let b_end = (b_start + PRIMARY_BUCKETS_PER_TASK).min(p3d_buckets);
            let mut cursor = SortedStemJoinCursor::new(v_meta);
            let mut local = Vec::new();

            for b_idx in b_start..b_end {
                p3d_meta.for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                    let idx = p3d_seq_id.get() as usize;
                    if idx >= chains.len()
                        || acc.is_empty()
                        || !passes_train_3di_quality_gate(&soa, idx, ctx.min_plddt)
                    {
                        return;
                    }
                    let entry = &chains[idx];
                    let Some(p3d_cid) = P3dChainId::new(p3d_seq_id.get()) else {
                        return;
                    };
                    let src = soa.source(idx).unwrap_or(StructureSource::AfdbSwissProt);
                    let sec = ctx.p3d.secondary_accession(p3d_cid);
                    if let Some(reason) =
                        ctx.exclusions
                            .check_chain(p3d_cid, src, acc, sec, entry.seq_hash())
                    {
                        ctx.counters.record(reason);
                        return;
                    }
                    let (probe_main, probe_entry) = positive_pfam_probe_stems(acc);
                    for probe in [Some(probe_main), probe_entry].into_iter().flatten() {
                        if !probe.is_empty() {
                            collect_stem_matches_for_chain(
                                &mut cursor,
                                &p3d_view,
                                &v_view,
                                ChainJoinProbe {
                                    vault_idx: ctx.vault_idx,
                                    probe,
                                    p3d_cid,
                                    span_start: entry.span_start,
                                    span_len: entry.span_len,
                                },
                                &mut local,
                            );
                        }
                    }
                });
            }
            local
        })
        .collect()
}

fn scan_vault_secondary_joins(ctx: &VaultJoinScanCtx<'_>) -> Vec<JoinedPfamDomainRef> {
    let p3d_view = ctx.p3d.index_view();
    let p3d_meta = ctx.p3d.metadata();
    let order_len = p3d_meta.family_name_order_len();
    if order_len == 0 {
        return Vec::new();
    }
    let chains = p3d_view.chains();
    let soa = p3d_view.soa_3d();
    let v_view = ctx.vault.index_view();
    let v_meta = ctx.vault.metadata();
    let sec_tasks = order_len.div_ceil(SECONDARY_ORDER_PER_TASK);

    (0..sec_tasks)
        .into_par_iter()
        .flat_map_iter(|task_idx| {
            let o_start = task_idx * SECONDARY_ORDER_PER_TASK;
            let o_end = (o_start + SECONDARY_ORDER_PER_TASK).min(order_len);
            let mut cursor = SortedStemJoinCursor::new(v_meta);
            let mut local = Vec::new();
            for order_pos in o_start..o_end {
                let Some((chain_idx_u32, sec)) = p3d_meta.sorted_family_name_at(order_pos) else {
                    continue;
                };
                let idx = chain_idx_u32 as usize;
                if idx >= chains.len()
                    || sec.is_empty()
                    || !passes_train_3di_quality_gate(&soa, idx, ctx.min_plddt)
                {
                    continue;
                }
                let entry = &chains[idx];
                let Some(p3d_cid) = P3dChainId::new(chain_idx_u32) else {
                    continue;
                };
                let src = soa.source(idx).unwrap_or(StructureSource::AfdbSwissProt);
                let primary_acc = pvault_core::types::SeqId::new(chain_idx_u32)
                    .and_then(|sid| p3d_meta.get_accession(sid).ok())
                    .unwrap_or_default();
                if let Some(reason) = ctx.exclusions.check_chain(
                    p3d_cid,
                    src,
                    &primary_acc,
                    Some(sec),
                    entry.seq_hash(),
                ) {
                    ctx.counters.record(reason);
                    continue;
                }
                let (probe_sec, _) = positive_pfam_probe_stems(sec);
                collect_stem_matches_for_chain(
                    &mut cursor,
                    &p3d_view,
                    &v_view,
                    ChainJoinProbe {
                        vault_idx: ctx.vault_idx,
                        probe: probe_sec,
                        p3d_cid,
                        span_start: entry.span_start,
                        span_len: entry.span_len,
                    },
                    &mut local,
                );
            }
            local
        })
        .collect()
}

fn scan_vault_primary_and_secondary_joins(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    vault: &VaultReader<LocalMmapStorage>,
    vault_idx: u8,
    min_plddt: u8,
    exclusions: &TrainingExclusionSet,
    stats: &mut ZeroLeakageStats,
) -> Vec<JoinedPfamDomainRef> {
    let counters = AtomicExclusionCounters::new();
    let ctx = VaultJoinScanCtx {
        p3d,
        vault,
        vault_idx,
        min_plddt,
        exclusions,
        counters: &counters,
    };
    let mut all_refs = scan_vault_primary_joins(&ctx);
    all_refs.extend(scan_vault_secondary_joins(&ctx));
    counters.merge_into(stats);
    all_refs.sort_unstable_by_key(|r| (r.vault_idx, r.seq_id.get(), r.priority_key));
    all_refs.dedup_by_key(|r| (r.vault_idx, r.seq_id.get()));
    all_refs
}

const MAX_DOMAINS_PER_PFAM_FAMILY: usize = 24;

/// Discovers all Pfam families mapped to any held-out `Validation + Test` CATH chain (or bare
/// `UniProt` AC in `exclusions.excluded_uniprot_acs`) across `pfam_vaults`, then computes the full
/// transitive Pfam-Clan closure via `pfam_to_clan` (`INV-3DI-TRAIN-PFAM-CLAN-EXCLUSION-2`).
fn discover_blocked_pfam_families_and_clans<S: std::hash::BuildHasher>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pfam_vaults: &[VaultReader<LocalMmapStorage>],
    pfam_to_clan: &HashMap<String, String, S>,
    exclusions: &TrainingExclusionSet,
) -> (HashSet<String>, HashSet<String>) {
    let mut blocked_families: HashSet<String> = exclusions.excluded_pfam_families.clone();
    let mut blocked_clans: HashSet<String> = exclusions.excluded_pfam_clans.clone();

    let p3d_meta = p3d.metadata();
    let mut probe_stems: HashSet<String> =
        HashSet::with_capacity(exclusions.excluded_uniprot_acs.len() + 64);
    for ac in &exclusions.excluded_uniprot_acs {
        if !ac.is_empty() {
            probe_stems.insert(ac.clone());
        }
    }
    for &cid in exclusions
        .held_out_val_chains
        .iter()
        .chain(exclusions.held_out_test_chains.iter())
    {
        if let Some(sid) = pvault_core::types::SeqId::new(cid.get())
            && let Ok(acc) = p3d_meta.get_accession(sid)
        {
            let (p_main, p_entry) = positive_pfam_probe_stems(&acc);
            if !p_main.is_empty() {
                probe_stems.insert(p_main.to_owned());
            }
            if let Some(e) = p_entry
                && !e.is_empty()
            {
                probe_stems.insert(e.to_owned());
            }
        }
        if let Some(sec) = p3d.secondary_accession(cid) {
            let (p_sec, p_entry) = positive_pfam_probe_stems(sec);
            if !p_sec.is_empty() {
                probe_stems.insert(p_sec.to_owned());
            }
            if let Some(e) = p_entry
                && !e.is_empty()
            {
                probe_stems.insert(e.to_owned());
            }
        }
    }

    if !probe_stems.is_empty() {
        let mut sorted_stems: Vec<String> = probe_stems.into_iter().collect();
        sorted_stems.sort_unstable();
        for vault in pfam_vaults {
            let v_view = vault.index_view();
            let v_meta = vault.metadata();
            let mut cursor = SortedStemJoinCursor::new(v_meta);
            for stem in &sorted_stems {
                cursor.scan_stem_matches(stem, DOMAIN_SCAN_LIMIT, |stem_entry| {
                    let pa = stem_entry.to_domain_query();
                    if pa.stem_without_range != stem.as_str() && pa.bare_accession != stem.as_str()
                    {
                        return;
                    }
                    if let Some(cid) = v_view.cluster_id_for_seq(stem_entry.seq_id)
                        && let Some((_, fam_cow)) = vault.family_for_cluster(cid)
                    {
                        let fam_stem = fam_cow.split('.').next().unwrap_or(&fam_cow);
                        if !fam_stem.is_empty() {
                            blocked_families.insert(fam_stem.to_owned());
                        }
                    }
                });
            }
        }
    }

    for fam in &blocked_families {
        if let Some(clan) = pfam_to_clan.get(fam) {
            blocked_clans.insert(clan.clone());
        }
    }
    if !blocked_clans.is_empty() {
        for (fam, clan) in pfam_to_clan {
            if blocked_clans.contains(clan) {
                blocked_families.insert(fam.clone());
            }
        }
    }
    (blocked_families, blocked_clans)
}

fn screen_and_cap_family_domains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    mut list: Vec<JoinedPfamDomainRef>,
    exclusions: &TrainingExclusionSet,
    scratch: &mut SeqHomologyScreenScratch,
    excluded_homolog_counter: &AtomicUsize,
) -> Vec<JoinedPfamDomainRef> {
    list.sort_unstable_by(|a, b| {
        b.is_centroid
            .cmp(&a.is_centroid)
            .then_with(|| a.pct_id_to_centroid.cmp(&b.pct_id_to_centroid))
            .then_with(|| a.priority_key.cmp(&b.priority_key))
            .then_with(|| a.p3d_chain_id.get().cmp(&b.p3d_chain_id.get()))
    });
    if !exclusions.has_seq_homology_index() {
        list.truncate(MAX_DOMAINS_PER_PFAM_FAMILY);
        return list;
    }

    let mut kept = Vec::with_capacity(list.len().min(MAX_DOMAINS_PER_PFAM_FAMILY));
    for dom in list {
        if kept.len() >= MAX_DOMAINS_PER_PFAM_FAMILY {
            break;
        }
        let Ok(full_res) = p3d.unpack_chain_residues(dom.p3d_chain_id) else {
            continue;
        };
        let start = usize::from(dom.dom_start0);
        let end = start.saturating_add(usize::from(dom.dom_len));
        let Some(slice) = full_res.get(start..end) else {
            continue;
        };
        if exclusions.is_slice_hash_excluded(SeqHash64::compute(slice))
            || exclusions.is_sequence_homologous_to_held_out(slice, scratch)
        {
            excluded_homolog_counter.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        kept.push(dom);
    }
    kept
}

/// Joins `.p3d` chains (predicted chains with `mean_plddt >= min_plddt` and experimental chains with
/// `resolution <= 3.5 Å` or NMR) against one or more Pfam `.pvault` readers, enforcing the full
/// 4-stage zero-leakage exclusion pipeline (`INV-3DI-TRAIN-ZERO-LEAKAGE-1`,
/// `INV-3DI-TRAIN-PFAM-CLAN-EXCLUSION-2`):
/// 1. Held-out `Validation + Test` Pfam-family discovery & transitive `pfam_to_clan` closure;
/// 2. Chain-level exact exclusion (`pdb4`, `UniProt` AC, `SeqHash64`, `Val`/`Test` chain IDs);
/// 3. Pfam-family and Clan-closure rejection;
/// 4. Priority-ordered bounded `24`-domain-per-family diagonal-banded `>= 30%`-ID sequence-homology
///    screening against all held-out `Validation + Test` CATH domain slices.
pub fn join_p3d_with_pfam_vaults_filtered<S: std::hash::BuildHasher>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pfam_vaults: &[VaultReader<LocalMmapStorage>],
    pfam_to_clan: &HashMap<String, String, S>,
    min_plddt: u8,
    exclusions: &TrainingExclusionSet,
    stats: &mut ZeroLeakageStats,
) -> HashMap<String, Vec<JoinedPfamDomainRef>> {
    let (blocked_families, blocked_clans) =
        discover_blocked_pfam_families_and_clans(p3d, pfam_vaults, pfam_to_clan, exclusions);
    stats.excluded_pfam_families = blocked_families.len();
    stats.excluded_pfam_clans = blocked_clans.len();

    let mut family_domains: HashMap<String, Vec<JoinedPfamDomainRef>> =
        HashMap::with_capacity(16_384);

    for (v_idx, vault) in pfam_vaults.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "pfam_vaults count is small (1..=8)"
        )]
        let vault_idx = v_idx as u8;
        let all_refs = scan_vault_primary_and_secondary_joins(
            p3d, vault, vault_idx, min_plddt, exclusions, stats,
        );

        for dom in all_refs {
            let Some((_, fam_cow)) = vault.family_for_cluster(dom.cluster_id) else {
                continue;
            };
            let fam_stem = fam_cow.split('.').next().unwrap_or(&fam_cow);
            if fam_stem.is_empty() {
                continue;
            }
            if blocked_families.contains(fam_stem)
                || pfam_to_clan
                    .get(fam_stem)
                    .is_some_and(|c| blocked_clans.contains(c))
            {
                stats.excluded_p3d_chains_by_pfam_or_clan += 1;
                continue;
            }
            let list = family_domains.entry(fam_stem.to_owned()).or_default();
            // Deduplicate identical (p3d_chain_id, dom_start0, dom_len) across seed and full
            if !list.iter().any(|existing| {
                existing.p3d_chain_id == dom.p3d_chain_id
                    && existing.dom_start0 == dom.dom_start0
                    && existing.dom_len == dom.dom_len
            }) {
                list.push(dom);
            }
        }
    }

    let excluded_homolog_counter = AtomicUsize::new(0);
    let screened: HashMap<String, Vec<JoinedPfamDomainRef>> = family_domains
        .into_par_iter()
        .map_init(SeqHomologyScreenScratch::new, |scratch, (fam, list)| {
            let kept = screen_and_cap_family_domains(
                p3d,
                list,
                exclusions,
                scratch,
                &excluded_homolog_counter,
            );
            (fam, kept)
        })
        .filter(|(_, kept)| !kept.is_empty())
        .collect();
    stats.excluded_p3d_chains_by_seq_homology += excluded_homolog_counter.load(Ordering::Relaxed);
    screened
}

/// Joins `.p3d` chains against Pfam `.pvault` readers with an empty [`TrainingExclusionSet`]
/// (convenience wrapper for unit tests).
pub fn join_p3d_with_pfam_vaults(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pfam_vaults: &[VaultReader<LocalMmapStorage>],
    min_plddt: u8,
) -> HashMap<String, Vec<JoinedPfamDomainRef>> {
    let empty_excl = TrainingExclusionSet::default();
    let empty_clans: HashMap<String, String> = HashMap::new();
    let mut stats = ZeroLeakageStats::default();
    join_p3d_with_pfam_vaults_filtered(
        p3d,
        pfam_vaults,
        &empty_clans,
        min_plddt,
        &empty_excl,
        &mut stats,
    )
}

fn sample_within_family_pairs<S1: std::hash::BuildHasher>(
    fam_keys: &[&String],
    family_domains: &HashMap<String, Vec<JoinedPfamDomainRef>, S1>,
    max_domain_pairs: usize,
) -> Vec<CandidateDomainPair> {
    let mut remote_pairs = Vec::with_capacity(max_domain_pairs);
    let mut fallback_pairs = Vec::new();
    for fam in fam_keys {
        let doms = &family_domains[*fam];
        if doms.len() < 2 {
            continue;
        }
        let anchor = doms[0];
        let mut added_for_fam = 0usize;
        // Prioritize remote twilight-zone pairs (10..=35% ID to centroid)
        for &partner in doms.iter().skip(1) {
            if partner.p3d_chain_id == anchor.p3d_chain_id {
                continue;
            }
            let len_ratio = f32::from(anchor.dom_len.min(partner.dom_len))
                / f32::from(anchor.dom_len.max(partner.dom_len).max(1));
            if len_ratio < 0.65 {
                continue;
            }
            let pair = CandidateDomainPair {
                dom_a: anchor.into_slice(),
                dom_b: partner.into_slice(),
                origin: DomainPairOrigin::PfamRemoteWithinFamily,
            };
            let is_remote = partner.pct_id_to_centroid == 0 || partner.pct_id_to_centroid <= 35;
            if is_remote {
                remote_pairs.push(pair);
                added_for_fam += 1;
                if added_for_fam >= 2 {
                    break;
                }
            } else if fallback_pairs.len() < max_domain_pairs {
                fallback_pairs.push(pair);
            }
        }
        if doms.len() >= 4 {
            let d1 = doms[1];
            let d2 = doms[doms.len() - 1];
            if d1.p3d_chain_id != d2.p3d_chain_id {
                let len_ratio = f32::from(d1.dom_len.min(d2.dom_len))
                    / f32::from(d1.dom_len.max(d2.dom_len).max(1));
                if len_ratio >= 0.65 {
                    remote_pairs.push(CandidateDomainPair {
                        dom_a: d1.into_slice(),
                        dom_b: d2.into_slice(),
                        origin: DomainPairOrigin::PfamRemoteWithinFamily,
                    });
                }
            }
        }
    }
    if remote_pairs.len() < max_domain_pairs / 2 {
        remote_pairs.extend(fallback_pairs);
    }
    remote_pairs
}

fn sample_cross_family_clan_pairs<S1: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
    fam_keys: &[&String],
    family_domains: &HashMap<String, Vec<JoinedPfamDomainRef>, S1>,
    pfam_to_clan: &HashMap<String, String, S2>,
    max_domain_pairs: usize,
) -> (Vec<CandidateDomainPair>, usize) {
    let mut clan_to_fams: HashMap<&str, Vec<&str>> = HashMap::new();
    for fam in fam_keys {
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
                if len_ratio < 0.65 {
                    continue;
                }
                clan_pairs.push(CandidateDomainPair {
                    dom_a: dom_a.into_slice(),
                    dom_b: dom_b.into_slice(),
                    origin: DomainPairOrigin::PfamCrossFamilyClan,
                });
                added_for_clan += 1;
                if added_for_clan >= 32 {
                    break;
                }
            }
            if added_for_clan >= 32 {
                break;
            }
        }
    }
    (clan_pairs, num_clans)
}

fn subsample_uniform_stride(
    pairs: Vec<CandidateDomainPair>,
    target_len: usize,
) -> Vec<CandidateDomainPair> {
    if pairs.len() <= target_len {
        return pairs;
    }
    let step = pairs.len() as f64 / (target_len.max(1) as f64);
    let mut sampled = Vec::with_capacity(target_len);
    for k in 0..target_len {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "k * step is bounded by pairs.len()"
        )]
        let idx = ((k as f64) * step) as usize;
        if let Some(&p) = pairs.get(idx) {
            sampled.push(p);
        }
    }
    sampled
}

/// Samples remote-weighted candidate domain pairs across CATH cross-`S35` superfamilies (`~50%`),
/// Pfam cross-family Clans (`~30%`), and twilight-zone (`<= 35%` ID) Pfam within-family pairs (`~20%`),
/// redistributing any unused quota cleanly across available origins.
#[must_use]
pub fn sample_combined_remote_domain_pairs<S1, S2>(
    cath_pairs: Vec<(JoinedDomainSlice, JoinedDomainSlice, DomainPairOrigin)>,
    family_domains: &HashMap<String, Vec<JoinedPfamDomainRef>, S1>,
    pfam_to_clan: &HashMap<String, String, S2>,
    max_domain_pairs: usize,
) -> (Vec<CandidateDomainPair>, usize)
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    let cath_cands: Vec<CandidateDomainPair> = cath_pairs
        .into_iter()
        .map(|(dom_a, dom_b, origin)| CandidateDomainPair {
            dom_a,
            dom_b,
            origin,
        })
        .collect();

    let mut fam_keys: Vec<&String> = family_domains
        .keys()
        .filter(|k| family_domains.get(*k).is_some_and(|v| !v.is_empty()))
        .collect();
    fam_keys.sort_unstable();

    let within_pairs = sample_within_family_pairs(&fam_keys, family_domains, max_domain_pairs);
    let (clan_pairs, num_clans) =
        sample_cross_family_clan_pairs(&fam_keys, family_domains, pfam_to_clan, max_domain_pairs);

    // Stratified remote-first allocation: 50% CATH cross-S35, 30% Pfam Clans, 20% remote within-family
    let target_cath = if within_pairs.is_empty() && clan_pairs.is_empty() {
        max_domain_pairs
    } else {
        (max_domain_pairs / 2).min(cath_cands.len())
    };
    let rem_after_cath = max_domain_pairs.saturating_sub(target_cath);
    let target_clan = if cath_cands.is_empty() {
        ((rem_after_cath * 2) / 5).min(clan_pairs.len())
    } else {
        ((rem_after_cath * 3) / 5).min(clan_pairs.len())
    };
    let rem_after_clan = rem_after_cath.saturating_sub(target_clan);
    let target_within = rem_after_clan.min(within_pairs.len());
    // Reallocate any remaining slack back to CATH then Clans
    let slack = rem_after_clan.saturating_sub(target_within);
    let final_cath = (target_cath + slack).min(cath_cands.len());
    let slack2 = max_domain_pairs.saturating_sub(final_cath + target_clan + target_within);
    let final_clan = (target_clan + slack2).min(clan_pairs.len());

    let mut combined = subsample_uniform_stride(cath_cands, final_cath);
    combined.extend(subsample_uniform_stride(clan_pairs, final_clan));
    combined.extend(subsample_uniform_stride(within_pairs, target_within));
    (combined, num_clans)
}

/// Samples stratified within-family and cross-family Clan candidate domain pairs without CATH.
#[must_use]
pub fn sample_candidate_domain_pairs<S1, S2>(
    family_domains: &HashMap<String, Vec<JoinedPfamDomainRef>, S1>,
    pfam_to_clan: &HashMap<String, String, S2>,
    max_domain_pairs: usize,
) -> (Vec<CandidateDomainPair>, usize)
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    sample_combined_remote_domain_pairs(Vec::new(), family_domains, pfam_to_clan, max_domain_pairs)
}

/// Performs Needleman-Wunsch / Smith-Waterman 3D spatial-proximity dynamic programming over
/// superposed coordinates `atoms_a` and `rot_trans(atoms_b)` with score
/// $M_{uv} = 1 / (1 + d_{uv}^2 / `d_0^2`)$ and gap penalty `-0.55`, returning aligned `(u, v)` indices.
pub(super) fn align_3d_spatial_dp(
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

fn build_correspondence_seeds(na: usize, nb: usize, min_len: usize) -> Vec<Vec<(u16, u16)>> {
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
    seeds
}

#[inline]
fn transform_point(rot: [[f32; 3]; 3], trans: [f32; 3], pt: [f32; 3]) -> [f32; 3] {
    let [bx, by, bz] = pt;
    [
        rot[0][0].mul_add(bx, rot[0][1].mul_add(by, rot[0][2].mul_add(bz, trans[0]))),
        rot[1][0].mul_add(bx, rot[1][1].mul_add(by, rot[1][2].mul_add(bz, trans[1]))),
        rot[2][0].mul_add(bx, rot[2][1].mul_add(by, rot[2][2].mul_add(bz, trans[2]))),
    ]
}

struct RefinedSeedAlignment {
    tm_score: f32,
    rotation: [[f32; 3]; 3],
    translation: [f32; 3],
    pairs: Vec<(u16, u16)>,
}

fn refine_single_seed_correspondence(
    atoms_a: &[BackboneResidueAtoms],
    atoms_b: &[BackboneResidueAtoms],
    mut current_pairs: Vec<(u16, u16)>,
    min_len: usize,
    d0_sq: f32,
    paired_a: &mut Vec<BackboneResidueAtoms>,
    paired_b: &mut Vec<BackboneResidueAtoms>,
) -> RefinedSeedAlignment {
    let mut iter_rot = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut iter_trans = [0.0f32; 3];
    let mut best_rot = iter_rot;
    let mut best_trans = iter_trans;
    let mut best_tm = 0.0f32;
    let mut best_pairs: Vec<(u16, u16)> = Vec::new();
    let mut valid_pairs: Vec<(u16, u16)> = Vec::with_capacity(current_pairs.len());

    for iter in 0..4 {
        paired_a.clear();
        paired_b.clear();
        valid_pairs.clear();
        for &(u, v) in &current_pairs {
            if let (Some(&aa), Some(&bb)) =
                (atoms_a.get(usize::from(u)), atoms_b.get(usize::from(v)))
            {
                if iter == 0 {
                    paired_a.push(aa);
                    paired_b.push(bb);
                    valid_pairs.push((u, v));
                } else {
                    let b_rot = transform_point(iter_rot, iter_trans, bb.ca);
                    // Filter Kabsch fit to pairs within 2.5 * d0 on iterations >= 1
                    if dist_sq(aa.ca, b_rot) <= (6.25 * d0_sq).max(25.0) {
                        paired_a.push(aa);
                        paired_b.push(bb);
                        valid_pairs.push((u, v));
                    }
                }
            }
        }
        if paired_a.len() < 8 {
            break;
        }
        let kabsch = compute_kabsch_tm_score_normalized(paired_a, paired_b, min_len);
        iter_rot = kabsch.rotation.to_rotation_matrix();
        iter_trans = kabsch.translation;
        if kabsch.tm_score.is_finite() && kabsch.tm_score > best_tm {
            best_tm = kabsch.tm_score;
            best_rot = iter_rot;
            best_trans = iter_trans;
            best_pairs.clone_from(&valid_pairs);
        }

        let next_pairs = align_3d_spatial_dp(atoms_a, atoms_b, iter_rot, iter_trans, d0_sq);
        if next_pairs.len() < 12 || next_pairs == current_pairs {
            current_pairs = next_pairs;
            break;
        }
        current_pairs = next_pairs;
    }

    // Final TM-score evaluation over full DP alignment; update peak state atomically only on strict gain.
    paired_a.clear();
    paired_b.clear();
    valid_pairs.clear();
    for &(u, v) in &current_pairs {
        if let (Some(&aa), Some(&bb)) = (atoms_a.get(usize::from(u)), atoms_b.get(usize::from(v))) {
            paired_a.push(aa);
            paired_b.push(bb);
            valid_pairs.push((u, v));
        }
    }
    if paired_a.len() >= 16 {
        let final_kabsch = compute_kabsch_tm_score_normalized(paired_a, paired_b, min_len);
        if final_kabsch.tm_score.is_finite() && final_kabsch.tm_score > best_tm {
            best_tm = final_kabsch.tm_score;
            best_rot = final_kabsch.rotation.to_rotation_matrix();
            best_trans = final_kabsch.translation;
            best_pairs = valid_pairs;
        }
    }

    RefinedSeedAlignment {
        tm_score: best_tm,
        rotation: best_rot,
        translation: best_trans,
        pairs: best_pairs,
    }
}

/// Refines 3D structural correspondence between `atoms_a` and `atoms_b` using `TM-align`-style
/// multi-seed Kabsch $SO(3)$ superposition + 3D spatial-proximity dynamic programming.
///
/// Returns `Some((tm_score, aligned_close_pairs))` when the refined alignment achieves
/// `tm_score >= MIN_DOMAIN_PAIR_TM_SCORE` (`0.58`), where `aligned_close_pairs` contains only
/// residue pairs `(u, v)` with superposed $d_{C_\alpha} \le 4.5\text{ Å}$.
#[must_use]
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

    let seeds = build_correspondence_seeds(na, nb, min_len);
    let mut best_tm = 0.0f32;
    let mut best_close_pairs: Vec<(u16, u16)> = Vec::new();
    let mut paired_a = Vec::with_capacity(min_len);
    let mut paired_b = Vec::with_capacity(min_len);

    for seed_pairs in seeds {
        let refined = refine_single_seed_correspondence(
            atoms_a,
            atoms_b,
            seed_pairs,
            min_len,
            d0_sq,
            &mut paired_a,
            &mut paired_b,
        );

        if refined.tm_score > best_tm {
            let mut close = Vec::with_capacity(refined.pairs.len());
            for &(u, v) in &refined.pairs {
                let aa = atoms_a[usize::from(u)];
                let bb = atoms_b[usize::from(v)];
                let b_rot = transform_point(refined.rotation, refined.translation, bb.ca);
                if dist_sq(aa.ca, b_rot) <= MAX_ALIGNED_CA_DIST_SQ {
                    close.push((u, v));
                }
            }
            if close.len() >= 15 {
                best_tm = refined.tm_score;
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

/// Reconstructs the 3D domain slice `[dom_start0 .. dom_start0 + dom_len)` (`INV-3DI-TRAIN-MEM-6`)
/// alongside its rebased `PolymerGapRun` table, rejecting any domain slice whose canonical
/// `SeqHash64` collides with `exclusions` (`INV-3DI-TRAIN-ZERO-LEAKAGE-1`).
fn load_domain_atoms_checked(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    dom: JoinedDomainSlice,
    exclusions: &TrainingExclusionSet,
    excluded_slices_counter: &AtomicUsize,
) -> Option<(Vec<BackboneResidueAtoms>, Vec<PolymerGapRun>)> {
    let full_residues = p3d.unpack_chain_residues(dom.p3d_chain_id).ok()?;
    let start = usize::from(dom.dom_start0);
    let end = start.saturating_add(usize::from(dom.dom_len));
    let sub_residues = full_residues.get(start..end)?;
    if sub_residues.is_empty() {
        return None;
    }
    if exclusions.is_slice_hash_excluded(SeqHash64::compute(sub_residues)) {
        excluded_slices_counter.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let (frame, _, _) = p3d.load_state0_frame(dom.p3d_chain_id).ok()?;
    if end > frame.len() || full_residues.len() != frame.len() {
        return None;
    }
    let atoms = frame.reconstruct_segment(&full_residues, start..end).ok()?;
    let rebased_gaps = if frame.gap_runs.is_empty() {
        Vec::new()
    } else {
        frame
            .gap_runs
            .iter()
            .filter_map(|g| {
                let idx = usize::from(g.atom_idx);
                if idx > start && idx < end {
                    u16::try_from(idx - start).ok().map(|rel| PolymerGapRun {
                        atom_idx: rel,
                        missing_residues: g.missing_residues,
                    })
                } else {
                    None
                }
            })
            .collect()
    };
    Some((atoms, rebased_gaps))
}

/// Streams candidate domain pairs in bounded chunks (`DOMAIN_PAIR_CHUNK_SIZE = 2,048`) with sorted
/// `.p3d.pack` `ByteExtent` prefetching (`INV-3DI-TRAIN-MEM-6`) and sliced-domain `SeqHash64`
/// zero-leakage filtering (`INV-3DI-TRAIN-ZERO-LEAKAGE-1`).
#[must_use]
pub fn extract_homologous_descriptor_corpus_filtered(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    candidate_pairs: &[CandidateDomainPair],
    max_pairs: usize,
    exclusions: &TrainingExclusionSet,
    stats: &mut ZeroLeakageStats,
) -> (Vec<HomologousDescriptorPair>, usize) {
    let cap = max_pairs.min(MAX_TRAINING_PAIRS);
    let mut corpus = Vec::with_capacity(cap.min(1_000_000));
    let mut refined_domains_count = 0usize;
    let excluded_slices = AtomicUsize::new(0);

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
                let (atoms_a, gaps_a) =
                    load_domain_atoms_checked(p3d, pair.dom_a, exclusions, &excluded_slices)?;
                let (atoms_b, gaps_b) =
                    load_domain_atoms_checked(p3d, pair.dom_b, exclusions, &excluded_slices)?;
                let (_tm, aligned_uv) = refine_3d_correspondence(&atoms_a, &atoms_b)?;
                let desc_a = extract_3di_descriptors_with_gaps(&atoms_a, &gaps_a);
                let desc_b = extract_3di_descriptors_with_gaps(&atoms_b, &gaps_b);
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

    stats.excluded_domain_slices_by_seq_hash += excluded_slices.load(Ordering::Relaxed);
    (corpus, refined_domains_count)
}

/// Streams candidate domain pairs without additional exclusion filtering (convenience wrapper).
#[must_use]
pub fn extract_homologous_descriptor_corpus(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    candidate_pairs: &[CandidateDomainPair],
    max_pairs: usize,
) -> (Vec<HomologousDescriptorPair>, usize) {
    let empty_excl = TrainingExclusionSet::default();
    let mut stats = ZeroLeakageStats::default();
    extract_homologous_descriptor_corpus_filtered(
        p3d,
        candidate_pairs,
        max_pairs,
        &empty_excl,
        &mut stats,
    )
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_atom(ca: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1], ca[2]],
            ca,
            c: [ca[0] + 1.2, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
            cb: [ca[0], ca[1] - 1.5, ca[2]],
        }
    }

    fn build_non_monotonic_dp_fixture() -> (Vec<BackboneResidueAtoms>, Vec<BackboneResidueAtoms>) {
        const N: usize = 40;
        const CORE_LEN: usize = 12;
        const SHIFT: usize = N - CORE_LEN;
        let mut atoms_a = Vec::with_capacity(N);
        let mut atoms_b = Vec::with_capacity(N);
        for i in 0..N {
            let t = i as f32;
            let angle = t * 1.1;
            let ca_a = if i < CORE_LEN {
                [3.0 * angle.cos(), 3.0 * angle.sin(), t * 1.5]
            } else {
                [80.0 + 3.0 * angle.cos(), 3.0 * angle.sin(), t * 2.0]
            };
            atoms_a.push(make_atom(ca_a));
        }
        for j in 0..N {
            let ca_b = if j >= SHIFT {
                atoms_a[j - SHIFT].ca
            } else {
                let base = atoms_a[j].ca;
                let s = if j % 2 == 0 { 5.5f32 } else { -5.5f32 };
                match j % 3 {
                    0 => [base[0] + s, base[1], base[2]],
                    1 => [base[0], base[1] + s, base[2]],
                    _ => [base[0], base[1], base[2] + s],
                }
            };
            atoms_b.push(make_atom(ca_b));
        }
        (atoms_a, atoms_b)
    }

    fn gather_pair_atoms(
        atoms_a: &[BackboneResidueAtoms],
        atoms_b: &[BackboneResidueAtoms],
        pairs: &[(u16, u16)],
    ) -> (Vec<BackboneResidueAtoms>, Vec<BackboneResidueAtoms>) {
        let pa = pairs
            .iter()
            .map(|&(u, _)| atoms_a[usize::from(u)])
            .collect();
        let pb = pairs
            .iter()
            .map(|&(_, v)| atoms_b[usize::from(v)])
            .collect();
        (pa, pb)
    }

    #[test]
    fn refine_single_seed_keeps_atomic_peak_when_later_dp_pass_degrades_tm() {
        // `atoms_a[0..12]` matches `atoms_b[28..40]` identically (peak TM = 0.30). Spatial DP
        // jumps away to the non-rigid ±5.5 A decoy diagonal whose final Kabsch degrades TM; the
        // returned `(pairs, rotation, translation, tm_score)` MUST remain locked to the peak.
        const N: usize = 40;
        const CORE_LEN_U16: u16 = 12;
        const SHIFT_U16: u16 = 28;
        let (atoms_a, atoms_b) = build_non_monotonic_dp_fixture();
        let seed_pairs: Vec<(u16, u16)> = (0..CORE_LEN_U16).map(|k| (k, k + SHIFT_U16)).collect();
        let l_eff = ((N - 15) as f32).cbrt();
        let d0 = (1.24 * l_eff - 1.8).max(0.5);
        let d0_sq = d0 * d0;

        let peak_ref = compute_kabsch_tm_score_normalized(
            &atoms_a[..usize::from(CORE_LEN_U16)],
            &atoms_b[usize::from(SHIFT_U16)..],
            N,
        );
        let dp_after_peak = align_3d_spatial_dp(
            &atoms_a,
            &atoms_b,
            peak_ref.rotation.to_rotation_matrix(),
            peak_ref.translation,
            d0_sq,
        );
        assert_ne!(dp_after_peak, seed_pairs);
        let (dp_a, dp_b) = gather_pair_atoms(&atoms_a, &atoms_b, &dp_after_peak);
        let degraded = compute_kabsch_tm_score_normalized(&dp_a, &dp_b, N);
        assert!(
            degraded.tm_score < peak_ref.tm_score - 0.05,
            "fixture must induce a non-monotonic TM drop (peak={}, degraded={})",
            peak_ref.tm_score,
            degraded.tm_score
        );

        let mut paired_a = Vec::new();
        let mut paired_b = Vec::new();
        let refined = refine_single_seed_correspondence(
            &atoms_a,
            &atoms_b,
            seed_pairs.clone(),
            N,
            d0_sq,
            &mut paired_a,
            &mut paired_b,
        );
        assert_eq!(refined.pairs, seed_pairs);
        assert!((refined.tm_score - peak_ref.tm_score).abs() < 1e-5);

        let (reeval_a, reeval_b) = gather_pair_atoms(&atoms_a, &atoms_b, &refined.pairs);
        let reeval = compute_kabsch_tm_score_normalized(&reeval_a, &reeval_b, N);
        let reeval_rot = reeval.rotation.to_rotation_matrix();
        assert!((reeval.tm_score - refined.tm_score).abs() < 1e-5);
        for r in 0..3 {
            assert!((reeval.translation[r] - refined.translation[r]).abs() < 1e-4);
            for c in 0..3 {
                assert!((reeval_rot[r][c] - refined.rotation[r][c]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn refine_single_seed_degenerate_seed_returns_empty_zero_alignment() {
        let atoms: Vec<BackboneResidueAtoms> = (0..10)
            .map(|i| make_atom([i as f32 * 3.8, 0.0, 0.0]))
            .collect();
        let short_seed: Vec<(u16, u16)> = (0..5u16).map(|k| (k, k)).collect();
        let mut paired_a = Vec::new();
        let mut paired_b = Vec::new();
        let refined = refine_single_seed_correspondence(
            &atoms,
            &atoms,
            short_seed,
            10,
            4.0,
            &mut paired_a,
            &mut paired_b,
        );
        assert_eq!(refined.tm_score, 0.0);
        assert!(refined.pairs.is_empty());
    }
}
