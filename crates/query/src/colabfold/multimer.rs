//! Taxonomic/operon multimer pairing (`pair.a3m`) and in-memory POSIX USTAR `.tar.gz` archive builder.

use super::{
    ChainQuery, MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_MSA_ROWS, MAX_COLABFOLD_QUERY_RESIDUES,
    PairedMsaQuery, PairedOrthologRow, ParalogPairingStrategy, SynthesizedPairedMsa,
};
use crate::backend::VaultStorage;
use crate::reader::export::VaultExportExt;
use crate::reader::search::{HomologSearchParams, VaultSearchExt};
use crate::reader::{CentroidProfile, MsaHeaderFormat, TransitiveQueryContext, VaultReader};
use bytes::Bytes;
use flate2::Compression;
use flate2::write::GzEncoder;
use pvault_core::search::{CompositionBiasMode, ScoringMode, align_query_to_centroid};
use pvault_core::types::{ClusterId, Percentage, RawClusterMeta, SeqId, SequenceDelta, TaxId};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Candidate homolog metadata gathered before rANS decoding during multimer pairing.
#[derive(Copy, Clone, Debug)]
struct ChainTaxCandidate {
    seq_id: SeqId,
    cluster_id: ClusterId,
    pct_id: u8,
    acc_rank: u32,
}

/// Flat 1D CSR table mapping sorted `TaxId`s for a single polypeptide chain to contiguous
/// [`ChainTaxCandidate`] slices (`offsets[i]..offsets[i + 1]`).
struct ChainTaxCsr {
    tax_ids: Vec<TaxId>,
    offsets: Vec<u32>,
    candidates: Vec<ChainTaxCandidate>,
}

impl ChainTaxCsr {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "candidate count per chain is bounded by cluster count * cluster size (<= u32::MAX)"
    )]
    fn from_pairs(mut pairs: Vec<(TaxId, ChainTaxCandidate)>) -> Self {
        if pairs.is_empty() {
            return Self {
                tax_ids: Vec::new(),
                offsets: vec![0],
                candidates: Vec::new(),
            };
        }
        pairs.sort_by_key(|&(tid, _)| tid);
        let mut tax_ids = Vec::new();
        let mut offsets = Vec::new();
        let mut candidates = Vec::with_capacity(pairs.len());

        let mut cur_tax: Option<TaxId> = None;
        for (tid, cand) in pairs {
            if cur_tax != Some(tid) {
                offsets.push(candidates.len() as u32);
                tax_ids.push(tid);
                cur_tax = Some(tid);
            }
            candidates.push(cand);
        }
        offsets.push(candidates.len() as u32);
        Self {
            tax_ids,
            offsets,
            candidates,
        }
    }

    #[inline]
    fn candidates_at(&self, tax_idx: usize) -> &[ChainTaxCandidate] {
        let start = self.offsets[tax_idx] as usize;
        let end = self.offsets[tax_idx + 1] as usize;
        &self.candidates[start..end]
    }

    #[inline]
    fn lookup_from(&self, tax_id: TaxId, cursor: &mut usize) -> Option<&[ChainTaxCandidate]> {
        while *cursor < self.tax_ids.len() && self.tax_ids[*cursor] < tax_id {
            *cursor += 1;
        }
        if *cursor < self.tax_ids.len() && self.tax_ids[*cursor] == tax_id {
            Some(self.candidates_at(*cursor))
        } else {
            None
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct WinningSpeciesMeta {
    tax_id: TaxId,
    mean_pct_id: u8,
    tuple_idx: u32,
}

/// Flat strided 1D arena holding the winning `M`-chain [`ChainTaxCandidate`] tuples across species.
struct WinningParalogSet {
    num_chains: usize,
    species: Vec<WinningSpeciesMeta>,
    candidates_arena: Vec<ChainTaxCandidate>,
}

impl WinningParalogSet {
    fn new(num_chains: usize) -> Self {
        Self {
            num_chains,
            species: Vec::new(),
            candidates_arena: Vec::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "species count is bounded by distinct TaxIds in the vault (<= u32::MAX)"
    )]
    fn push_tuple(&mut self, tax_id: TaxId, mean_pct_id: u8, tuple: &[ChainTaxCandidate]) {
        debug_assert_eq!(tuple.len(), self.num_chains);
        let tuple_idx = self.species.len() as u32;
        self.species.push(WinningSpeciesMeta {
            tax_id,
            mean_pct_id,
            tuple_idx,
        });
        self.candidates_arena.extend_from_slice(tuple);
    }

    #[inline]
    fn tuple_slice(&self, tuple_idx: u32) -> &[ChainTaxCandidate] {
        let start = (tuple_idx as usize) * self.num_chains;
        &self.candidates_arena[start..start + self.num_chains]
    }
}

/// Synthesizes a taxonomic/operon-paired multimer alignment (`pair.a3m`) across $M \ge 2$ chains
/// by intersecting organism `TaxId`s in Section 4 (`MetadataIndex`) and selecting the winning
/// ortholog tuple per species *before* decoding any Section 5 rANS records.
pub(super) fn synthesize_paired_msa_impl<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &PairedMsaQuery<'_>,
) -> anyhow::Result<SynthesizedPairedMsa> {
    let chains = query.chains;
    if chains.len() < 2 {
        anyhow::bail!("Paired MSA synthesis requires at least 2 chains");
    }
    if chains.len() > MAX_COLABFOLD_CHAINS {
        anyhow::bail!(
            "Chain count ({}) exceeds maximum ({MAX_COLABFOLD_CHAINS})",
            chains.len()
        );
    }

    let total_len: usize = chains.iter().map(|c| c.residues.len()).sum();
    if total_len == 0 || total_len > MAX_COLABFOLD_QUERY_RESIDUES {
        anyhow::bail!(
            "Total multimer residue length ({total_len}) out of bounds (1..={MAX_COLABFOLD_QUERY_RESIDUES})"
        );
    }

    let cardinality_header = build_multimer_cardinality_header(chains);
    let chain_query_rows = build_multimer_padded_query_rows(chains, total_len);

    let view = reader.index_view();
    let meta_index = reader.metadata();

    // Stage 1: For each chain, gather pre-decode candidates into a flat 1D CSR grouped by TaxId.
    let per_chain_tax_csr = build_per_chain_tax_csrs(reader, &view, meta_index, query);

    // Stage 2: Intersect TaxIds present in all M chains via monotonic CSR cursors and pick the winning paralog tuple per species.
    let mut winning =
        intersect_species_paralog_tuples(&per_chain_tax_csr, chains.len(), query.strategy);

    // Sort winning species tuples by descending mean_pct_id, then ascending TaxId for determinism.
    winning.species.sort_unstable_by(|a, b| {
        b.mean_pct_id
            .cmp(&a.mean_pct_id)
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    });
    let cap = query.max_paired_rows.get().min(MAX_COLABFOLD_MSA_ROWS) as usize;
    winning.species.truncate(cap);

    if winning.is_empty() {
        return Ok(SynthesizedPairedMsa {
            cardinality_header,
            chain_query_rows,
            rows: Vec::new(),
        });
    }

    // Stage 3: Fetch and align only the needed (chain_idx, cluster_id) pairs and decode only the winning SeqIds!
    let rows = decode_winning_paired_rows(reader, chains, &winning, query.header_format)?;

    Ok(SynthesizedPairedMsa {
        cardinality_header,
        chain_query_rows,
        rows,
    })
}

fn build_per_chain_tax_csrs<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    meta_index: &pvault_storage::metadata::MetadataIndex,
    query: &PairedMsaQuery<'_>,
) -> Vec<ChainTaxCsr> {
    let mut per_chain_tax_csr = Vec::with_capacity(query.chains.len());
    for chain in query.chains {
        let mut hits = reader.search_homologous_clusters_with_params(
            chain.residues,
            &HomologSearchParams {
                min_pct_id: query.min_centroid_pct_id.get(),
                min_cov: 0,
                max_e_value: None,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                pass_mode: query.pass_mode,
                candidate_seqs: None,
                external_seed_centroids: &[],
            },
        );
        hits.truncate(usize::from(query.max_clusters_per_chain.get()));

        let mut pairs: Vec<(TaxId, ChainTaxCandidate)> = Vec::new();
        let mut fallback_pairs: Vec<(TaxId, ChainTaxCandidate)> = Vec::new();
        for hit in &hits {
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            let hit_qid = u16::from(hit.pct_id_to_query.max(hit.pct_id_aligned));
            let hit_qcov = u16::from(hit.cov_query.max(1));
            for raw_id in meta.seq_id_range() {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some(tax_id) = meta_index.species_tax_id_for_seq(seq_id) else {
                    continue;
                };
                let Some(entry) = view.seq_entry(seq_id) else {
                    continue;
                };
                let (mem_id, mem_cov) = if raw_id == meta.first_seq_id {
                    (100u16, 100u16)
                } else {
                    (
                        u16::from(entry.pct_id_to_centroid),
                        u16::from(entry.cov_to_centroid),
                    )
                };
                let composite_qid =
                    u8::try_from(((hit_qid * mem_id) / 100).clamp(1, 100)).unwrap_or(100);
                let composite_qcov =
                    u8::try_from(((hit_qcov * mem_cov) / 100).min(100)).unwrap_or(100);
                let acc_rank = meta_index.accession_rank(seq_id).unwrap_or(raw_id);
                let cand = ChainTaxCandidate {
                    seq_id,
                    cluster_id: hit.cluster_id,
                    pct_id: composite_qid,
                    acc_rank,
                };
                if composite_qcov >= 50 {
                    pairs.push((tax_id, cand));
                } else if composite_qcov >= 25 {
                    fallback_pairs.push((tax_id, cand));
                }
            }
        }
        if pairs.len() < 32 && !fallback_pairs.is_empty() {
            pairs.extend(fallback_pairs);
        }
        per_chain_tax_csr.push(ChainTaxCsr::from_pairs(pairs));
    }
    per_chain_tax_csr
}

fn intersect_species_paralog_tuples(
    per_chain_tax_csr: &[ChainTaxCsr],
    num_chains: usize,
    strategy: ParalogPairingStrategy,
) -> WinningParalogSet {
    let mut winning = WinningParalogSet::new(num_chains);
    let Some((first_csr, rest_csrs)) = per_chain_tax_csr.split_first() else {
        return winning;
    };
    let mut cursors = [0usize; MAX_COLABFOLD_CHAINS];
    let mut chain_lists: [&[ChainTaxCandidate]; MAX_COLABFOLD_CHAINS] = [&[]; MAX_COLABFOLD_CHAINS];

    for (first_idx, &tax_id) in first_csr.tax_ids.iter().enumerate() {
        chain_lists[0] = first_csr.candidates_at(first_idx);
        let mut all_present = true;
        for (r_idx, rest_csr) in rest_csrs.iter().enumerate() {
            if let Some(cands) = rest_csr.lookup_from(tax_id, &mut cursors[r_idx]) {
                chain_lists[r_idx + 1] = cands;
            } else {
                all_present = false;
                break;
            }
        }
        if !all_present {
            continue;
        }
        let active_lists = &chain_lists[..num_chains];
        append_winning_paralog_tuple(tax_id, active_lists, strategy, &mut winning);
    }
    winning
}

fn decode_winning_paired_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    chains: &[ChainQuery<'_>],
    winning: &WinningParalogSet,
    header_format: MsaHeaderFormat,
) -> anyhow::Result<Vec<PairedOrthologRow>> {
    type CachedClusterState = (CentroidProfile, SequenceDelta, Bytes);
    if winning.is_empty() {
        return Ok(Vec::new());
    }
    let view = reader.index_view();

    // Stage 3a: Deduplicate unique (chain_idx, ClusterId) keys and build their
    // (CentroidProfile, SequenceDelta Q_m -> C_k, Bytes block) cache in parallel.
    let mut unique_keys: Vec<(usize, ClusterId)> = Vec::new();
    let mut seen_keys: HashSet<(usize, ClusterId)> = HashSet::new();
    for sp in &winning.species {
        let tuple = winning.tuple_slice(sp.tuple_idx);
        for (chain_idx, cand) in tuple.iter().enumerate() {
            let key = (chain_idx, cand.cluster_id);
            if seen_keys.insert(key) {
                unique_keys.push(key);
            }
        }
    }

    unique_keys.sort_unstable_by_key(|&(chain_idx, cid)| (cid, chain_idx));

    let built_cache_entries: Vec<((usize, ClusterId), CachedClusterState)> = unique_keys
        .into_par_iter()
        .map(|(chain_idx, cluster_id)| {
            let meta = view
                .cluster_meta(cluster_id)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
            let profile = reader.unpack_centroid_profile(cluster_id)?;
            let aln = align_query_to_centroid(chains[chain_idx].residues, &profile.residues);
            let block_bytes = if meta.member_count <= 1 {
                Bytes::new()
            } else {
                let extent = meta
                    .delta_extent()
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                reader.storage().fetch_extent(extent)?
            };
            Ok((
                (chain_idx, cluster_id),
                (profile, aln.query_to_centroid, block_bytes),
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let cluster_cache: HashMap<(usize, ClusterId), (CentroidProfile, SequenceDelta, Bytes)> =
        built_cache_entries.into_iter().collect();

    // Stage 3b: Project each winning tuple in parallel across Rayon workers while preserving
    // exact input tuple ordering.
    let min_grain = crate::config::PvaultResourceConfig::global()
        .query
        .multimer_decode_min_grain
        .get()
        .get();

    winning
        .species
        .par_iter()
        .with_min_len(min_grain)
        .map(|sp| {
            let tuple = winning.tuple_slice(sp.tuple_idx);
            let mut member_seq_ids = Vec::with_capacity(chains.len());
            let mut header_parts = Vec::with_capacity(chains.len());
            let total_q_len: usize = chains.iter().map(|c| c.residues.len()).sum();
            let mut concat_a3m = Vec::with_capacity(total_q_len + chains.len() * 8);

            for (chain_idx, cand) in tuple.iter().enumerate() {
                let meta: RawClusterMeta = view.cluster_meta(cand.cluster_id).ok_or_else(|| {
                    anyhow::anyhow!("ClusterId {} out of bounds", cand.cluster_id.get())
                })?;
                let (profile, q_to_c, block_bytes) = cluster_cache
                    .get(&(chain_idx, cand.cluster_id))
                    .ok_or_else(|| anyhow::anyhow!("Missing cached cluster state"))?;

                let q_res = chains[chain_idx].residues;
                let tctx = TransitiveQueryContext {
                    meta: &meta,
                    profile,
                    query: q_res,
                    q_to_c,
                    block_bytes,
                };
                reader.project_member_to_query_a3m_into(
                    &tctx,
                    cand.seq_id,
                    None,
                    &mut concat_a3m,
                )?;
                member_seq_ids.push(cand.seq_id);
                let part_hdr = reader.format_member_a3m_header(cand.seq_id, header_format);
                let token = part_hdr.split_whitespace().next().unwrap_or(&part_hdr);
                header_parts.push(token.to_owned());
            }

            let header = format!("{}\tTaxID={}", header_parts.join("\t"), sp.tax_id.get());
            Ok(PairedOrthologRow {
                tax_id: sp.tax_id,
                member_seq_ids: member_seq_ids.into_boxed_slice(),
                mean_pct_id: Percentage::new(sp.mean_pct_id).unwrap_or(Percentage::FULL),
                header,
                concatenated_a3m_ascii: concat_a3m,
            })
        })
        .collect()
}

fn build_multimer_cardinality_header(chains: &[ChainQuery<'_>]) -> String {
    let lengths: Vec<String> = chains
        .iter()
        .map(|c| c.residues.len().to_string())
        .collect();
    let ones: Vec<&str> = chains.iter().map(|_| "1").collect();
    format!("#{}\t{}", lengths.join(","), ones.join(","))
}

fn build_multimer_padded_query_rows(
    chains: &[ChainQuery<'_>],
    total_len: usize,
) -> Vec<(String, Vec<u8>)> {
    let mut rows = Vec::with_capacity(chains.len());
    let mut prefix_pad = 0usize;
    for (idx, chain) in chains.iter().enumerate() {
        let len = chain.residues.len();
        let suffix_pad = total_len.saturating_sub(prefix_pad + len);
        let mut padded = Vec::with_capacity(total_len);
        padded.resize(prefix_pad, b'-');
        for &r in chain.residues {
            padded.push(r.to_ascii_upper());
        }
        padded.resize(total_len, b'-');
        debug_assert_eq!(padded.len(), prefix_pad + len + suffix_pad);
        let hdr = if chain.header.is_empty() {
            format!("{}", 101 + idx)
        } else {
            chain.header.to_owned()
        };
        rows.push((hdr, padded));
        prefix_pad += len;
    }
    rows
}

fn append_winning_paralog_tuple(
    tax_id: TaxId,
    chain_lists: &[&[ChainTaxCandidate]],
    strategy: ParalogPairingStrategy,
    winning: &mut WinningParalogSet,
) {
    let Some(&first_list) = chain_lists.first() else {
        return;
    };
    let Some(&first_seed) = first_list.first() else {
        return;
    };
    if chain_lists.iter().any(|l| l.is_empty()) {
        return;
    }
    let num_chains = chain_lists.len();
    let mut chosen = [first_seed; MAX_COLABFOLD_CHAINS];

    let selected_sum_pct = match strategy {
        ParalogPairingStrategy::BestIdentity => {
            select_best_identity_paralog_tuple(chain_lists, &mut chosen[..num_chains])
        }
        ParalogPairingStrategy::OperonProximity { max_rank_delta } => {
            select_operon_proximity_paralog_tuple(
                chain_lists,
                max_rank_delta.get(),
                first_seed,
                &mut chosen[..num_chains],
            )
        }
    };

    if let Some(sum_pct) = selected_sum_pct {
        let n_chains = u32::try_from(num_chains).unwrap_or(1).max(1);
        let mean_pct = u8::try_from(sum_pct / n_chains).unwrap_or(100);
        winning.push_tuple(tax_id, mean_pct, &chosen[..num_chains]);
    }
}

fn select_best_identity_paralog_tuple(
    chain_lists: &[&[ChainTaxCandidate]],
    chosen: &mut [ChainTaxCandidate],
) -> Option<u32> {
    let mut sum_pct = 0u32;
    let mut prev_rank: Option<u32> = None;
    for (chain_idx, &list) in chain_lists.iter().enumerate() {
        let best = list
            .iter()
            .copied()
            .filter(|c| {
                !chosen[..chain_idx]
                    .iter()
                    .any(|assigned| assigned.seq_id == c.seq_id)
            })
            .max_by(|a, b| {
                let dist_a = prev_rank.map_or(0, |pr| a.acc_rank.abs_diff(pr));
                let dist_b = prev_rank.map_or(0, |pr| b.acc_rank.abs_diff(pr));
                a.pct_id
                    .cmp(&b.pct_id)
                    .then_with(|| dist_b.cmp(&dist_a))
                    .then_with(|| b.seq_id.get().cmp(&a.seq_id.get()))
            })?;
        sum_pct += u32::from(best.pct_id);
        prev_rank = Some(best.acc_rank);
        chosen[chain_idx] = best;
    }
    Some(sum_pct)
}

fn select_operon_proximity_paralog_tuple(
    chain_lists: &[&[ChainTaxCandidate]],
    max_delta: u32,
    first_seed: ChainTaxCandidate,
    chosen: &mut [ChainTaxCandidate],
) -> Option<u32> {
    let num_chains = chain_lists.len();
    let mut best_scores: Option<(u64, u32)> = None;
    let mut current = [first_seed; MAX_COLABFOLD_CHAINS];

    for &seed in chain_lists[0] {
        current[0] = seed;
        let mut total_rank_span = 0u64;
        let mut sum_pct = u32::from(seed.pct_id);
        let mut prev_rank = seed.acc_rank;
        let mut valid = true;

        for (chain_idx, &next_list) in chain_lists[1..].iter().enumerate() {
            let next_cand = next_list
                .iter()
                .copied()
                .filter(|c| {
                    !current[..=chain_idx]
                        .iter()
                        .any(|assigned| assigned.seq_id == c.seq_id)
                })
                .filter(|c| c.acc_rank.abs_diff(prev_rank) <= max_delta)
                .min_by(|a, b| {
                    a.acc_rank
                        .abs_diff(prev_rank)
                        .cmp(&b.acc_rank.abs_diff(prev_rank))
                        .then_with(|| b.pct_id.cmp(&a.pct_id))
                        .then_with(|| a.seq_id.get().cmp(&b.seq_id.get()))
                });
            if let Some(c) = next_cand {
                total_rank_span += u64::from(c.acc_rank.abs_diff(prev_rank));
                sum_pct += u32::from(c.pct_id);
                prev_rank = c.acc_rank;
                current[chain_idx + 1] = c;
            } else {
                valid = false;
                break;
            }
        }

        if valid {
            let should_replace = match best_scores {
                None => true,
                Some((best_span, best_sum_pct)) => {
                    total_rank_span < best_span
                        || (total_rank_span == best_span && sum_pct > best_sum_pct)
                }
            };
            if should_replace {
                best_scores = Some((total_rank_span, sum_pct));
                chosen.copy_from_slice(&current[..num_chains]);
            }
        }
    }

    best_scores.map(|(_, sum_pct)| sum_pct)
}

/// Named file entry inside an in-memory `ColabFold` `.tar.gz` result bundle.
#[derive(Clone, Debug)]
pub struct TarArchiveEntry<'a> {
    pub filename: &'a str,
    pub payload: &'a [u8],
}

/// Builds an in-memory POSIX USTAR `.tar.gz` archive containing `entries` (`uniref.a3m`, `pair.a3m`,
/// `pdb70.m8`, etc.) using `flate2::write::GzEncoder` with zero disk I/O.
pub fn build_colabfold_tar_gz(entries: &[TarArchiveEntry<'_>]) -> anyhow::Result<Bytes> {
    let mut encoder = GzEncoder::new(Vec::with_capacity(4096), Compression::fast());

    for entry in entries {
        let name_bytes = entry.filename.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() > 99 {
            anyhow::bail!(
                "USTAR filename '{}' out of bounds (1..=99 bytes)",
                entry.filename
            );
        }

        let mut header = [0u8; 512];
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        // Mode: 0000644\0
        header[100..108].copy_from_slice(b"0000644\0");
        // UID & GID: 0000000\0
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        // File size in 11-digit octal + NUL at [124..136]
        let size_octal = format!("{:011o}\0", entry.payload.len());
        header[124..136].copy_from_slice(size_octal.as_bytes());
        // Mtime in 11-digit octal + NUL at [136..148]
        header[136..148].copy_from_slice(b"14712200000\0");
        // Checksum placeholder: 8 spaces at [148..156]
        header[148..156].copy_from_slice(b"        ");
        // Typeflag '0' (regular file)
        header[156] = b'0';
        // USTAR magic "ustar\0" + version "00"
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");

        let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        let chk_octal = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(chk_octal.as_bytes());

        encoder.write_all(&header)?;
        encoder.write_all(entry.payload)?;

        let rem = entry.payload.len() % 512;
        if rem != 0 {
            let pad = [0u8; 512];
            encoder.write_all(&pad[..512 - rem])?;
        }
    }

    // End-of-archive marker: two 512-byte zero blocks
    let eof_blocks = [0u8; 1024];
    encoder.write_all(&eof_blocks)?;
    let compressed = encoder.finish()?;
    Ok(Bytes::from(compressed))
}

#[cfg(test)]
mod tests {
    use super::{
        ChainTaxCandidate, ParalogPairingStrategy, WinningParalogSet, append_winning_paralog_tuple,
    };
    use pvault_core::types::{ClusterId, SeqId, TaxId};
    use std::num::NonZeroU32;

    #[test]
    fn test_operon_proximity_cross_chain_seq_id_deduplication_across_three_chains() {
        let cid = ClusterId::new(0).unwrap();
        let tid = TaxId::new(562).unwrap();
        let c0 = [ChainTaxCandidate {
            seq_id: SeqId::new(10).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            acc_rank: 100,
        }];
        // Chain 1 picks SeqId(11) at rank 101
        let c1 = [ChainTaxCandidate {
            seq_id: SeqId::new(11).unwrap(),
            cluster_id: cid,
            pct_id: 88,
            acc_rank: 101,
        }];
        // Chain 2 has both SeqId(11) at rank 101 (already used by Chain 1!) and SeqId(12) at rank 102
        let c2 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(11).unwrap(),
                cluster_id: cid,
                pct_id: 95,
                acc_rank: 101,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(12).unwrap(),
                cluster_id: cid,
                pct_id: 85,
                acc_rank: 102,
            },
        ];

        let lists: [&[ChainTaxCandidate]; 3] = [&c0, &c1, &c2];
        let mut winning = WinningParalogSet::new(3);
        append_winning_paralog_tuple(
            tid,
            &lists,
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).unwrap(),
            },
            &mut winning,
        );

        assert_eq!(winning.species.len(), 1);
        let tuple = winning.tuple_slice(0);
        assert_eq!(tuple[0].seq_id.get(), 10);
        assert_eq!(tuple[1].seq_id.get(), 11);
        assert_eq!(
            tuple[2].seq_id.get(),
            12,
            "Chain 2 must not reuse SeqId(11) already assigned to Chain 1"
        );
    }

    #[test]
    fn test_best_identity_ranks_purely_by_pct_id_then_reverse_dist_without_operon_bonus() {
        let cid = ClusterId::new(0).unwrap();
        let tid = TaxId::new(9606).unwrap();
        let c0 = [ChainTaxCandidate {
            seq_id: SeqId::new(1).unwrap(),
            cluster_id: cid,
            pct_id: 95,
            acc_rank: 100,
        }];
        // SeqId(2) is operon-proximal (acc_rank 101, dist 1) with pct_id 80;
        // SeqId(3) is distant (acc_rank 500, dist 400) with pct_id 83.
        // Without the old +5 operon bonus, SeqId(3) (83% > 80%) must win under BestIdentity.
        let c1 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(2).unwrap(),
                cluster_id: cid,
                pct_id: 80,
                acc_rank: 101,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(3).unwrap(),
                cluster_id: cid,
                pct_id: 83,
                acc_rank: 500,
            },
        ];
        // On a tie in pct_id (both 84%), closer rank distance to Chain 1's rank (500) wins (SeqId(4) at 502 vs SeqId(5) at 900),
        // while SeqId(3) (already used by Chain 1 with 90%) is excluded by cross-chain deduplication.
        let c2 = [
            ChainTaxCandidate {
                seq_id: SeqId::new(3).unwrap(),
                cluster_id: cid,
                pct_id: 90,
                acc_rank: 500,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(4).unwrap(),
                cluster_id: cid,
                pct_id: 84,
                acc_rank: 502,
            },
            ChainTaxCandidate {
                seq_id: SeqId::new(5).unwrap(),
                cluster_id: cid,
                pct_id: 84,
                acc_rank: 900,
            },
        ];

        let lists: [&[ChainTaxCandidate]; 3] = [&c0, &c1, &c2];
        let mut winning = WinningParalogSet::new(3);
        append_winning_paralog_tuple(
            tid,
            &lists,
            ParalogPairingStrategy::BestIdentity,
            &mut winning,
        );

        assert_eq!(winning.species.len(), 1);
        let tuple = winning.tuple_slice(0);
        assert_eq!(tuple[0].seq_id.get(), 1);
        assert_eq!(tuple[1].seq_id.get(), 3);
        assert_eq!(tuple[2].seq_id.get(), 4);
    }
}
