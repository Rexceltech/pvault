//! Taxonomic/operon multimer pairing (`pair.a3m`) and in-memory POSIX USTAR `.tar.gz` archive builder.

use super::{
    ChainQuery, MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_MSA_ROWS, MAX_COLABFOLD_QUERY_RESIDUES,
    PairedMsaQuery, PairedOrthologRow, ParalogPairingStrategy, SynthesizedPairedMsa,
};
use crate::backend::VaultStorage;
use crate::reader::export::VaultExportExt;
use crate::reader::search::VaultSearchExt;
use crate::reader::{CentroidProfile, MsaHeaderFormat, VaultReader};
use bytes::Bytes;
use flate2::Compression;
use flate2::write::GzEncoder;
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{ClusterId, Percentage, RawClusterMeta, SeqId, SequenceDelta, TaxId};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;

/// Candidate homolog metadata gathered before rANS decoding during multimer pairing.
#[derive(Copy, Clone, Debug)]
struct ChainTaxCandidate {
    seq_id: SeqId,
    cluster_id: ClusterId,
    pct_id: u8,
    acc_rank: u32,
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
    let use_operon = matches!(
        query.strategy,
        ParalogPairingStrategy::OperonProximity { .. }
    );

    // Stage 1: For each chain, gather pre-decode candidates grouped by TaxId (excluding TaxId == None/0).
    let mut per_chain_tax_map: Vec<BTreeMap<TaxId, Vec<ChainTaxCandidate>>> =
        Vec::with_capacity(chains.len());

    for chain in chains {
        let mut hits = reader.search_homologous_clusters(
            chain.residues,
            query.min_centroid_pct_id.get(),
            None,
        );
        hits.truncate(usize::from(query.max_clusters_per_chain.get()));

        let mut tax_map: BTreeMap<TaxId, Vec<ChainTaxCandidate>> = BTreeMap::new();
        for hit in &hits {
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            for raw_id in meta.seq_id_range() {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some(tax_id) = meta_index.seq_tax_id(seq_id) else {
                    continue;
                };
                let Some(entry) = view.seq_entry(seq_id) else {
                    continue;
                };
                let acc_rank = if use_operon {
                    meta_index.accession_rank(seq_id).unwrap_or(raw_id)
                } else {
                    raw_id
                };
                tax_map.entry(tax_id).or_default().push(ChainTaxCandidate {
                    seq_id,
                    cluster_id: hit.cluster_id,
                    pct_id: entry.pct_id_to_centroid,
                    acc_rank,
                });
            }
        }
        per_chain_tax_map.push(tax_map);
    }

    // Stage 2: Intersect TaxIds present in all M chains and pick the winning paralog tuple per species.
    let mut winning_tuples: Vec<(TaxId, u8, Vec<ChainTaxCandidate>)> = Vec::new();
    if let Some((first_map, rest_maps)) = per_chain_tax_map.split_first() {
        for (&tax_id, first_cands) in first_map {
            if !rest_maps.iter().all(|m| m.contains_key(&tax_id)) {
                continue;
            }
            let mut chain_lists: Vec<&[ChainTaxCandidate]> = Vec::with_capacity(chains.len());
            chain_lists.push(first_cands.as_slice());
            for m in rest_maps {
                if let Some(cands) = m.get(&tax_id) {
                    chain_lists.push(cands.as_slice());
                }
            }
            if let Some((mean_pct_id, chosen)) = select_paralog_tuple(&chain_lists, query.strategy)
            {
                winning_tuples.push((tax_id, mean_pct_id, chosen));
            }
        }
    }

    // Sort winning species tuples by descending mean_pct_id, then ascending TaxId for determinism.
    winning_tuples.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let cap = query.max_paired_rows.get().min(MAX_COLABFOLD_MSA_ROWS) as usize;
    winning_tuples.truncate(cap);

    if winning_tuples.is_empty() {
        return Ok(SynthesizedPairedMsa {
            cardinality_header,
            chain_query_rows,
            rows: Vec::new(),
        });
    }

    // Stage 3: Fetch and align only the needed (chain_idx, cluster_id) pairs and decode only the winning SeqIds!
    let rows = decode_winning_paired_rows(reader, chains, &winning_tuples, query.header_format)?;

    Ok(SynthesizedPairedMsa {
        cardinality_header,
        chain_query_rows,
        rows,
    })
}

fn decode_winning_paired_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    chains: &[ChainQuery<'_>],
    winning_tuples: &[(TaxId, u8, Vec<ChainTaxCandidate>)],
    header_format: MsaHeaderFormat,
) -> anyhow::Result<Vec<PairedOrthologRow>> {
    type CachedClusterState = (CentroidProfile, SequenceDelta, Bytes);
    if winning_tuples.is_empty() {
        return Ok(Vec::new());
    }
    let view = reader.index_view();

    // Stage 3a: Deduplicate unique (chain_idx, ClusterId) keys and build their
    // (CentroidProfile, SequenceDelta Q_m -> C_k, Bytes block) cache in parallel.
    let mut unique_keys: Vec<(usize, ClusterId)> = Vec::new();
    let mut seen_keys: HashSet<(usize, ClusterId)> = HashSet::new();
    for (_, _, tuple) in winning_tuples {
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

    winning_tuples
        .par_iter()
        .with_min_len(min_grain)
        .map(|(tax_id, mean_pct, tuple)| {
            let mut member_seq_ids = Vec::with_capacity(chains.len());
            let mut header_parts = Vec::with_capacity(chains.len());
            let mut concat_a3m = Vec::new();

            for (chain_idx, cand) in tuple.iter().enumerate() {
                let meta: &RawClusterMeta =
                    view.cluster_meta(cand.cluster_id).ok_or_else(|| {
                        anyhow::anyhow!("ClusterId {} out of bounds", cand.cluster_id.get())
                    })?;
                let (profile, q_to_c, block_bytes) = cluster_cache
                    .get(&(chain_idx, cand.cluster_id))
                    .ok_or_else(|| anyhow::anyhow!("Missing cached cluster state"))?;

                let q_res = chains[chain_idx].residues;
                let part_a3m = reader.project_member_to_query_a3m(
                    meta,
                    cand.seq_id,
                    profile,
                    q_res,
                    q_to_c,
                    block_bytes,
                )?;
                concat_a3m.extend_from_slice(&part_a3m);
                member_seq_ids.push(cand.seq_id);
                let part_hdr = reader.format_member_a3m_header(cand.seq_id, header_format);
                let token = part_hdr.split_whitespace().next().unwrap_or(&part_hdr);
                header_parts.push(token.to_owned());
            }

            let header = format!("{}\tTaxID={}", header_parts.join("\t"), tax_id.get());
            Ok(PairedOrthologRow {
                tax_id: *tax_id,
                member_seq_ids: member_seq_ids.into_boxed_slice(),
                mean_pct_id: Percentage::new(*mean_pct).unwrap_or(Percentage::FULL),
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

fn select_paralog_tuple(
    chain_lists: &[&[ChainTaxCandidate]],
    strategy: ParalogPairingStrategy,
) -> Option<(u8, Vec<ChainTaxCandidate>)> {
    if chain_lists.is_empty() || chain_lists.iter().any(|l| l.is_empty()) {
        return None;
    }

    match strategy {
        ParalogPairingStrategy::BestIdentity => {
            let mut chosen = Vec::with_capacity(chain_lists.len());
            let mut sum_pct = 0u32;
            for list in chain_lists {
                let best = list.iter().copied().max_by(|a, b| {
                    a.pct_id
                        .cmp(&b.pct_id)
                        .then_with(|| b.seq_id.get().cmp(&a.seq_id.get()))
                })?;
                sum_pct += u32::from(best.pct_id);
                chosen.push(best);
            }
            let n_chains = u32::try_from(chain_lists.len()).unwrap_or(1).max(1);
            let mean_pct = u8::try_from(sum_pct / n_chains).unwrap_or(100);
            Some((mean_pct, chosen))
        }
        ParalogPairingStrategy::OperonProximity { max_rank_delta } => {
            let max_delta = max_rank_delta.get();
            let first_list = chain_lists[0];
            let mut best_tuple: Option<(u64, u32, Vec<ChainTaxCandidate>)> = None;

            for &seed in first_list {
                let mut current = Vec::with_capacity(chain_lists.len());
                current.push(seed);
                let mut total_rank_span = 0u64;
                let mut sum_pct = u32::from(seed.pct_id);
                let mut prev_rank = seed.acc_rank;
                let mut valid = true;

                for &next_list in &chain_lists[1..] {
                    let next_cand = next_list
                        .iter()
                        .copied()
                        .filter(|c| c.acc_rank != seed.acc_rank || c.seq_id != seed.seq_id)
                        .filter(|c| c.acc_rank.abs_diff(prev_rank) <= max_delta)
                        .min_by(|a, b| {
                            a.acc_rank
                                .abs_diff(prev_rank)
                                .cmp(&b.acc_rank.abs_diff(prev_rank))
                                .then_with(|| b.pct_id.cmp(&a.pct_id))
                        });
                    if let Some(c) = next_cand {
                        total_rank_span += u64::from(c.acc_rank.abs_diff(prev_rank));
                        sum_pct += u32::from(c.pct_id);
                        prev_rank = c.acc_rank;
                        current.push(c);
                    } else {
                        valid = false;
                        break;
                    }
                }

                if valid {
                    let should_replace = match &best_tuple {
                        None => true,
                        Some((best_span, best_sum_pct, _)) => {
                            total_rank_span < *best_span
                                || (total_rank_span == *best_span && sum_pct > *best_sum_pct)
                        }
                    };
                    if should_replace {
                        best_tuple = Some((total_rank_span, sum_pct, current));
                    }
                }
            }

            best_tuple.map(|(_, sum_pct, tuple)| {
                let n_chains = u32::try_from(chain_lists.len()).unwrap_or(1).max(1);
                let mean_pct = u8::try_from(sum_pct / n_chains).unwrap_or(100);
                (mean_pct, tuple)
            })
        }
    }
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
