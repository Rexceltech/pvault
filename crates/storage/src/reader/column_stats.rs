//! Stratified `64 × 64` Cache-Line Block Sampler for [`VaultColumnStats`] and [`P3dColumnStats`]
//! (`pvault_storage::reader::column_stats`, `RM-95` / `INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).

use pvault_core::biophysics::{SoaBiophysView, member_mw_deca_da};
use pvault_core::column_stats::{
    ColumnCdf256, P3dColumnStats, VaultColumnStats, quantize_cluster_size_bin,
    quantize_mw_deca_bin, quantize_resolution_bin, quantize_seq_len_bin, stratified_block64_ranges,
};
use pvault_core::types::{
    BiophysicsColumnId, RawClusterMeta, RawMemberDeltaEntry, Structure3dColumnId,
};

use crate::format::PinnedIndexView;
use crate::p3d::P3dPinnedIndexView;

/// Builds [`VaultColumnStats`] over `view` in `< 250 µs` by sampling up to `64` evenly spaced
/// 64-element cache-line blocks (`<= 4,096` rows) across `SoaBiophysView`, `SeqDir`, and `ClusterDir`
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).
#[must_use]
pub fn build_vault_column_stats(view: &PinnedIndexView<'_>) -> VaultColumnStats {
    let seq_lens = view.seq_dir().seq_lens();
    let num_seqs = seq_lens.len();
    if num_seqs == 0 {
        return VaultColumnStats::empty();
    }

    let mut stats = VaultColumnStats::empty();

    // 1. Sequence lengths (`seq_lens: &[u16]`)
    let mut len_hist = [0u16; 256];
    for range in stratified_block64_ranges(num_seqs) {
        for &len in &seq_lens[range] {
            let bin = quantize_seq_len_bin(len) as usize;
            len_hist[bin] = len_hist[bin].saturating_add(1);
        }
    }
    stats.seq_len_cdf = ColumnCdf256::from_histogram(&len_hist);

    // 2. Sequence biophysics (`SoaBiophysView` 14 columns + `mw_deca` + cluster zones)
    if let Some(soa) = view.soa_biophys() {
        sample_soa_biophys_columns(&soa, seq_lens, &mut stats);
    }

    // 3. Cluster sizes (`ClusterDir` `member_count`)
    sample_cluster_sizes(view.clusters(), &mut stats);

    // 4. Non-centroid member identity & coverage (`SeqDir` `member_deltas`)
    sample_member_deltas(view.seq_dir().member_deltas(), &mut stats);

    stats
}

fn sample_soa_biophys_columns(
    soa: &SoaBiophysView<'_>,
    seq_lens: &[u16],
    stats: &mut VaultColumnStats,
) {
    let num_seqs = soa.num_seqs().min(seq_lens.len());
    for col_id in BiophysicsColumnId::ALL {
        let col_slice = soa.column(col_id);
        if col_slice.len() < num_seqs {
            continue;
        }
        let mut hist = [0u16; 256];
        for range in stratified_block64_ranges(num_seqs) {
            for &b in &col_slice[range] {
                hist[b as usize] = hist[b as usize].saturating_add(1);
            }
        }
        stats.biophys_cdf[col_id.as_usize()] = ColumnCdf256::from_histogram(&hist);
    }

    let mass_col = soa.column(BiophysicsColumnId::MeanResidueMass);
    if mass_col.len() >= num_seqs {
        let mut mw_hist = [0u16; 256];
        for range in stratified_block64_ranges(num_seqs) {
            for idx in range {
                let mw_deca = member_mw_deca_da(seq_lens[idx], mass_col[idx]);
                let bin = quantize_mw_deca_bin(mw_deca) as usize;
                mw_hist[bin] = mw_hist[bin].saturating_add(1);
            }
        }
        stats.mw_deca_cdf = ColumnCdf256::from_histogram(&mw_hist);
    }
}

fn sample_cluster_sizes(clusters: &[RawClusterMeta], stats: &mut VaultColumnStats) {
    if clusters.is_empty() {
        return;
    }
    let mut size_hist = [0u16; 256];
    for range in stratified_block64_ranges(clusters.len()) {
        for cmeta in &clusters[range] {
            let bin = quantize_cluster_size_bin(cmeta.member_count) as usize;
            size_hist[bin] = size_hist[bin].saturating_add(1);
        }
    }
    stats.cluster_size_cdf = ColumnCdf256::from_histogram(&size_hist);
}

fn sample_member_deltas(deltas: &[RawMemberDeltaEntry], stats: &mut VaultColumnStats) {
    if deltas.is_empty() {
        return;
    }
    let mut pct_hist = [0u16; 256];
    let mut cov_hist = [0u16; 256];
    for range in stratified_block64_ranges(deltas.len()) {
        for entry in &deltas[range] {
            pct_hist[entry.pct_id_to_centroid as usize] =
                pct_hist[entry.pct_id_to_centroid as usize].saturating_add(1);
            cov_hist[entry.cov_to_centroid as usize] =
                cov_hist[entry.cov_to_centroid as usize].saturating_add(1);
        }
    }
    stats.pct_id_cdf = ColumnCdf256::from_histogram(&pct_hist);
    stats.cov_cdf = ColumnCdf256::from_histogram(&cov_hist);
}

/// Builds [`P3dColumnStats`] over `.p3d` `view` in `< 100 µs` by sampling up to `64` evenly spaced
/// 64-element blocks across `SoaStructure3dView` and `chains` (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).
#[must_use]
pub fn build_p3d_column_stats(view: &P3dPinnedIndexView<'_>) -> P3dColumnStats {
    let chains = view.chains();
    let num_chains = chains.len();
    if num_chains == 0 {
        return P3dColumnStats::empty();
    }

    let mut stats = P3dColumnStats::empty();
    let soa = view.soa_3d();

    // 1. 7 u8 SoA columns (`MeanPlddt`, `MinPlddt`, `SourceKind`, `HelixPct`, `SheetPct`, `CoilPct`, `LicenseKind`)
    for col_id in Structure3dColumnId::ALL {
        let mut hist = [0u16; 256];
        if col_id == Structure3dColumnId::LicenseKind && !soa.has_explicit_license_column() {
            for range in stratified_block64_ranges(num_chains) {
                for idx in range {
                    let b = soa.license_kind_raw(idx);
                    hist[b as usize] = hist[b as usize].saturating_add(1);
                }
            }
        } else {
            let col_slice = soa.u8_column(col_id);
            if col_slice.len() < num_chains {
                continue;
            }
            for range in stratified_block64_ranges(num_chains) {
                for &b in &col_slice[range] {
                    hist[b as usize] = hist[b as usize].saturating_add(1);
                }
            }
        }
        stats.u8_col_cdf[col_id.as_usize()] = ColumnCdf256::from_histogram(&hist);
    }

    // 2. Resolution (`resolution_hundredths`), Conformation count (`conf_count`), and Chain length (`span_len`)
    let mut res_hist = [0u16; 256];
    let mut conf_hist = [0u16; 256];
    let mut len_hist = [0u16; 256];
    for range in stratified_block64_ranges(num_chains) {
        for idx in range {
            let res_bin = quantize_resolution_bin(soa.resolution_hundredths_at(idx)) as usize;
            res_hist[res_bin] = res_hist[res_bin].saturating_add(1);

            let conf = soa.conf_count(idx).min(255) as usize;
            conf_hist[conf] = conf_hist[conf].saturating_add(1);

            let len_bin = quantize_seq_len_bin(chains[idx].span_len) as usize;
            len_hist[len_bin] = len_hist[len_bin].saturating_add(1);
        }
    }
    stats.resolution_cdf = ColumnCdf256::from_histogram(&res_hist);
    stats.conf_count_cdf = ColumnCdf256::from_histogram(&conf_hist);
    stats.chain_len_cdf = ColumnCdf256::from_histogram(&len_hist);

    stats
}
