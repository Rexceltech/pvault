//! Stratified `64 × 64` Cache-Line Block Sampler for [`VaultColumnStats`] and [`P3dColumnStats`]
//! (`pvault_storage::reader::column_stats`, `RM-95` / `INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).

use pvault_core::biophysics::{SoaBiophysView, member_mw_deca_da};
use pvault_core::column_stats::{
    ColumnCdf256, P3dColumnStats, VaultColumnStats, quantize_cluster_size_bin,
    quantize_mw_deca_bin, quantize_resolution_bin, quantize_seq_len_bin, stratified_block64_ranges,
};
use pvault_core::types::{BiophysicsColumnId, Structure3dColumnId};

use crate::format::{ClusterDirView, PinnedIndexView, SeqDirView};
use crate::p3d::P3dPinnedIndexView;

/// Builds [`VaultColumnStats`] over `view` in `< 250 µs` by sampling up to `64` evenly spaced
/// 64-element cache-line blocks (`<= 4,096` rows) across `SoaBiophysView`, `SeqDir`, and `ClusterDir`
/// (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).
#[must_use]
pub fn build_vault_column_stats(view: &PinnedIndexView<'_>) -> VaultColumnStats {
    if let Some(soa) = view.soa_biophys()
        && let Some(stats) = soa.column_stats()
    {
        return *stats;
    }
    let seq_lens = view.seq_dir().seq_lens();
    let num_seqs = seq_lens.len();
    if num_seqs == 0 {
        return VaultColumnStats::empty();
    }

    let mut stats = VaultColumnStats::empty();
    let clusters = view.clusters();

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
        sample_soa_biophys_columns(&soa, seq_lens, clusters.seq_offsets(), &mut stats);
    }

    // 3. Cluster sizes (`ClusterDir` `member_count`)
    sample_cluster_sizes(clusters, &mut stats);

    // 4. Non-centroid member identity & coverage (`SeqDir` planar `member_pct_id` / `member_cov`)
    sample_member_deltas(view.seq_dir(), &mut stats);

    stats
}

fn sample_soa_biophys_columns(
    soa: &SoaBiophysView<'_>,
    seq_lens: &[u16],
    cluster_seq_offsets: &[u32],
    stats: &mut VaultColumnStats,
) {
    let num_seqs = soa.num_seqs().min(seq_lens.len());
    let num_multi = soa.num_multi_clusters();
    for col_id in BiophysicsColumnId::ALL {
        if col_id == BiophysicsColumnId::MeanResidueMass {
            continue;
        }
        let col_idx = col_id.as_usize();
        let col_slice = soa.column(col_id);
        if col_slice.len() >= num_seqs {
            let mut hist = [0u16; 256];
            for range in stratified_block64_ranges(num_seqs) {
                for &b in &col_slice[range] {
                    hist[b as usize] = hist[b as usize].saturating_add(1);
                }
            }
            stats.biophys_cdf[col_idx] = ColumnCdf256::from_histogram(&hist);
        }
        if num_multi > 0 {
            let z_min = soa.zone_min_col(col_id);
            let z_max = soa.zone_max_col(col_id);
            if z_min.len() >= num_multi && z_max.len() >= num_multi {
                let mut min_hist = [0u16; 256];
                let mut max_hist = [0u16; 256];
                for range in stratified_block64_ranges(num_multi) {
                    for (&lo, &hi) in z_min[range.clone()].iter().zip(z_max[range].iter()) {
                        min_hist[lo as usize] = min_hist[lo as usize].saturating_add(1);
                        max_hist[hi as usize] = max_hist[hi as usize].saturating_add(1);
                    }
                }
                stats.zone_min_cdf[col_idx] = ColumnCdf256::from_histogram(&min_hist);
                stats.zone_max_cdf[col_idx] = ColumnCdf256::from_histogram(&max_hist);
            }
        }
    }

    let mut mass_hist = [0u16; 256];
    let mut mw_hist = [0u16; 256];
    for range in stratified_block64_ranges(num_seqs) {
        for idx in range {
            let mass_q = soa.mean_res_mass_q_at(idx, cluster_seq_offsets);
            mass_hist[mass_q as usize] = mass_hist[mass_q as usize].saturating_add(1);
            let mw_deca = member_mw_deca_da(seq_lens[idx], mass_q);
            let bin = quantize_mw_deca_bin(mw_deca) as usize;
            mw_hist[bin] = mw_hist[bin].saturating_add(1);
        }
    }
    stats.biophys_cdf[BiophysicsColumnId::MeanResidueMass.as_usize()] =
        ColumnCdf256::from_histogram(&mass_hist);
    stats.mw_deca_cdf = ColumnCdf256::from_histogram(&mw_hist);
}

fn sample_cluster_sizes(clusters: ClusterDirView<'_>, stats: &mut VaultColumnStats) {
    if clusters.is_empty() {
        return;
    }
    let seq_offsets = clusters.seq_offsets();
    let mut size_hist = [0u16; 256];
    for range in stratified_block64_ranges(clusters.len()) {
        for c_idx in range {
            let member_count = seq_offsets[c_idx + 1] - seq_offsets[c_idx];
            let bin = quantize_cluster_size_bin(member_count) as usize;
            size_hist[bin] = size_hist[bin].saturating_add(1);
        }
    }
    stats.cluster_size_cdf = ColumnCdf256::from_histogram(&size_hist);
}

fn sample_member_deltas(seq_dir: SeqDirView<'_>, stats: &mut VaultColumnStats) {
    let pct_col = seq_dir.member_pct_id();
    let cov_col = seq_dir.member_cov();
    let len = pct_col.len().min(cov_col.len());
    if len == 0 {
        return;
    }
    let mut pct_hist = [0u16; 256];
    let mut cov_hist = [0u16; 256];
    for range in stratified_block64_ranges(len) {
        for (&pct, &cov) in pct_col[range.clone()].iter().zip(cov_col[range].iter()) {
            pct_hist[pct as usize] = pct_hist[pct as usize].saturating_add(1);
            cov_hist[cov as usize] = cov_hist[cov as usize].saturating_add(1);
        }
    }
    stats.pct_id_cdf = ColumnCdf256::from_histogram(&pct_hist);
    stats.cov_cdf = ColumnCdf256::from_histogram(&cov_hist);
}

/// Builds [`P3dColumnStats`] over `.p3d` `view` in `< 100 µs` by sampling up to `64` evenly spaced
/// 64-element blocks across `SoaStructure3dView` and `chains` (`INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).
#[must_use]
pub fn build_p3d_column_stats(view: &P3dPinnedIndexView<'_>) -> P3dColumnStats {
    if let Some(stats) = view.soa_3d().column_stats() {
        return *stats;
    }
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

#[cfg(test)]
mod tests {
    use crate::backend::LocalMmapStorage;
    use crate::format::RawVaultColumnStats;
    use crate::p3d::format::{P3dChainInput, RawP3dColumnStats};
    use crate::p3d::reader::StructureVaultReader;
    use crate::p3d::writer::StructureVaultWriter;
    use crate::reader::VaultReader;
    use crate::writer::{IngestCluster, IngestMember, VaultWriter};
    use core::num::NonZeroU16;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        MemberPos, Residue, ResidueSpan, StructureSource, TaxId, TopologyMode,
    };

    #[test]
    fn test_rm95_persisted_zero_copy_column_stats_pvault_and_p3d() -> anyhow::Result<()> {
        assert_eq!(core::mem::size_of::<RawVaultColumnStats>(), 26_240);
        assert_eq!(core::mem::align_of::<RawVaultColumnStats>(), 64);
        assert_eq!(core::mem::size_of::<RawP3dColumnStats>(), 5_184);
        assert_eq!(core::mem::align_of::<RawP3dColumnStats>(), 64);

        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("test_rm95.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        let centroid: Vec<Residue> = b"ACDEF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        writer.add_cluster(IngestCluster {
            family_accession: "PF00001".to_string(),
            family_id_name: "7tm_1".to_string(),
            centroid: centroid.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                "P001_HUMAN".to_string(),
                "OS=Homo sapiens OX=9606".to_string(),
                TaxId::new(9606),
                5,
            )],
        })?;
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let biophys_view = reader
            .index_view()
            .biophys_index()
            .soa()
            .expect("biophys_index present");
        let zc_stats = biophys_view
            .column_stats()
            .expect("zero-copy VaultColumnStats persisted in Section 6");
        assert_eq!(zc_stats.seq_len_cdf.sample_count(), 1);
        assert_eq!(reader.column_stats().seq_len_cdf.sample_count(), 1);

        let iters = 100_000u128;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            std::hint::black_box(biophys_view.column_stats());
        }
        let zc_ps_per_call = (t0.elapsed().as_nanos() * 1_000) / iters;
        let idx_view = reader.index_view();
        let t1 = std::time::Instant::now();
        for _ in 0..1_000u128 {
            std::hint::black_box(super::build_vault_column_stats(&idx_view));
        }
        let legacy_ns_per_call = t1.elapsed().as_nanos() / 1_000;
        println!(
            "[BENCH RM-95] zero-copy column_stats(): {zc_ps_per_call} ps/call vs legacy block-sample: {legacy_ns_per_call} ns/call"
        );

        let p3d_path = tmp.path().join("test_rm95.p3d");
        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(tmp.path());
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); centroid.len()];
        let atoms = synthesize_ideal_backbone(&centroid, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&centroid, &atoms, None)?;
        let span = ResidueSpan {
            start: MemberPos(0),
            len: NonZeroU16::new(5).expect("len 5"),
        };
        p3d_writer.add_chain(P3dChainInput {
            accession: "AF-P001-F1".to_string(),
            secondary_accession: Some("P001_HUMAN".to_string()),
            description: "Synthetic structure".to_string(),
            tax_id: TaxId::new(9606),
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            mean_plddt: 92,
            residues: centroid,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        p3d_writer.finish(&p3d_path)?;

        let p3d_reader = StructureVaultReader::open_path(&p3d_path)?;
        let zc_p3d_stats = p3d_reader
            .index_view()
            .soa_3d()
            .column_stats()
            .expect("zero-copy P3dColumnStats persisted in Section 4");
        assert_eq!(zc_p3d_stats.chain_len_cdf.sample_count(), 1);
        assert_eq!(p3d_reader.column_stats().chain_len_cdf.sample_count(), 1);
        Ok(())
    }
}
