//! Stratified `64 × 64` Cache-Line Block Sampler for [`VaultColumnStats`] and [`P3dColumnStats`]
//! (`pvault_storage::reader::column_stats`, `RM-95` / `INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1`).

use pvault_core::biophysics::{SoaBiophysView, member_mw_deca_da};
use pvault_core::column_stats::{
    ColumnCdf256, P3dColumnStats, VaultColumnStats, p3d_joint_quality_histogram_bins,
    quantize_cluster_size_bin, quantize_mw_deca_bin, quantize_resolution_bin, quantize_seq_len_bin,
    stratified_block64_ranges,
};
use pvault_core::types::{BiophysicsColumnId, Structure3dColumnId, StructureSource};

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
    let intact_n = u64::from(soa.count_intact_n_in_range(0..num_seqs));
    let intact_c = u64::from(soa.count_intact_c_in_range(0..num_seqs));
    *stats = stats.with_termini_counts(num_seqs as u64, intact_n, intact_c);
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

    // 1. Modality-pure joint-probability quality CDFs (`MeanPlddt`, `MinPlddt`, `mean_bfactor`, `max_bfactor`)
    let mut mean_plddt_hist = [0u16; 256];
    let mut min_plddt_hist = [0u16; 256];
    let mut mean_bfactor_hist = [0u16; 256];
    let mut max_bfactor_hist = [0u16; 256];
    for range in stratified_block64_ranges(num_chains) {
        for idx in range {
            let is_exp = soa
                .source(idx)
                .is_some_and(StructureSource::is_experimental);
            let (mp, mnp, mb, mxb) = p3d_joint_quality_histogram_bins(
                is_exp,
                soa.mean_plddt_q(idx),
                soa.min_plddt_q(idx),
            );
            mean_plddt_hist[usize::from(mp)] = mean_plddt_hist[usize::from(mp)].saturating_add(1);
            min_plddt_hist[usize::from(mnp)] = min_plddt_hist[usize::from(mnp)].saturating_add(1);
            mean_bfactor_hist[usize::from(mb)] =
                mean_bfactor_hist[usize::from(mb)].saturating_add(1);
            max_bfactor_hist[usize::from(mxb)] =
                max_bfactor_hist[usize::from(mxb)].saturating_add(1);
        }
    }
    stats.u8_col_cdf[Structure3dColumnId::MeanPlddt.as_usize()] =
        ColumnCdf256::from_histogram(&mean_plddt_hist);
    stats.u8_col_cdf[Structure3dColumnId::MinPlddt.as_usize()] =
        ColumnCdf256::from_histogram(&min_plddt_hist);
    stats.mean_bfactor_cdf = ColumnCdf256::from_histogram(&mean_bfactor_hist);
    stats.max_bfactor_cdf = ColumnCdf256::from_histogram(&max_bfactor_hist);

    // 2. Remaining u8 SoA columns (`SourceKind`, `HelixPct`, `SheetPct`, `CoilPct`, `LicenseKind`)
    for col_id in Structure3dColumnId::ALL {
        if matches!(
            col_id,
            Structure3dColumnId::MeanPlddt | Structure3dColumnId::MinPlddt
        ) {
            continue;
        }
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
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId, TopologyMode};

    fn write_two_modality_test_p3d(p3d_path: &std::path::Path) -> anyhow::Result<()> {
        let centroid: Vec<Residue> = b"ACDEF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let spool_dir = p3d_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(spool_dir);
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); centroid.len()];
        let atoms = synthesize_ideal_backbone(&centroid, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&centroid, &atoms, None)?;
        let span = CanonicalSpan0::from_raw(0, 5).expect("len 5");
        p3d_writer.add_chain(P3dChainInput {
            accession: "AF-P001-F1".to_string(),
            secondary_accession: Some("P001_HUMAN".to_string()),
            description: "Synthetic structure".to_string(),
            tax_id: TaxId::new(9606),
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 85,
            residues: centroid.clone(),
            states_3di: states_3di.clone(),
            state0_frame: state0_frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        p3d_writer.add_chain(P3dChainInput {
            accession: "1EXP_A".to_string(),
            secondary_accession: Some("P002_HUMAN".to_string()),
            description: "Experimental X-ray structure".to_string(),
            tax_id: TaxId::new(9606),
            span,
            resolution: pvault_core::types::ExperimentalResolution::from_angstroms(1.9),
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 56,
            residues: centroid,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        p3d_writer.finish(p3d_path)
    }

    #[test]
    fn test_rm95_persisted_zero_copy_column_stats_pvault_and_p3d() -> anyhow::Result<()> {
        assert_eq!(core::mem::size_of::<RawVaultColumnStats>(), 26_240);
        assert_eq!(core::mem::align_of::<RawVaultColumnStats>(), 64);
        assert_eq!(core::mem::size_of::<RawP3dColumnStats>(), 6_208);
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
            centroid,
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

        let p3d_path = tmp.path().join("test_rm95.p3d");
        write_two_modality_test_p3d(&p3d_path)?;

        let p3d_reader = StructureVaultReader::open_path(&p3d_path)?;
        let zc_p3d_stats = p3d_reader
            .index_view()
            .soa_3d()
            .column_stats()
            .expect("zero-copy P3dColumnStats persisted in Section 4");
        assert_eq!(zc_p3d_stats.chain_len_cdf.sample_count(), 2);
        assert_eq!(zc_p3d_stats.mean_bfactor_cdf.sample_count(), 2);
        assert_eq!(zc_p3d_stats.max_bfactor_cdf.sample_count(), 2);
        assert_eq!(
            zc_p3d_stats.u8_col_cdf[pvault_core::types::Structure3dColumnId::MeanPlddt.as_usize()]
                .range_survival_permille(80, 100),
            Some(500)
        );
        assert_eq!(
            zc_p3d_stats.mean_bfactor_cdf.range_survival_permille(1, 50),
            Some(500)
        );
        Ok(())
    }

    #[repr(C, align(64))]
    #[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
    struct Block64([u8; 64]);

    #[test]
    fn test_rm120_p3d_column_stats_tail_validation_and_fallback_sampler() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let p3d_path = tmp.path().join("test_rm120_tail.p3d");
        write_two_modality_test_p3d(&p3d_path)?;

        let p3d_reader = StructureVaultReader::open_path(&p3d_path)?;
        let p3d_bytes = std::fs::read(&p3d_path)?;
        let hdr_off = crate::p3d::format::P3D_HEADER_OFFSET;
        let hdr_len = core::mem::size_of::<crate::p3d::format::RawP3dHeader>();
        let hdr: crate::p3d::format::RawP3dHeader =
            *bytemuck::from_bytes(&p3d_bytes[hdr_off..hdr_off + hdr_len]);
        let sec4 = hdr.descriptor(pvault_core::types::P3dSectionKind::ChainMetadataArena);
        let sec4_start = usize::try_from(sec4.offset)?;
        let sec4_len = usize::try_from(sec4.byte_len)?;
        let base_soa_len = sec4_len - core::mem::size_of::<RawP3dColumnStats>();
        let mut aligned_blocks = vec![Block64([0u8; 64]); sec4_len.div_ceil(64) + 4];
        let aligned_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_blocks);
        aligned_bytes[..sec4_len].copy_from_slice(&p3d_bytes[sec4_start..sec4_start + sec4_len]);

        for legacy_tail in [
            0usize,
            pvault_core::types::LEGACY_RAW_P3D_COLUMN_STATS_BYTES,
        ] {
            let trimmed_len = base_soa_len + legacy_tail;
            let legacy_soa = pvault_core::types::SoaStructure3dView::from_bytes(
                &aligned_bytes[..trimmed_len],
                2,
            )
            .expect("legacy 0B and 5184B tails must open cleanly");
            assert!(
                legacy_soa.column_stats().is_none(),
                "pre-rebuild tail {legacy_tail} must trigger fallback sampler"
            );
        }
        assert!(
            pvault_core::types::SoaStructure3dView::from_bytes(
                &aligned_bytes[..base_soa_len + 128],
                2,
            )
            .is_none(),
            "arbitrary corrupted Section 4 tail length (128B) must fail closed"
        );
        let fallback_stats = super::build_p3d_column_stats(&p3d_reader.index_view());
        assert_eq!(fallback_stats.mean_bfactor_cdf.sample_count(), 2);
        assert_eq!(
            fallback_stats
                .mean_bfactor_cdf
                .range_survival_permille(1, 50),
            Some(500)
        );
        Ok(())
    }
}
