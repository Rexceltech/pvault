//! 3D Geometry Evaluation, Conformational Hinge RMSD/lDDT/TM-Score & PDB Export
//! (`pvault_storage::p3d::geometry`).

use super::format::{
    ConformationComparisonDto, Geometry3dReportDto, P3dChainSelector, P3dPinnedIndexView,
    ResidueContactMeasurementDto, ResidueContactQuery, StoredEnsemble3D,
};
use super::reader::StructureVaultReader;
use crate::backend::VaultStorage;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::export::{PdbExportSpec, format_pdb_with_provenance};
use pvault_3d::hse::HseSapInput;
use pvault_3d::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BackboneResidueAtoms, LddtInclusionRadius,
    compute_backbone_rmsd, compute_ca_lddt, compute_kabsch_tm_score, dist_sq,
};
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::types::{ByteExtent, P3dChainId, Residue, State3Di};

enum FullChainAtomsState {
    NotMaterialized,
    Materialized(Vec<BackboneResidueAtoms>),
}

impl FullChainAtomsState {
    #[inline]
    fn get_or_reconstruct(
        &mut self,
        state0: &AnchoredTorsionFrame,
        seq_residues: &[Residue],
    ) -> anyhow::Result<&[BackboneResidueAtoms]> {
        if let Self::NotMaterialized = self {
            *self = Self::Materialized(state0.reconstruct_full(seq_residues)?);
        }
        match self {
            Self::Materialized(atoms) => Ok(atoms),
            Self::NotMaterialized => unreachable!(),
        }
    }
}

/// Canonical helper evaluating local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$),
/// structural `3Di` state prefixes, and conformational hinge RMSD/TM-score/lDDT.
pub fn evaluate_3d_geometry_report(
    seq_id: u32,
    accession: String,
    seq_residues: &[Residue],
    ensemble: &StoredEnsemble3D,
    precomputed_3di: Option<&[State3Di]>,
    contact_pairs: &[ResidueContactQuery],
) -> anyhow::Result<Geometry3dReportDto> {
    evaluate_3d_geometry_report_with_entropy(
        seq_id,
        accession,
        seq_residues,
        ensemble,
        precomputed_3di,
        contact_pairs,
        None,
    )
}

fn measure_requested_contact_pairs(
    seq_residues: &[Residue],
    state0: &pvault_3d::nerf::AnchoredTorsionFrame,
    contact_pairs: &[ResidueContactQuery],
) -> anyhow::Result<Vec<ResidueContactMeasurementDto>> {
    let seq_len = seq_residues.len();
    for pair in contact_pairs {
        let r1_0 = pair.r1.to_0based().as_usize();
        let r2_0 = pair.r2.to_0based().as_usize();
        if r1_0 >= seq_len || r2_0 >= seq_len {
            anyhow::bail!(
                "1-based residue pair ({}, {}) out of bounds for sequence len {seq_len} (valid range: 1..={seq_len})",
                pair.r1.get(),
                pair.r2.get()
            );
        }
    }

    let mut pair_distances = Vec::with_capacity(contact_pairs.len());
    for pair in contact_pairs {
        let r1_0 = pair.r1.to_0based().as_usize();
        let r2_0 = pair.r2.to_0based().as_usize();
        let seg1 = state0.reconstruct_segment(seq_residues, r1_0..r1_0 + 1)?;
        let seg2 = state0.reconstruct_segment(seq_residues, r2_0..r2_0 + 1)?;
        let a1 = &seg1[0];
        let a2 = &seg2[0];

        let ca_dist = dist_sq(a1.ca, a2.ca).sqrt();
        let cb_dist = dist_sq(a1.cb, a2.cb).sqrt();
        let ca_rounded = (ca_dist * 1000.0).round() / 1000.0;
        let cb_rounded = (cb_dist * 1000.0).round() / 1000.0;

        pair_distances.push(ResidueContactMeasurementDto {
            r1: pair.r1.get(),
            r2: pair.r2.get(),
            anchor_blocks_decoded: [
                state0.anchor_block_index(r1_0),
                state0.anchor_block_index(r2_0),
            ],
            ca_ca_angstroms: ca_rounded,
            cb_cb_angstroms: cb_rounded,
            contact_8a: cb_dist <= 8.0,
        });
    }
    Ok(pair_distances)
}

/// Evaluates 3D residue pair distances, `3Di` state prefixes, conformational comparison, and
/// $8.0\text{ \AA}$ contact-pooled conservation / `HSE × H` hotspot summary (`RM-44`).
pub fn evaluate_3d_geometry_report_with_entropy(
    seq_id: u32,
    accession: String,
    seq_residues: &[Residue],
    ensemble: &StoredEnsemble3D,
    precomputed_3di: Option<&[State3Di]>,
    contact_pairs: &[ResidueContactQuery],
    col_entropies: Option<&[f32]>,
) -> anyhow::Result<Geometry3dReportDto> {
    let seq_len = seq_residues.len();
    let pair_distances =
        measure_requested_contact_pairs(seq_residues, &ensemble.state0, contact_pairs)?;

    let canon_gap_runs =
        pvault_core::types::canonicalize_polymer_gap_runs(&ensemble.state0.gap_runs, seq_len);
    let mut full_atoms0_state = FullChainAtomsState::NotMaterialized;
    let computed_3di;
    let states_3di: &[State3Di] = match precomputed_3di {
        Some(s) if s.len() == seq_len => s,
        _ => {
            let full_atoms0 =
                full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
            computed_3di = extract_3di_sequence_with_gaps(full_atoms0, canon_gap_runs.as_ref());
            &computed_3di
        }
    };
    let state3di_prefix_32: String = states_3di
        .iter()
        .take(32)
        .map(|s| char::from(b'A' + (*s as u8).min(20)))
        .collect();

    let conformation_comparison = if ensemble.variant_deltas.is_empty() {
        None
    } else {
        let full_atoms0 = full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
        let frame1 = ensemble.variant_deltas[0].apply(&ensemble.state0)?;
        let full_atoms1 = frame1.reconstruct_full(seq_residues)?;
        let rmsd = compute_backbone_rmsd(full_atoms0, &full_atoms1);
        let lddt = compute_ca_lddt(full_atoms0, &full_atoms1, LddtInclusionRadius::default());
        let kabsch = compute_kabsch_tm_score(full_atoms0, &full_atoms1);
        let active_hinge_residues = ensemble.variant_deltas[0].folded_backbone_deltas.len();
        Some(ConformationComparisonDto {
            compared_states: [0, 1],
            active_hinge_residues,
            backbone_rmsd_angstroms: (rmsd * 1000.0).round() / 1000.0,
            superposed_rmsd_angstroms: (kabsch.superposed_rmsd * 1000.0).round() / 1000.0,
            tm_score: (kabsch.tm_score * 1000.0).round() / 1000.0,
            fold_similarity_class: kabsch.fold_class,
            global_lddt: (lddt.global_lddt * 1000.0).round() / 1000.0,
            min_residue_lddt: (lddt.min_residue_lddt * 1000.0).round() / 1000.0,
        })
    };

    let full_atoms0 = full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
    let (_, spatial_summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(seq_residues),
            col_entropies,
            polymer_gap_runs: canon_gap_runs.as_ref(),
            ..HseSapInput::new(full_atoms0)
        });

    Ok(Geometry3dReportDto {
        seq_id,
        accession,
        seq_len,
        anchor_stride: ANCHOR_STRIDE,
        pair_distances,
        state3di_prefix_32,
        conformation_comparison,
        spatial_conservation: Some(spatial_summary),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
        constellation_matches: Vec::new(),
        polymer_gap_runs: canon_gap_runs.into_owned(),
    })
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, conformational hinge RMSD, and an optional 3D [`pvault_3d::ConstellationSpec`]
    /// directly on a `.p3d` chain or domain slice.
    pub fn measure_chain_geometry_with_constellation(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| anyhow::anyhow!("Invalid or empty .p3d chain selector '{selector}'"))?;
        let mut report = self.measure_chain_geometry_by_selector(parsed, contact_pairs)?;
        if let Some(spec) = constellation {
            let resolved = self.resolve_and_load_chain_by_p3d_selector(parsed)?;
            let span_start_0based = resolved.span.start().get();
            let gap_runs = &resolved.ensemble.state0.gap_runs;
            if spec.matches_stage1_residues_with_gaps(
                &resolved.residues,
                span_start_0based,
                gap_runs,
            ) {
                let atoms = resolved
                    .ensemble
                    .state0
                    .reconstruct_full(&resolved.residues)?;
                report.constellation_matches = spec
                    .evaluate_stage2_match_with_gaps(
                        &resolved.residues,
                        &atoms,
                        span_start_0based,
                        gap_runs,
                    )
                    .unwrap_or_default();
            }
        }
        Ok(report)
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, and conformational hinge RMSD from a strongly-typed [`P3dChainSelector`].
    pub fn measure_chain_geometry_by_selector(
        &self,
        selector: P3dChainSelector<'_>,
        contact_pairs: &[ResidueContactQuery],
    ) -> anyhow::Result<Geometry3dReportDto> {
        let resolved = self.resolve_and_load_chain_by_p3d_selector(selector)?;
        let mut report = evaluate_3d_geometry_report(
            resolved.chain_id.get(),
            resolved.accession,
            &resolved.residues,
            &resolved.ensemble,
            Some(&resolved.states_3di),
            contact_pairs,
        )?;
        report.bound_cofactors = resolved
            .bound_cofactors
            .iter()
            .map(|c| c.as_str().to_owned())
            .collect();
        report.cofactor_contact_positions = resolved.cofactor_contact_positions;
        Ok(report)
    }

    /// Exports an explicit atomistic `PDB` string (`N, CA, C, O, CB` + `REMARK 800` provenance)
    /// directly for a `.p3d` chain or domain slice.
    pub fn export_chain_pdb(&self, selector: &str, state_idx: u16) -> anyhow::Result<String> {
        let resolved = self.resolve_and_load_chain_by_selector(selector)?;
        let frame = resolved.ensemble.materialize_frame(state_idx)?;
        let container_prov = self.provenance();
        let chain_prov = pvault_core::types::DatasetProvenance::from_structure_source(
            resolved.source,
            resolved.license,
            Some(&container_prov),
        );
        format_pdb_with_provenance(&PdbExportSpec {
            accession: &resolved.accession,
            description: &resolved.description,
            residues: &resolved.residues,
            frame: &frame,
            span_start_1based: resolved.span.start_1based(),
            temp_factors: resolved.export_temp_factors(&frame),
            provenance: Some(&chain_prov),
        })
    }

    /// Returns the number of active hinge residues between `State 0` and `State 1` for `chain_id`
    /// by reading only the unencoded `active_residue_mask` prefix of `State 1`'s conformation record
    /// (`POPCNT`, zero rANS decoding, zero State 0 frame read, zero `NeRF` coordinate reconstruction).
    /// Returns `Ok(0)` immediately if `conf_count < 2`.
    #[inline]
    pub fn chain_active_hinge_residues(&self, chain_id: P3dChainId) -> anyhow::Result<u32> {
        let view = self.index_view();
        self.chain_active_hinge_residues_with_view(&view, chain_id)
    }

    /// Evaluates [`Self::chain_active_hinge_residues`] against a caller-supplied [`P3dPinnedIndexView`]
    /// without reconstructing the index view (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    pub fn chain_active_hinge_residues_with_view(
        &self,
        view: &P3dPinnedIndexView<'_>,
        chain_id: P3dChainId,
    ) -> anyhow::Result<u32> {
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        if view.soa_3d().conf_count(chain_id.get() as usize) < 2 {
            return Ok(0);
        }
        let state1_idx = (entry.first_conf_id as usize).saturating_add(1);
        let state1_conf = view
            .confs()
            .get(state1_idx)
            .ok_or_else(|| anyhow::anyhow!("P3D State 1 conformation out of bounds"))?;
        let extent = state1_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 1 RawConformationEntry"))?;
        let bytes = self.storage().fetch_extent(extent)?;
        ConformationDelta::active_residue_count_from_bytes(&bytes)
    }

    /// Computes the direct anchored 3D backbone RMSD in Ångströms (`compute_backbone_rmsd`) between
    /// reconstructed `State 0` and `State 1` coordinates for `chain_id`.
    /// Returns `Ok(0.0)` immediately if `conf_count < 2`.
    pub fn chain_hinge_backbone_rmsd(&self, chain_id: P3dChainId) -> anyhow::Result<f32> {
        let view = self.index_view();
        self.chain_hinge_backbone_rmsd_with_view(&view, chain_id)
    }

    /// Evaluates [`Self::chain_hinge_backbone_rmsd`] against a caller-supplied [`P3dPinnedIndexView`]
    /// without reconstructing the index view (`INV-P3D-VALIDATED-VIEW-O1`).
    pub fn chain_hinge_backbone_rmsd_with_view(
        &self,
        view: &P3dPinnedIndexView<'_>,
        chain_id: P3dChainId,
    ) -> anyhow::Result<f32> {
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        if view.soa_3d().conf_count(chain_id.get() as usize) < 2 {
            return Ok(0.0);
        }
        let conf_start = entry.first_conf_id as usize;
        let conf_pair = view
            .confs()
            .get(conf_start..conf_start + 2)
            .ok_or_else(|| anyhow::anyhow!("P3D ConformationDir State 0..2 range out of bounds"))?;
        let state0_conf = &conf_pair[0];
        let state1_conf = &conf_pair[1];
        if !state0_conf.is_reference_state() {
            anyhow::bail!(
                "First conformation of P3dChainId {} is not ReferenceState0",
                chain_id.get()
            );
        }

        let first_extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let second_extent = state1_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 1 RawConformationEntry"))?;
        let total_span_bytes = u32::try_from(
            (second_extent.offset + u64::from(second_extent.len))
                .saturating_sub(first_extent.offset),
        )?;
        let coalesced_extent =
            ByteExtent::new(first_extent.shard, first_extent.offset, total_span_bytes);
        let arena_bytes = self.storage().fetch_extent(coalesced_extent)?;

        let rel0_end = state0_conf.total_frame_byte_len() as usize;
        let state0_slice = arena_bytes
            .get(0..rel0_end)
            .ok_or_else(|| anyhow::anyhow!("State 0 frame slice out of bounds"))?;
        let state0 = AnchoredTorsionFrame::from_bytes(state0_slice)?;

        let rel1_start = usize::try_from(state1_conf.frame_offset - first_extent.offset)?;
        let rel1_end = rel1_start + (state1_conf.total_frame_byte_len() as usize);
        let state1_slice = arena_bytes
            .get(rel1_start..rel1_end)
            .ok_or_else(|| anyhow::anyhow!("State 1 conformation slice out of bounds"))?;
        let delta1 = ConformationDelta::decode_rans_with_lut(
            &view.header().global_rans_cdfs,
            self.decode_luts(),
            &state0,
            state1_slice,
        )?;
        let frame1 = delta1.apply(&state0)?;

        let residues = self.unpack_chain_residues(chain_id)?;
        let coords0 = state0.reconstruct_full(&residues)?;
        let coords1 = frame1.reconstruct_full(&residues)?;
        Ok(compute_backbone_rmsd(&coords0, &coords1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::ModelAtomPos1;

    #[test]
    fn residue_contact_query_enforces_1based_bounds_and_echoes_1based_indices() -> anyhow::Result<()>
    {
        assert!(ModelAtomPos1::new(0).is_none());
        assert!(ResidueContactQuery::from_1based(0, 1).is_none());
        assert!(ResidueContactQuery::from_1based(1, 0).is_none());

        let seq = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
        ];
        let atoms = synthesize_ideal_backbone(&seq, &[(-1.0, -0.8, core::f32::consts::PI); 6]);
        let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)?;
        let ensemble = StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        };
        let p_first_last = ResidueContactQuery::from_1based(1, 6)
            .ok_or_else(|| anyhow::anyhow!("expected valid 1-based pair"))?;
        let report = evaluate_3d_geometry_report(
            1,
            "TEST_1".to_owned(),
            &seq,
            &ensemble,
            None,
            &[p_first_last],
        )?;
        assert_eq!(report.pair_distances.len(), 1);
        assert_eq!(report.pair_distances[0].r1, 1);
        assert_eq!(report.pair_distances[0].r2, 6);
        assert_eq!(report.pair_distances[0].anchor_blocks_decoded, [0, 0]);
        assert!(report.pair_distances[0].ca_ca_angstroms > 0.0);

        let p_oob = ResidueContactQuery::from_1based(1, 7)
            .ok_or_else(|| anyhow::anyhow!("expected non-zero 1-based pair"))?;
        assert!(
            evaluate_3d_geometry_report(1, "TEST_1".to_owned(), &seq, &ensemble, None, &[p_oob])
                .is_err()
        );
        Ok(())
    }
}
