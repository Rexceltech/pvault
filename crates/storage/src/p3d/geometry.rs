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
use pvault_3d::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BackboneResidueAtoms, LddtInclusionRadius,
    compute_backbone_rmsd, compute_ca_lddt, compute_kabsch_tm_score, dist_sq,
};
use pvault_3d::state3di::extract_3di_sequence;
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
    for pair in contact_pairs {
        let r1 = pair.r1.0 as usize;
        let r2 = pair.r2.0 as usize;
        if r1 >= seq_len || r2 >= seq_len {
            anyhow::bail!("Residue pair ({r1}, {r2}) out of bounds for sequence len {seq_len}");
        }
    }

    let mut pair_distances = Vec::with_capacity(contact_pairs.len());
    for pair in contact_pairs {
        let r1 = pair.r1.0 as usize;
        let r2 = pair.r2.0 as usize;
        let seg1 = ensemble
            .state0
            .reconstruct_segment(seq_residues, r1..r1 + 1)?;
        let seg2 = ensemble
            .state0
            .reconstruct_segment(seq_residues, r2..r2 + 1)?;
        let a1 = &seg1[0];
        let a2 = &seg2[0];

        let ca_dist = dist_sq(a1.ca, a2.ca).sqrt();
        let cb_dist = dist_sq(a1.cb, a2.cb).sqrt();
        let ca_rounded = (ca_dist * 1000.0).round() / 1000.0;
        let cb_rounded = (cb_dist * 1000.0).round() / 1000.0;

        pair_distances.push(ResidueContactMeasurementDto {
            r1: pair.r1.0,
            r2: pair.r2.0,
            anchor_blocks_decoded: [r1 / ANCHOR_STRIDE, r2 / ANCHOR_STRIDE],
            ca_ca_angstroms: ca_rounded,
            cb_cb_angstroms: cb_rounded,
            contact_8a: cb_dist <= 8.0,
        });
    }

    let mut full_atoms0_state = FullChainAtomsState::NotMaterialized;
    let computed_3di;
    let states_3di: &[State3Di] = match precomputed_3di {
        Some(s) if s.len() == seq_len => s,
        _ => {
            let full_atoms0 =
                full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
            computed_3di = extract_3di_sequence(full_atoms0);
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
        pvault_3d::compute_spatial_conservation_and_hse(full_atoms0, col_entropies);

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
    })
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, and conformational hinge RMSD directly on a `.p3d` chain or domain slice.
    pub fn measure_chain_geometry(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        hinge_amplitude_rad: f32,
    ) -> anyhow::Result<Geometry3dReportDto> {
        self.measure_chain_geometry_with_constellation(
            selector,
            contact_pairs,
            hinge_amplitude_rad,
            None,
        )
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, conformational hinge RMSD, and an optional 3D [`pvault_3d::ConstellationSpec`]
    /// directly on a `.p3d` chain or domain slice.
    pub fn measure_chain_geometry_with_constellation(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        hinge_amplitude_rad: f32,
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| anyhow::anyhow!("Invalid or empty .p3d chain selector '{selector}'"))?;
        let mut report =
            self.measure_chain_geometry_by_selector(parsed, contact_pairs, hinge_amplitude_rad)?;
        if let Some(spec) = constellation {
            let resolved = self.resolve_and_load_chain_by_p3d_selector(parsed)?;
            let span_start_0based = resolved.span.start.0;
            if spec.matches_stage1_residues(&resolved.residues, span_start_0based) {
                let atoms = resolved
                    .ensemble
                    .state0
                    .reconstruct_full(&resolved.residues)?;
                report.constellation_matches = spec
                    .evaluate_stage2_match(&resolved.residues, &atoms, span_start_0based)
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
        _hinge_amplitude_rad: f32,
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
            span_start_1based: resolved.span.start.0.saturating_add(1),
            mean_plddt: resolved.mean_plddt,
            provenance: Some(&chain_prov),
        })
    }

    /// Computes `(helix_pct, sheet_pct, coil_pct)` in `[0.0, 100.0]` for `chain_id`'s State 0
    /// reference torsion frame in $O(1)$ zero-I/O time from Section 4 (`SoaStructure3dArena`, `INV-P3-SOA-3D`).
    #[must_use]
    pub fn chain_secondary_structure_pcts(&self, chain_id: P3dChainId) -> Option<(f32, f32, f32)> {
        let view = self.index_view();
        let _entry = view.chain_entry(chain_id)?;
        Some(
            view.soa_3d()
                .secondary_structure_pcts(chain_id.get() as usize),
        )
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

    /// Evaluates a 2-stage 3D [`pvault_3d::ConstellationSpec`] against `chain_id` (optionally restricted
    /// to `[start_0based .. start_0based + slice_len)` when `slice_len > 0`):
    /// - **Stage 1 (`~50 ns`/chain)**: Unpacks 5-bit packed residues into `scratch_residues` and checks
    ///   amino-acid multiplicities and anchored 1-based positions without touching torsion angles or `NeRF` math.
    /// - **Stage 2 (`~2.2–15 µs`/chain)**: Decodes only State 0 `AnchoredTorsionFrame`, reconstructs
    ///   3D backbone + virtual $C_\beta$ coordinates, and verifies all pairwise distance constraints.
    pub fn chain_matches_constellation_window(
        &self,
        chain_id: P3dChainId,
        start_0based: u16,
        slice_len: u16,
        spec: &pvault_3d::ConstellationSpec,
        scratch_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<bool> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let eff_len = if slice_len == 0 {
            entry.span_len
        } else {
            slice_len
        };
        if eff_len == 0 {
            return Ok(false);
        }
        if !self.unpack_chain_residues_window(chain_id, start_0based, eff_len, scratch_residues)? {
            return Ok(false);
        }
        let span_start_0based = entry.span_start.saturating_add(start_0based);
        if !spec.matches_stage1_residues(scratch_residues, span_start_0based) {
            return Ok(false);
        }

        let (state0, _, _) = self.load_state0_frame(chain_id)?;
        let s0 = usize::from(start_0based);
        let e0 = s0.saturating_add(usize::from(eff_len));
        let atoms = if s0 == 0 && usize::from(eff_len) == state0.len() {
            state0.reconstruct_full(scratch_residues)?
        } else {
            let full_res = self.unpack_chain_residues(chain_id)?;
            state0.reconstruct_segment(&full_res, s0..e0)?
        };
        Ok(spec.matches_stage2_atoms(scratch_residues, &atoms, span_start_0based))
    }

    /// Evaluates a 2-stage 3D [`pvault_3d::ConstellationSpec`] against `chain_id` and returns the
    /// witnessing [`pvault_3d::ConstellationConstraintMatchDto`] list if satisfied.
    pub fn evaluate_chain_constellation(
        &self,
        chain_id: P3dChainId,
        spec: &pvault_3d::ConstellationSpec,
    ) -> anyhow::Result<Option<Vec<pvault_3d::ConstellationConstraintMatchDto>>> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let residues = self.unpack_chain_residues(chain_id)?;
        if !spec.matches_stage1_residues(&residues, entry.span_start) {
            return Ok(None);
        }
        let (state0, _, _) = self.load_state0_frame(chain_id)?;
        let atoms = state0.reconstruct_full(&residues)?;
        Ok(spec.evaluate_stage2_match(&residues, &atoms, entry.span_start))
    }
}
