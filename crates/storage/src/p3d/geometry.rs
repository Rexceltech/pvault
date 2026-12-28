//! 3D Geometry Evaluation, Conformational Hinge RMSD/lDDT/TM-Score & PDB Export
//! (`pvault_storage::p3d::geometry`).

use super::format::{
    AccessionDomainQuery, ConformationComparisonDto, Geometry3dReportDto, GeometryCoordError,
    GeometryCoordinateFrame, P3dChainSelector, P3dPinnedIndexView, ResidueContactMeasurementDto,
    ResidueContactQuery, StoredEnsemble3D,
};
use super::reader::StructureVaultReader;
use crate::backend::VaultStorage;
use pvault_3d::ConstellationEvalFrame;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::export::{PdbExportSpec, format_pdb_with_provenance};
use pvault_3d::hse::{HseCoordinateMode, HseSapInput, PerResidue3dQuality};
use pvault_3d::metrics::{LddtInclusionRadius, compute_ca_lddt, compute_kabsch_tm_score};
use pvault_3d::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BackboneResidueAtoms, compute_backbone_rmsd, dist_sq,
};
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::biophysics::{SignalPeptideOverride, resolve_signal_peptide_residues};
use pvault_core::types::{
    ByteExtent, Canonical, CanonicalPos1, CanonicalPosError, CanonicalSpan1, CentroidCol1,
    CofactorCode, P3dChainId, PolymerGapRun, PolypeptideSlice, RawDisulfidePair, RawRefSeqSegment,
    RefSegmentTarget, Residue, SequenceTermini, State3Di, canonical_envelope_1based_with_segments,
    canonical_pos_1based_for_atom_with_segments, canonicalize_polymer_gap_runs,
    resolve_target_ref_accession, translate_canonical_pos_1based_with_segments,
};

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

/// Cohesive parameter struct for canonical-frame 3D geometry evaluation (`INV-GEOM-COORD-PROJECTION-1`).
pub struct GeometryReportEvalInput<'a> {
    pub seq_id: u32,
    pub accession: String,
    pub coordinate_frame: GeometryCoordinateFrame,
    pub origin_0based: u16,
    /// Optional canonical full sequence length (`>= seq_residues.len()`); when `None` or `< modeled_len`,
    /// `Geometry3dReportDto::seq_len` falls back to `modeled_len` (`INV-GEOM-SEQ-LEN-PARITY-1`).
    pub full_seq_len: Option<usize>,
    pub seq_residues: &'a [Residue],
    pub ensemble: &'a StoredEnsemble3D,
    pub precomputed_3di: Option<&'a [State3Di]>,
    pub contact_pairs: &'a [ResidueContactQuery],
    pub col_entropies: Option<&'a [f32]>,
    pub atom_to_centroid_col: Option<&'a [Option<CentroidCol1>]>,
    pub is_experimental: bool,
    pub termini: SequenceTermini,
    pub signal_peptide_override: SignalPeptideOverride,
    pub bound_cofactors: &'a [CofactorCode],
    pub raw_cofactor_contacts_0based: &'a [u16],
    /// Direct central-metal donor contacts (`<= 2.70 Å` / covalent `HEC` thioether) strictly for
    /// porphyrin/tetrapyrrole cofactors (`INV-COF2-DIRECT-METAL-1`).
    pub porphyrin_direct_metal_contacts_0based: &'a [u16],
    /// Authoritative intra-chain covalent disulfide pairs (`PV3DSSB1` / parsed `SSBOND`, `INV-P3D-MMCIF-SSBOND-1`).
    pub authoritative_disulfide_pairs: &'a [RawDisulfidePair],
    /// Authoritative inter-chain (including symmetry-mate homodimer) disulfide Cys positions (`INV-P3D-MMCIF-SSBOND-1`).
    pub authoritative_interchain_disulfide_positions: &'a [u16],
    /// Optional piecewise-affine `PV3DREF1` reference segments for chimeric chains (`&[]` on linear chains).
    pub ref_segments: &'a [RawRefSeqSegment],
    /// Active reference accession target for `ref_segments` (`RefSegmentTarget::PrimaryAccession` on linear/chain-ID queries).
    pub ref_segment_target: RefSegmentTarget<'a>,
}

/// Cohesive input descriptor for gap-free, target-frame-contiguous N-terminal signal-peptide
/// excision shared by `measure_3d_geometry` and `inspect_cluster` (`INV-LANE-A-2`).
#[derive(Copy, Clone, Debug)]
pub struct SignalPeptideExcisionInput<'a> {
    pub origin_0based: u16,
    pub seq_residues: &'a [Residue],
    pub canon_gap_runs: &'a [PolymerGapRun],
    pub termini: SequenceTermini,
    pub signal_peptide_override: SignalPeptideOverride,
    pub ref_segments: &'a [RawRefSeqSegment],
    pub ref_segment_target: RefSegmentTarget<'a>,
}

/// Builds a per-atom `excised_atom_mask` covering a cleaved N-terminal signal peptide (`1..=cleavage_end`)
/// strictly when canonical residue 1 sits at physical atom index `0` with an intact N-terminus and
/// zero leading/interior `PolymerGapRun` inside `1..=cleavage_end` (`INV-LANE-A-2`).
#[must_use]
pub fn build_n_terminal_sp_excised_mask(
    input: &SignalPeptideExcisionInput<'_>,
) -> Option<Vec<bool>> {
    let n = input.seq_residues.len();
    if n == 0 || !input.termini.has_intact_n_term() {
        return None;
    }
    if input
        .canon_gap_runs
        .first()
        .is_some_and(|g| g.atom_idx == 0 && g.missing_residues > 0)
    {
        return None;
    }

    let (eval_slice, eval_termini) = if input.ref_segments.is_empty() {
        if input.origin_0based != 0 {
            return None;
        }
        (input.seq_residues, input.termini)
    } else {
        let target_acc =
            resolve_target_ref_accession(input.ref_segments, input.ref_segment_target)?;
        let seg = input.ref_segments.iter().find(|s| {
            s.ref_accession == target_acc && s.ref_start_1based == 1 && s.chain_atom_start == 0
        })?;
        let seg_end = usize::from(seg.chain_atom_end).min(n);
        if seg_end == 0 {
            return None;
        }
        (&input.seq_residues[..seg_end], SequenceTermini::INTACT_N)
    };

    let sp = resolve_signal_peptide_residues(
        PolypeptideSlice::with_termini(eval_slice, eval_termini),
        input.signal_peptide_override,
    );
    if !sp.has_signal_peptide || sp.cleavage_end == 0 {
        return None;
    }
    let end = usize::from(sp.cleavage_end).min(eval_slice.len());
    if end == 0 {
        return None;
    }
    if input
        .canon_gap_runs
        .iter()
        .any(|g| g.missing_residues > 0 && usize::from(g.atom_idx) < end)
    {
        return None;
    }
    let mut mask = vec![false; n];
    mask[..end].fill(true);
    Some(mask)
}

#[inline]
const fn map_canonical_pos_error(err: CanonicalPosError) -> GeometryCoordError {
    match err {
        CanonicalPosError::OutOfCanonicalSpan {
            requested_1based,
            span_start_1based,
            span_end_1based,
        } => GeometryCoordError::OutOfCanonicalSpan {
            requested_1based,
            span_start_1based,
            span_end_1based,
        },
        CanonicalPosError::UnmodeledPolymerGap {
            requested_1based,
            gap_start_1based,
            gap_end_1based,
        } => GeometryCoordError::UnmodeledPolymerGap {
            requested_1based,
            gap_start_1based,
            gap_end_1based,
        },
        CanonicalPosError::AmbiguousCanonicalPos { requested_1based } => {
            GeometryCoordError::AmbiguousCanonicalPos { requested_1based }
        }
    }
}

/// Canonical helper evaluating local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$),
/// structural `3Di` state prefixes, and conformational hinge RMSD/TM-score/lDDT (`origin_0based = 0`).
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

struct MeasuredContactPairs {
    dtos: Vec<ResidueContactMeasurementDto>,
    atom_pairs: Vec<(usize, usize)>,
}

fn measure_requested_contact_pairs(
    input: &GeometryReportEvalInput<'_>,
    canon_gap_runs: &[PolymerGapRun],
) -> anyhow::Result<MeasuredContactPairs> {
    let seq_len = input.seq_residues.len();
    let state0 = &input.ensemble.state0;
    let mut resolved_indices = Vec::with_capacity(input.contact_pairs.len());
    for pair in input.contact_pairs {
        let r1_0 = translate_canonical_pos_1based_with_segments(
            input.origin_0based,
            seq_len,
            canon_gap_runs,
            input.ref_segments,
            input.ref_segment_target,
            pair.r1.get(),
        )
        .map_err(map_canonical_pos_error)?;
        let r2_0 = translate_canonical_pos_1based_with_segments(
            input.origin_0based,
            seq_len,
            canon_gap_runs,
            input.ref_segments,
            input.ref_segment_target,
            pair.r2.get(),
        )
        .map_err(map_canonical_pos_error)?;
        resolved_indices.push((pair, r1_0, r2_0));
    }

    let mut pair_distances = Vec::with_capacity(resolved_indices.len());
    let mut atom_pairs = Vec::with_capacity(resolved_indices.len());
    for (pair, r1_0, r2_0) in resolved_indices {
        let seg1 = state0.reconstruct_segment(input.seq_residues, r1_0..r1_0 + 1)?;
        let seg2 = state0.reconstruct_segment(input.seq_residues, r2_0..r2_0 + 1)?;
        let a1 = &seg1[0];
        let a2 = &seg2[0];

        let ca_dist = dist_sq(a1.ca, a2.ca).sqrt();
        let cb_dist = dist_sq(a1.cb, a2.cb).sqrt();
        let ca_rounded = (ca_dist * 1000.0).round() / 1000.0;
        let cb_rounded = (cb_dist * 1000.0).round() / 1000.0;

        let r1_res = input.seq_residues[r1_0];
        let r2_res = input.seq_residues[r2_0];
        let r1_aa = char::from(r1_res.to_ascii_upper());
        let r2_aa = char::from(r2_res.to_ascii_upper());
        let disulfide_dse = if r1_res == Residue::C && r2_res == Residue::C {
            pvault_3d::compute_disulfide_strain_energy(
                pvault_3d::CysFrameResidueRef {
                    residue: r1_res,
                    backbone: a1,
                    frame: state0,
                    chain_len: seq_len,
                    idx: r1_0,
                },
                pvault_3d::CysFrameResidueRef {
                    residue: r2_res,
                    backbone: a2,
                    frame: state0,
                    chain_len: seq_len,
                    idx: r2_0,
                },
            )
        } else {
            None
        };

        pair_distances.push(ResidueContactMeasurementDto {
            r1: pair.r1,
            r2: pair.r2,
            r1_aa,
            r2_aa,
            r1_site: None,
            r2_site: None,
            anchor_blocks_decoded: [
                state0.anchor_block_index(r1_0),
                state0.anchor_block_index(r2_0),
            ],
            ca_ca_angstroms: ca_rounded,
            cb_cb_angstroms: cb_rounded,
            contact_8a: cb_dist <= 8.0,
            partner_chain: None,
            min_heavy_atom_dist_a: None,
            self_atom: None,
            partner_atom: None,
            disulfide_dse,
        });
        atom_pairs.push((r1_0, r2_0));
    }
    Ok(MeasuredContactPairs {
        dtos: pair_distances,
        atom_pairs,
    })
}

fn stamp_intrachain_pair_site_contexts(
    input: &GeometryReportEvalInput<'_>,
    measured: &mut MeasuredContactPairs,
    full_atoms0: &[BackboneResidueAtoms],
    canon_gap_runs: &[PolymerGapRun],
    hotspots: &[pvault_3d::ResidueSpatialHotspot],
) {
    if measured.dtos.is_empty() {
        return;
    }
    let quality_track = PerResidue3dQuality::from_quality_q(
        input.is_experimental,
        &input.ensemble.state0.quality_q,
    );
    let dssp = pvault_3d::compute_dssp_secondary_structure_with_gaps(
        full_atoms0,
        Some(input.seq_residues),
        canon_gap_runs,
    );
    for (dto, &(r1_0, r2_0)) in measured.dtos.iter_mut().zip(measured.atom_pairs.iter()) {
        if let (Some(h1), Some(&ss1)) = (hotspots.get(r1_0), dssp.states.get(r1_0)) {
            dto.r1_site = Some(pvault_3d::format_residue_site_context(
                h1.hse_up,
                ss1,
                quality_track,
                r1_0,
            ));
        }
        if let (Some(h2), Some(&ss2)) = (hotspots.get(r2_0), dssp.states.get(r2_0)) {
            dto.r2_site = Some(pvault_3d::format_residue_site_context(
                h2.hse_up,
                ss2,
                quality_track,
                r2_0,
            ));
        }
    }
}

/// Evaluates 3D residue pair distances, `3Di` state prefixes, conformational comparison, and
/// $8.0\text{ \AA}$ contact-pooled conservation / `HSE × H` hotspot summary (`origin_0based = 0`).
pub fn evaluate_3d_geometry_report_with_entropy(
    seq_id: u32,
    accession: String,
    seq_residues: &[Residue],
    ensemble: &StoredEnsemble3D,
    precomputed_3di: Option<&[State3Di]>,
    contact_pairs: &[ResidueContactQuery],
    col_entropies: Option<&[f32]>,
) -> anyhow::Result<Geometry3dReportDto> {
    evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
        seq_id,
        accession,
        coordinate_frame: GeometryCoordinateFrame::Chain1Based,
        origin_0based: 0,
        full_seq_len: None,
        seq_residues,
        ensemble,
        precomputed_3di,
        contact_pairs,
        col_entropies,
        atom_to_centroid_col: None,
        is_experimental: false,
        termini: SequenceTermini::NONE,
        signal_peptide_override: SignalPeptideOverride::Predicted,
        bound_cofactors: &[],
        raw_cofactor_contacts_0based: &[],
        porphyrin_direct_metal_contacts_0based: &[],
        authoritative_disulfide_pairs: &[],
        authoritative_interchain_disulfide_positions: &[],
        ref_segments: &[],
        ref_segment_target: RefSegmentTarget::PrimaryAccession,
    })
}

fn evaluate_variant_conformation_comparison(
    ensemble: &StoredEnsemble3D,
    seq_residues: &[Residue],
    full_atoms0_state: &mut FullChainAtomsState,
) -> anyhow::Result<Option<ConformationComparisonDto>> {
    if ensemble.variant_deltas.is_empty() {
        return Ok(None);
    }
    let full_atoms0 = full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
    let frame1 = ensemble.variant_deltas[0].apply(&ensemble.state0)?;
    let full_atoms1 = frame1.reconstruct_full(seq_residues)?;
    let rmsd = compute_backbone_rmsd(full_atoms0, &full_atoms1);
    let lddt = compute_ca_lddt(full_atoms0, &full_atoms1, LddtInclusionRadius::default());
    let kabsch = compute_kabsch_tm_score(full_atoms0, &full_atoms1);
    let active_hinge_residues = ensemble.variant_deltas[0].folded_backbone_deltas.len();
    Ok(Some(ConformationComparisonDto {
        compared_states: [0, 1],
        active_hinge_residues,
        backbone_rmsd_angstroms: (rmsd * 1000.0).round() / 1000.0,
        superposed_rmsd_angstroms: (kabsch.superposed_rmsd * 1000.0).round() / 1000.0,
        tm_score: (kabsch.tm_score * 1000.0).round() / 1000.0,
        fold_similarity_class: kabsch.fold_class,
        global_lddt: (lddt.global_lddt * 1000.0).round() / 1000.0,
        min_residue_lddt: (lddt.min_residue_lddt * 1000.0).round() / 1000.0,
    }))
}

struct SpatialAndCofactorSummary {
    hotspots: Vec<pvault_3d::ResidueSpatialHotspot>,
    spatial_summary: pvault_3d::SpatialConservationSummaryDto<Canonical>,
    cofactor_contact_positions: Vec<CanonicalPos1>,
}

fn filter_contacts_for_ref_segments(
    contacts: &[u16],
    has_ref_segments: bool,
    seq_len: usize,
    coord_mode: HseCoordinateMode<'_>,
) -> Option<Vec<u16>> {
    has_ref_segments.then(|| {
        contacts
            .iter()
            .copied()
            .filter(|&r| {
                usize::from(r) < seq_len && coord_mode.includes_atom(seq_len, usize::from(r))
            })
            .collect()
    })
}

fn build_spatial_and_cofactor_summary(
    input: &GeometryReportEvalInput<'_>,
    full_atoms0: &[BackboneResidueAtoms],
    canon_gap_runs: &[PolymerGapRun],
) -> SpatialAndCofactorSummary {
    let seq_len = input.seq_residues.len();
    let has_ref_segments = !input.ref_segments.is_empty();
    let coord_mode = if has_ref_segments {
        HseCoordinateMode::RefSegmentRebased {
            ref_segments: input.ref_segments,
            target: input.ref_segment_target,
        }
    } else {
        HseCoordinateMode::PolymerRebased {
            origin_0based: input.origin_0based,
        }
    };
    let unmapped_exclude: Option<Vec<bool>> = has_ref_segments.then(|| {
        (0..seq_len)
            .map(|i| !coord_mode.includes_atom(seq_len, i))
            .collect()
    });
    let filtered_contacts = filter_contacts_for_ref_segments(
        input.raw_cofactor_contacts_0based,
        has_ref_segments,
        seq_len,
        coord_mode,
    );
    let filtered_porphyrin_direct = filter_contacts_for_ref_segments(
        input.porphyrin_direct_metal_contacts_0based,
        has_ref_segments,
        seq_len,
        coord_mode,
    );
    let holo_masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: full_atoms0,
            template_residues: input.seq_residues,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: unmapped_exclude.as_deref(),
            polymer_gap_runs: canon_gap_runs,
            bound_cofactors: input.bound_cofactors,
            raw_cofactor_contacts_0based: filtered_contacts
                .as_deref()
                .unwrap_or(input.raw_cofactor_contacts_0based),
            porphyrin_direct_metal_contacts_0based: filtered_porphyrin_direct
                .as_deref()
                .unwrap_or(input.porphyrin_direct_metal_contacts_0based),
            chi_frame: Some(&input.ensemble.state0),
        });
    let sp_excised_mask = build_n_terminal_sp_excised_mask(&SignalPeptideExcisionInput {
        origin_0based: input.origin_0based,
        seq_residues: input.seq_residues,
        canon_gap_runs,
        termini: input.termini,
        signal_peptide_override: input.signal_peptide_override,
        ref_segments: input.ref_segments,
        ref_segment_target: input.ref_segment_target,
    });
    let quality_track = PerResidue3dQuality::from_quality_q(
        input.is_experimental,
        &input.ensemble.state0.quality_q,
    );
    let (hotspots, spatial_summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_in_with_centroid_cols::<Canonical>(
            &HseSapInput {
                residues: Some(input.seq_residues),
                chi_frame: Some(&input.ensemble.state0),
                col_entropies: input.col_entropies,
                quality_track,
                min_predicted_plddt: 70,
                excised_atom_mask: sp_excised_mask.as_deref(),
                motif_metal_ligand_mask: holo_masks.metal_mask_slice(),
                motif_binuclear_ligand_mask: holo_masks.binuclear_mask_slice(),
                authoritative_disulfide_pairs: input.authoritative_disulfide_pairs,
                authoritative_interchain_disulfide_positions: input
                    .authoritative_interchain_disulfide_positions,
                polymer_gap_runs: canon_gap_runs,
                coord_mode,
                ..HseSapInput::new(full_atoms0)
            },
            input.atom_to_centroid_col,
        );
    let cofactor_contact_positions: Vec<CanonicalPos1> = input
        .raw_cofactor_contacts_0based
        .iter()
        .copied()
        .filter_map(|r| {
            let pos = canonical_pos_1based_for_atom_with_segments(
                input.origin_0based,
                seq_len,
                canon_gap_runs,
                input.ref_segments,
                input.ref_segment_target,
                usize::from(r),
            )?;
            CanonicalPos1::new(u16::try_from(pos).ok()?)
        })
        .collect();
    SpatialAndCofactorSummary {
        hotspots,
        spatial_summary,
        cofactor_contact_positions,
    }
}

/// Evaluates 3D geometry in the homogeneous canonical 1-based coordinate frame rooted at
/// `input.origin_0based` (or piecewise-affine `input.ref_segments` for chimeric chains,
/// `INV-GEOM-COORD-PROJECTION-1`, `INV-PV3DREF1-COORD-SAFETY-4`).
pub fn evaluate_3d_geometry_report_rebased(
    input: GeometryReportEvalInput<'_>,
) -> anyhow::Result<Geometry3dReportDto> {
    let modeled_len = input.seq_residues.len();
    let full_seq_len = input
        .full_seq_len
        .filter(|&n| n >= modeled_len)
        .unwrap_or(modeled_len);
    let canon_gap_runs =
        canonicalize_polymer_gap_runs(&input.ensemble.state0.gap_runs, modeled_len);
    let mut measured_pairs = measure_requested_contact_pairs(&input, canon_gap_runs.as_ref())?;
    let canonical_span = canonical_envelope_1based_with_segments(
        input.origin_0based,
        modeled_len,
        canon_gap_runs.as_ref(),
        input.ref_segments,
        input.ref_segment_target,
    )
    .and_then(|(s1, e1)| {
        CanonicalSpan1::from_raw_1based(
            u16::try_from(s1).unwrap_or(u16::MAX),
            u16::try_from(e1).unwrap_or(u16::MAX),
        )
    });

    let mut full_atoms0_state = FullChainAtomsState::NotMaterialized;
    let computed_3di;
    let states_3di: &[State3Di] = match input.precomputed_3di {
        Some(s) if s.len() == modeled_len => s,
        _ => {
            let full_atoms0 =
                full_atoms0_state.get_or_reconstruct(&input.ensemble.state0, input.seq_residues)?;
            computed_3di = extract_3di_sequence_with_gaps(full_atoms0, canon_gap_runs.as_ref());
            &computed_3di
        }
    };
    let state3di_prefix_32: String = states_3di
        .iter()
        .take(32)
        .map(|s| s.to_ascii_char())
        .collect();

    let conformation_comparison = evaluate_variant_conformation_comparison(
        input.ensemble,
        input.seq_residues,
        &mut full_atoms0_state,
    )?;

    let full_atoms0 =
        full_atoms0_state.get_or_reconstruct(&input.ensemble.state0, input.seq_residues)?;
    let spatial = build_spatial_and_cofactor_summary(&input, full_atoms0, canon_gap_runs.as_ref());
    stamp_intrachain_pair_site_contexts(
        &input,
        &mut measured_pairs,
        full_atoms0,
        canon_gap_runs.as_ref(),
        &spatial.hotspots,
    );
    let bound_cofactors = input
        .bound_cofactors
        .iter()
        .map(|c| c.as_str().to_owned())
        .collect();

    let unresolved_spans = pvault_3d::derive_unresolved_polymer_spans(
        input.origin_0based,
        modeled_len,
        canon_gap_runs.as_ref(),
        input.ref_segments,
        input.ref_segment_target,
    );

    Ok(Geometry3dReportDto {
        seq_id: input.seq_id,
        accession: input.accession,
        seq_len: full_seq_len,
        modeled_len,
        coordinate_frame: input.coordinate_frame,
        canonical_span,
        anchor_stride: ANCHOR_STRIDE,
        pair_distances: measured_pairs.dtos,
        state3di_prefix_32,
        conformation_comparison,
        spatial_conservation: Some(spatial.spatial_summary),
        bound_cofactors,
        cofactor_contact_positions: spatial.cofactor_contact_positions,
        constellation_matched: None,
        constellation_matches: Vec::new(),
        constellation_alternatives: Vec::new(),
        polymer_gap_runs: canon_gap_runs.into_owned(),
        unresolved_spans,
        partner_accession: None,
        interface_cutoff_a: None,
        interchain_contacts: Vec::new(),
        total_interchain_contacts: None,
        interchain_contacts_truncated: false,
        interchain_contacts_artifact_uri: None,
    })
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, conformational hinge RMSD, and an optional 3D [`pvault_3d::ConstellationSpec`]
    /// directly on a `.p3d` chain or domain slice (`INV-GEOM-COORD-PROJECTION-1`).
    pub fn measure_chain_geometry_with_constellation(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| GeometryCoordError::InvalidSelectorSyntax(selector.to_owned()))?;
        self.measure_chain_geometry_by_selector_with_constellation(
            parsed,
            contact_pairs,
            constellation,
        )
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, and conformational hinge RMSD from a strongly-typed [`P3dChainSelector`].
    pub fn measure_chain_geometry_by_selector(
        &self,
        selector: P3dChainSelector<'_>,
        contact_pairs: &[ResidueContactQuery],
    ) -> anyhow::Result<Geometry3dReportDto> {
        self.measure_chain_geometry_by_selector_with_constellation(selector, contact_pairs, None)
    }

    fn measure_chain_geometry_by_selector_with_constellation(
        &self,
        selector: P3dChainSelector<'_>,
        contact_pairs: &[ResidueContactQuery],
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let resolved = self.resolve_and_load_chain_by_p3d_selector(selector)?;
        let ref_segment_target = match selector {
            P3dChainSelector::ByChainId(_) => RefSegmentTarget::PrimaryAccession,
            P3dChainSelector::ByAccession(raw) => RefSegmentTarget::AccessionOrPrimary(
                AccessionDomainQuery::parse(raw).bare_accession,
            ),
        };
        Self::measure_resolved_chain_geometry(
            resolved,
            ref_segment_target,
            contact_pairs,
            constellation,
        )
    }

    /// Evaluates 3D geometry, spatial conservation, and an optional 3D
    /// [`pvault_3d::ConstellationSpec`] directly from a pre-resolved
    /// [`crate::p3d::ResolvedP3dChain`] (`INV-GEOM-COORD-PROJECTION-1`).
    pub fn measure_resolved_chain_geometry(
        resolved: crate::p3d::ResolvedP3dChain,
        ref_segment_target: RefSegmentTarget<'_>,
        contact_pairs: &[ResidueContactQuery],
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let origin_0based = resolved.span.start().get();
        let coordinate_frame = if !resolved.ref_segments.is_empty()
            || resolved.secondary_accession.is_some()
            || matches!(
                resolved.source,
                pvault_core::types::StructureSource::AfdbSwissProt
                    | pvault_core::types::StructureSource::AfdbProteome
            ) {
            GeometryCoordinateFrame::CanonicalUniprot
        } else {
            GeometryCoordinateFrame::Chain1Based
        };
        let mut porphyrin_direct_metal_contacts_0based: Vec<u16> = resolved
            .ligand_contacts
            .iter()
            .filter(|lig| lig.code.is_porphyrin_heme())
            .flat_map(|lig| lig.direct_metal_contact_positions.iter().copied())
            .collect();
        porphyrin_direct_metal_contacts_0based.sort_unstable();
        porphyrin_direct_metal_contacts_0based.dedup();
        let full_seq_len =
            usize::from(resolved.full_chain_len).max(usize::from(resolved.seqres_full_len));
        let full_seq_len = (full_seq_len >= resolved.residues.len()).then_some(full_seq_len);
        let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: resolved.chain_id.get(),
            accession: resolved.accession,
            coordinate_frame,
            origin_0based,
            full_seq_len,
            seq_residues: &resolved.residues,
            ensemble: &resolved.ensemble,
            precomputed_3di: Some(&resolved.states_3di),
            contact_pairs,
            col_entropies: None,
            atom_to_centroid_col: None,
            is_experimental: resolved.source.is_experimental(),
            termini: resolved.termini,
            signal_peptide_override: SignalPeptideOverride::Predicted,
            bound_cofactors: &resolved.bound_cofactors,
            raw_cofactor_contacts_0based: &resolved.cofactor_contact_positions,
            porphyrin_direct_metal_contacts_0based: &porphyrin_direct_metal_contacts_0based,
            authoritative_disulfide_pairs: &resolved.disulfide_pairs,
            authoritative_interchain_disulfide_positions: &resolved.interchain_disulfide_positions,
            ref_segments: &resolved.ref_segments,
            ref_segment_target,
        })?;
        if let Some(spec) = constellation {
            let eval_frame = if resolved.ref_segments.is_empty() {
                ConstellationEvalFrame::Linear { origin_0based }
            } else {
                ConstellationEvalFrame::RefSegments {
                    ref_segments: &resolved.ref_segments,
                    target: ref_segment_target,
                }
            };
            let ranked = if spec.matches_stage1_in_frame(
                &resolved.residues,
                eval_frame,
                &report.polymer_gap_runs,
            ) {
                let atoms = resolved
                    .ensemble
                    .state0
                    .reconstruct_full(&resolved.residues)?;
                spec.evaluate_stage2_match_ranked_in_frame(
                    &resolved.residues,
                    &atoms,
                    eval_frame,
                    &report.polymer_gap_runs,
                    None,
                    pvault_3d::MAX_RANKED_CONSTELLATION_TOP_K,
                )
            } else {
                Vec::new()
            };
            report.set_constellation_evaluation(ranked);
        }
        Ok(report)
    }

    /// Formats an explicit atomistic `PDB` string (`N, CA, C, O, CB` + `REMARK 800` provenance)
    /// from a pre-resolved [`crate::p3d::ResolvedP3dChain`] and `state_idx`.
    pub fn format_resolved_chain_pdb(
        &self,
        resolved: &crate::p3d::ResolvedP3dChain,
        state_idx: u16,
    ) -> anyhow::Result<String> {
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

    /// Exports an explicit atomistic `PDB` string (`N, CA, C, O, CB` + `REMARK 800` provenance)
    /// directly for a `.p3d` chain or domain slice.
    pub fn export_chain_pdb(&self, selector: &str, state_idx: u16) -> anyhow::Result<String> {
        let resolved = self.resolve_and_load_chain_by_selector(selector)?;
        self.format_resolved_chain_pdb(&resolved, state_idx)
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
        Ok(self
            .chain_hinge_metrics_with_view(view, chain_id)?
            .hinge_backbone_rmsd)
    }

    /// Computes both active hinge residue count (`State 1` active mask `POPCNT`) and `State 0..=1`
    /// anchored backbone RMSD from a single coalesced `.p3d.pack` fetch (`INV-P3D-STATE0-HINGE-6`).
    /// Returns zeros immediately if `conf_count < 2`.
    pub fn chain_hinge_metrics_with_view(
        &self,
        view: &P3dPinnedIndexView<'_>,
        chain_id: P3dChainId,
    ) -> anyhow::Result<P3dHingeMetrics> {
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        if view.soa_3d().conf_count(chain_id.get() as usize) < 2 {
            return Ok(P3dHingeMetrics {
                active_hinge_residues: 0,
                hinge_backbone_rmsd: 0.0,
            });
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
        let active_hinge_residues =
            ConformationDelta::active_residue_count_from_bytes(state1_slice)?;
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
        Ok(P3dHingeMetrics {
            active_hinge_residues,
            hinge_backbone_rmsd: compute_backbone_rmsd(&coords0, &coords1),
        })
    }
}

/// Combined `State 0..=1` hinge residue count and anchored backbone RMSD computed from a single
/// coalesced `.p3d.pack` fetch (`INV-P3D-STATE0-HINGE-6`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct P3dHingeMetrics {
    pub active_hinge_residues: u32,
    pub hinge_backbone_rmsd: f32,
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
        assert_eq!(report.pair_distances[0].r1.get(), 1);
        assert_eq!(report.pair_distances[0].r2.get(), 6);
        assert_eq!(report.pair_distances[0].anchor_blocks_decoded, [0, 0]);
        assert!(report.pair_distances[0].ca_ca_angstroms > 0.0);

        let p_oob = ResidueContactQuery::from_1based(1, 7)
            .ok_or_else(|| anyhow::anyhow!("expected non-zero 1-based pair"))?;
        let oob_err =
            evaluate_3d_geometry_report(1, "TEST_1".to_owned(), &seq, &ensemble, None, &[p_oob])
                .expect_err("oob must fail");
        assert_eq!(
            oob_err.downcast_ref::<GeometryCoordError>(),
            Some(&GeometryCoordError::OutOfCanonicalSpan {
                requested_1based: 7,
                span_start_1based: 1,
                span_end_1based: 6,
            })
        );
        Ok(())
    }

    #[test]
    fn test_rebased_geometry_report_gap_inversion_and_homogeneous_canonical_coords()
    -> anyhow::Result<()> {
        let seq = vec![Residue::C; 12];
        let atoms = synthesize_ideal_backbone(&seq, &[(-1.0, -0.8, core::f32::consts::PI); 12]);
        let mut state0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)?;
        // Origin 694 (1-based 695), 12 modeled atoms with a 6-residue missing loop at atom_idx = 6
        // -> modeled 1-based positions: 695..=700 (atoms 0..6) and 707..=712 (atoms 6..12), gap 701..=706!
        state0.gap_runs = vec![PolymerGapRun::new(6, 6)];
        let ensemble = StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        };

        let gap_pair = ResidueContactQuery::from_1based(695, 703).expect("valid pair");
        let gap_err = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: 42,
            accession: "1M17_A".to_owned(),
            coordinate_frame: GeometryCoordinateFrame::CanonicalUniprot,
            origin_0based: 694,
            full_seq_len: None,
            seq_residues: &seq,
            ensemble: &ensemble,
            precomputed_3di: None,
            contact_pairs: &[gap_pair],
            col_entropies: None,
            atom_to_centroid_col: None,
            is_experimental: true,
            termini: SequenceTermini::NONE,
            signal_peptide_override: SignalPeptideOverride::Predicted,
            bound_cofactors: &[],
            raw_cofactor_contacts_0based: &[0, 6],
            porphyrin_direct_metal_contacts_0based: &[],
            authoritative_disulfide_pairs: &[],
            authoritative_interchain_disulfide_positions: &[],
            ref_segments: &[],
            ref_segment_target: RefSegmentTarget::PrimaryAccession,
        })
        .expect_err("gap residue must return UnmodeledPolymerGap");
        assert_eq!(
            gap_err.downcast_ref::<GeometryCoordError>(),
            Some(&GeometryCoordError::UnmodeledPolymerGap {
                requested_1based: 703,
                gap_start_1based: 701,
                gap_end_1based: 706,
            })
        );

        let valid_pair = ResidueContactQuery::from_1based(695, 707).expect("valid pair");
        let report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: 42,
            accession: "1M17_A".to_owned(),
            coordinate_frame: GeometryCoordinateFrame::CanonicalUniprot,
            origin_0based: 694,
            full_seq_len: None,
            seq_residues: &seq,
            ensemble: &ensemble,
            precomputed_3di: None,
            contact_pairs: &[valid_pair],
            col_entropies: None,
            atom_to_centroid_col: None,
            is_experimental: true,
            termini: SequenceTermini::NONE,
            signal_peptide_override: SignalPeptideOverride::Predicted,
            bound_cofactors: &[],
            raw_cofactor_contacts_0based: &[0, 6],
            porphyrin_direct_metal_contacts_0based: &[],
            authoritative_disulfide_pairs: &[],
            authoritative_interchain_disulfide_positions: &[],
            ref_segments: &[],
            ref_segment_target: RefSegmentTarget::PrimaryAccession,
        })?;
        assert_eq!(report.seq_len, 12);
        assert_eq!(
            report.canonical_span,
            CanonicalSpan1::from_raw_1based(695, 712)
        );
        assert_eq!(report.pair_distances[0].r1.get(), 695);
        assert_eq!(report.pair_distances[0].r2.get(), 707);
        assert_eq!(
            report
                .cofactor_contact_positions
                .iter()
                .copied()
                .map(CanonicalPos1::get)
                .collect::<Vec<_>>(),
            vec![695, 707]
        );
        Ok(())
    }

    fn find_cxxc_rotamer_pair(
        a: &pvault_3d::nerf::BackboneResidueAtoms,
        b: &pvault_3d::nerf::BackboneResidueAtoms,
        target_sg_dist: f32,
        require_covalent_geom: bool,
    ) -> (f32, f32, f32) {
        use pvault_3d::hse::{
            CryoEmTwilightPolicy, CysPairGeometryVerdict, CysPairSeparation,
            evaluate_cys_pair_geometry,
        };
        use pvault_3d::nerf::dist_sq;
        use pvault_3d::sidechain::reconstruct_cys_sg;
        for s1 in -36..=36 {
            for s2 in -36..=36 {
                let c1 = (s1 as f32) * 5.0 * core::f32::consts::PI / 180.0;
                let c2 = (s2 as f32) * 5.0 * core::f32::consts::PI / 180.0;
                if let (Some(sg1), Some(sg2)) =
                    (reconstruct_cys_sg(a, c1), reconstruct_cys_sg(b, c2))
                {
                    let d_sg = dist_sq(sg1, sg2).sqrt();
                    if (d_sg - target_sg_dist).abs() < 0.12 {
                        if require_covalent_geom
                            && !matches!(
                                evaluate_cys_pair_geometry(
                                    a,
                                    b,
                                    Some(sg1),
                                    Some(sg2),
                                    CysPairSeparation::Intrachain { effective_sep: 3 },
                                    CryoEmTwilightPolicy::StrictCutoffOnly,
                                ),
                                CysPairGeometryVerdict::VerifiedDisulfide(_)
                            )
                        {
                            continue;
                        }
                        return (c1, c2, d_sg);
                    }
                }
            }
        }
        panic!("no CXXC rotamer pair found near SG-SG = {target_sg_dist} Å");
    }

    #[test]
    fn test_geometry_report_wires_chi_frame_rejecting_reduced_cxxc_false_disulfide()
    -> anyhow::Result<()> {
        use pvault_3d::nerf::dist_sq;

        // 10-residue continuous CXXC active-site turn (Cys at indices 2 and 5, sep = 3):
        // places CB2 and CB5 at ~4.09 Å (<= 4.20 Å, CA2-CA5 ~5.80 Å <= 6.50 Å) so
        // Cβ-fallback without chi_frame falsely calls a disulfide, reproducing reduced
        // 1ERT_A Cys32-Cys35.
        let deg = core::f32::consts::PI / 180.0;
        let pi = core::f32::consts::PI;
        let mut seq = vec![Residue::A; 10];
        seq[2] = Residue::C;
        seq[5] = Residue::C;
        let mut torsions = [(-60.0 * deg, -45.0 * deg, pi); 10];
        torsions[2] = (-60.0 * deg, -30.0 * deg, pi);
        torsions[3] = (60.0 * deg, 0.0, pi);
        torsions[4] = (-120.0 * deg, -30.0 * deg, pi);
        torsions[5] = (-60.0 * deg, -45.0 * deg, pi);
        let ideal = synthesize_ideal_backbone(&seq, &torsions);
        let base_frame = AnchoredTorsionFrame::from_cartesian(&seq, &ideal, None)?;
        let recon = base_frame.reconstruct_full(&seq)?;
        let cb_dist = dist_sq(recon[2].cb, recon[5].cb).sqrt();
        assert!(
            cb_dist <= 4.20,
            "3_10-turn CXXC must place CB2-CB5 <= 4.20 Å to exercise Cβ-fallback, got {cb_dist:.3}"
        );

        // Confirm that without chi_frame, Cβ-fallback would falsely call a disulfide:
        let (_, no_chi_summary) =
            pvault_3d::compute_spatial_conservation_hse_sap_in::<Canonical>(&HseSapInput {
                residues: Some(&seq),
                ..HseSapInput::new(&recon)
            });
        assert_eq!(
            no_chi_summary.disulfide_pairs_total_count, 1,
            "Without chi_frame, CB-CB = {cb_dist:.2} Å must trigger Cβ-fallback false disulfide"
        );

        let (red_c1, red_c2, red_sg) = find_cxxc_rotamer_pair(&recon[2], &recon[5], 3.92, false);
        let (ox_c1, ox_c2, ox_sg) = find_cxxc_rotamer_pair(&recon[2], &recon[5], 2.04, true);
        assert!(red_sg > 3.7 && red_sg < 4.1, "reduced SG-SG = {red_sg}");
        assert!(ox_sg > 1.85 && ox_sg < 2.25, "oxidized SG-SG = {ox_sg}");

        let eval_with_chis = |acc: &str, c1: f32, c2: f32| -> anyhow::Result<u16> {
            let mut chis = vec![[0.0_f32; 4]; seq.len()];
            chis[2][0] = c1;
            chis[5][0] = c2;
            let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &recon, Some(&chis))?;
            let ens = StoredEnsemble3D {
                state0,
                variant_deltas: Vec::new(),
            };
            let rep = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
                seq_id: 1,
                accession: acc.to_owned(),
                coordinate_frame: GeometryCoordinateFrame::CanonicalUniprot,
                origin_0based: 29,
                full_seq_len: None,
                seq_residues: &seq,
                ensemble: &ens,
                precomputed_3di: None,
                contact_pairs: &[],
                col_entropies: None,
                atom_to_centroid_col: None,
                is_experimental: true,
                termini: SequenceTermini::NONE,
                signal_peptide_override: SignalPeptideOverride::Predicted,
                bound_cofactors: &[],
                raw_cofactor_contacts_0based: &[],
                porphyrin_direct_metal_contacts_0based: &[],
                authoritative_disulfide_pairs: &[],
                authoritative_interchain_disulfide_positions: &[],
                ref_segments: &[],
                ref_segment_target: RefSegmentTarget::PrimaryAccession,
            })?;
            Ok(rep
                .spatial_conservation
                .expect("spatial summary")
                .disulfide_pairs_total_count)
        };

        assert_eq!(
            eval_with_chis("1ERT_A", red_c1, red_c2)?,
            0,
            "Reduced CXXC (CB={cb_dist:.2} Å, SG={red_sg:.2} Å) must NOT be called a disulfide"
        );
        assert_eq!(
            eval_with_chis("1ERU_A", ox_c1, ox_c2)?,
            1,
            "Oxidized CXXC (SG={ox_sg:.2} Å) must be detected as a covalent disulfide"
        );
        Ok(())
    }

    #[test]
    fn state3di_prefix_32_emits_canonical_foldseek_and_roundtrips_into_motif_3di()
    -> anyhow::Result<()> {
        use pvault_core::prosite::PrositePattern;
        use pvault_core::types::State3Di;

        // Exercise all 20 canonical Foldseek 3Di states (0..20) + Unknown (20 -> 'X').
        let mut states_3di: Vec<State3Di> = (0..20u8)
            .map(|i| State3Di::from_u8(i).expect("valid concrete state"))
            .collect();
        states_3di.push(State3Di::Unknown);
        let seq = vec![Residue::A; states_3di.len()];
        let atoms = synthesize_ideal_backbone(&seq, &[(-1.0, -0.8, core::f32::consts::PI); 21]);
        let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)?;
        let ensemble = StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        };

        let report = evaluate_3d_geometry_report(
            7,
            "FOLDSEEK_3DI_RT".to_owned(),
            &seq,
            &ensemble,
            Some(&states_3di),
            &[],
        )?;
        assert_eq!(report.state3di_prefix_32, "ACDEFGHIKLMNPQRSTVWYX");

        // Exported Foldseek 3Di string round-trips directly into motif_3di (`X` -> `x` wildcard).
        let query_pat = report.state3di_prefix_32.replace('X', "x");
        let compiled = PrositePattern::compile_3di(&query_pat)?;
        assert!(compiled.is_match_3di(&states_3di));
        Ok(())
    }

    #[test]
    fn lane_a_n_terminal_sp_excision_guards_gaps_curated_override_and_chimeras() {
        let sp_seq: Vec<Residue> = "MKKLLLAALLLVLCAAASAQAAADKGEVKAAKDKGEVKAAKDKGEVKAAK"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let eval = |origin: u16,
                    gaps: &[PolymerGapRun],
                    ov: SignalPeptideOverride,
                    segs: &[RawRefSeqSegment],
                    tgt: RefSegmentTarget<'_>| {
            build_n_terminal_sp_excised_mask(&SignalPeptideExcisionInput {
                origin_0based: origin,
                seq_residues: &sp_seq,
                canon_gap_runs: gaps,
                termini: SequenceTermini::INTACT_N,
                signal_peptide_override: ov,
                ref_segments: segs,
                ref_segment_target: tgt,
            })
        };

        let mask_ok = eval(
            0,
            &[],
            SignalPeptideOverride::Predicted,
            &[],
            RefSegmentTarget::PrimaryAccession,
        )
        .expect("canonical Sec/SPI precursor must excise N-terminal SP");
        assert!(mask_ok[0] && mask_ok[13]);
        assert!(!mask_ok[sp_seq.len() - 1]);

        assert!(
            eval(
                374,
                &[],
                SignalPeptideOverride::Predicted,
                &[],
                RefSegmentTarget::PrimaryAccession
            )
            .is_none()
        );
        let curated_no = SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            cleavage_end: None,
        };
        assert!(eval(0, &[], curated_no, &[], RefSegmentTarget::PrimaryAccession).is_none());
        assert!(
            eval(
                0,
                &[PolymerGapRun::new(0, 4)],
                SignalPeptideOverride::Predicted,
                &[],
                RefSegmentTarget::PrimaryAccession
            )
            .is_none()
        );
        assert!(
            eval(
                0,
                &[PolymerGapRun::new(8, 3)],
                SignalPeptideOverride::Predicted,
                &[],
                RefSegmentTarget::PrimaryAccession
            )
            .is_none()
        );

        let target_seg = RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("TARGET1").expect("acc"),
            chain_atom_start: 20,
            chain_atom_end: u16::try_from(sp_seq.len()).expect("len"),
            ref_start_1based: 1,
            ref_end_1based: u16::try_from(sp_seq.len() - 20).expect("len"),
            flags: pvault_core::types::REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        };
        let foreign_seg = RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("FOREIGN").expect("acc"),
            chain_atom_start: 0,
            chain_atom_end: 20,
            ref_start_1based: 1,
            ref_end_1based: 20,
            flags: 0,
            reserved: [0; 7],
        };
        let segs = [foreign_seg, target_seg];
        assert!(
            eval(
                0,
                &[],
                SignalPeptideOverride::Predicted,
                &segs,
                RefSegmentTarget::ExactAccession("TARGET1"),
            )
            .is_none()
        );
    }

    fn mk_lane_g_resolved_chain(
        seq: &[Residue],
        state0: &AnchoredTorsionFrame,
        acc: &str,
        sec: Option<&str>,
        source: pvault_core::types::StructureSource,
        origin_0: u16,
    ) -> crate::p3d::ResolvedP3dChain {
        use pvault_core::types::{CanonicalSpan0, LicenseKind, SeqHash64};
        let len_u16 = u16::try_from(seq.len()).expect("len");
        crate::p3d::ResolvedP3dChain {
            chain_id: P3dChainId::new(0).expect("cid"),
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: String::new(),
            tax_id: None,
            seq_hash: SeqHash64::compute(seq),
            span: CanonicalSpan0::from_raw(origin_0, origin_0 + len_u16).expect("span"),
            full_chain_len: len_u16,
            seqres_full_len: len_u16,
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            termini: SequenceTermini::NONE,
            mean_plddt: None,
            mean_b_factor: None,
            col0_quality_q: 95,
            col1_worst_quality_q: 95,
            resolution: None,
            release_date: None,
            source,
            license: LicenseKind::Cc0PublicDomain,
            residues: seq.to_vec(),
            state_roles: Vec::new(),
            states_3di: vec![State3Di::from_u8(0).expect("state"); seq.len()],
            ensemble: StoredEnsemble3D {
                state0: state0.clone(),
                variant_deltas: Vec::new(),
            },
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
            ref_segments: Vec::new(),
        }
    }

    #[test]
    fn lane_g_geometry_r1_r2_aa_and_coordinate_frame_provenance() -> anyhow::Result<()> {
        use crate::p3d::StructureVaultReader;
        use pvault_core::types::StructureSource;

        let seq: Vec<Residue> = "AAAAAAAAAAAGDAAAAAAA"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let atoms = synthesize_ideal_backbone(&seq, &[(-1.0, -0.8, core::f32::consts::PI); 20]);
        let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)?;

        let pair_13_14 = ResidueContactQuery::from_1based(13, 14).expect("pair");
        let rep_1gim =
            StructureVaultReader::<crate::p3d::LocalP3dMmapStorage>::measure_resolved_chain_geometry(
                mk_lane_g_resolved_chain(
                    &seq,
                    &state0,
                    "1GIM_A",
                    Some("P0A7D4"),
                    StructureSource::WwPdb,
                    1,
                ),
                RefSegmentTarget::PrimaryAccession,
                &[pair_13_14],
                None,
            )?;
        assert_eq!(
            rep_1gim.coordinate_frame,
            GeometryCoordinateFrame::CanonicalUniprot
        );
        assert_eq!(rep_1gim.pair_distances[0].r1.get(), 13);
        assert_eq!(rep_1gim.pair_distances[0].r1_aa, 'G');
        assert_eq!(rep_1gim.pair_distances[0].r2.get(), 14);
        assert_eq!(rep_1gim.pair_distances[0].r2_aa, 'D');

        for (acc, origin_0, r1, r2) in [("9XYZ_A", 0u16, 12u16, 13u16), ("9XYZ_B", 13, 25, 26)] {
            let rep = StructureVaultReader::<crate::p3d::LocalP3dMmapStorage>::measure_resolved_chain_geometry(
                mk_lane_g_resolved_chain(&seq, &state0, acc, None, StructureSource::WwPdb, origin_0),
                RefSegmentTarget::PrimaryAccession,
                &[ResidueContactQuery::from_1based(r1, r2).expect("pair")],
                None,
            )?;
            assert_eq!(rep.coordinate_frame, GeometryCoordinateFrame::Chain1Based);
            assert_eq!(rep.pair_distances[0].r1_aa, 'G');
            assert_eq!(rep.pair_distances[0].r2_aa, 'D');
        }

        for af_src in [
            StructureSource::AfdbSwissProt,
            StructureSource::AfdbProteome,
        ] {
            let rep_af = StructureVaultReader::<crate::p3d::LocalP3dMmapStorage>::measure_resolved_chain_geometry(
                mk_lane_g_resolved_chain(&seq, &state0, "AF-P0A7D4-F1", None, af_src, 0),
                RefSegmentTarget::PrimaryAccession,
                &[],
                None,
            )?;
            assert_eq!(
                rep_af.coordinate_frame,
                GeometryCoordinateFrame::CanonicalUniprot
            );
        }
        Ok(())
    }
}
