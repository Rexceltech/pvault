//! 3D Backbone Coordinates, Multi-Conformer Kabsch RMSF, Z-Scored B-Factors, `BioAssembly` 1
//! Oligomer Interfaces, `BioLiP2` Biological Ligand/Metal Contacts, Swiss-Prot Active/Binding
//! Sites, and `PVTOPO01` v2 13-State Orientation Posteriors (`INV-VEP-LEN-BOUNDS-1`,
//! `INV-VEP-PRIVILEGED-MASK-1`).

use crate::types::{
    AuxPresenceFlags, BACKBONE_COORD_FLOATS, MAX_CONFORMERS, NUM_HSE_CHANNELS, NUM_PVTOPO_STATES,
    STATE3DI_UNMODELED_CODE, StructureModality, f16_bits_to_f32, f32_to_f16_bits, pack_dssp_3di_u8,
    residue_aux_bits, unpack_dssp_3di_u8,
};
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{
    PerResidue3dQuality, compute_experimental_bfactor_z_scores, compute_hse_up_down_counts,
    mark_interchain_interface_contacts,
};
use pvault_3d::metrics::compute_kabsch_tm_score;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::biophysics::pvtopo::{
    CoarseTaxonomy, PVTOPO_STRUCT_3D_CHANNELS, PvTopo3dInput, PvTopoInput, PvTopoMsaInput,
    PvTopoScratch, PvTopoWeightsView, infer_pvtopo,
};
use pvault_core::types::{
    ASM_OP_BIOMT_ASSEMBLY1, Construct, ConstructPos0, FrameProjection, P3dChainId, RawAssemblyOp,
    RefSegmentTarget, Residue, SecondaryStructure, StructureSource, canonicalize_polymer_gap_runs,
    translate_canonical_pos_1based_with_segments,
};
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::ResolvedP3dChain;
use pvault_storage::p3d::reader::StructureVaultReader;

/// Minimum anchor coverage required for a secondary experimental conformer (`INV-VEP-LEN-BOUNDS-1`).
const MIN_CONFORMER_COVERAGE: f32 = 0.75;
/// Minimum sequence identity over aligned residues for a secondary conformer (`INV-VEP-LEN-BOUNDS-1`).
const MIN_CONFORMER_IDENTITY: f32 = 0.85;
/// Maximum `BioAssembly` 1 partner instances evaluated per chain to cap viral capsid CPU cost.
const MAX_BIOASSEMBLY_PARTNERS: usize = 16;

/// Extracted 3D coordinates, conformer ensemble, and privileged structural/functional auxiliary
/// targets aligned strictly to the anchor sequence frame `[0..seq_len)`.
#[derive(Clone, Debug, Default)]
pub struct ExtractedStructAndAux {
    pub modality: StructureModality,
    pub num_conformers: u8,
    pub resolution_hundredths: u16,
    pub mean_plddt_x100: u16,
    /// Anchor `[L * 12]` `f32` (`N, CA, C, O × 3`), empty when `modality == None`.
    pub coord_n_ca_c_o_f32: Vec<f32>,
    /// Anchor `[L]` `u8` (`1` = finite backbone coordinates modeled, `0` = unmodeled).
    pub coord_mask_u8: Vec<u8>,
    /// Anchor `[L]` `f16` (`pLDDT` in `[0, 100]` for AFDB, z-scored B-factor for PDB, `0.0` if missing).
    pub coord_qual_f16: Vec<u16>,
    /// Anchor `[L]` `u8` packed canonical `DSSP` (`bits 0..2`) | `(State3Di-v2 << 2)` (`bits 2..7`).
    /// Empty when `modality == None`.
    pub dssp_3di_u8: Vec<u8>,
    /// Anchor `[L * 2]` `f16` normalized `[hse_up, hse_down]` (`min(cnt, 32) / 32.0`, `0.0` unmodeled).
    /// Empty when `modality == None`.
    pub hse_up_down_f16: Vec<u16>,
    /// Secondary conformers `[(num_conformers - 1) * L * 12]` `f32`, Kabsch-aligned to anchor.
    pub sec_conf_n_ca_c_o_f32: Vec<f32>,
    /// Secondary conformers `[(num_conformers - 1) * L]` `u8` coordinate mask.
    pub sec_conf_mask_u8: Vec<u8>,
    /// Per-residue Cα RMSF across Kabsch-superposed conformers (`[L]` `f16`).
    pub conformer_rmsf_f16: Vec<u16>,
    /// Per-residue experimental z-scored B-factor (`[L]` `f16`).
    pub norm_bfactor_z_f16: Vec<u16>,
    /// Per-residue binary target (`bits 0..7`) & validity (`bits 8..10`) bitmask (`residue_aux_bits::*`).
    pub aux_site_flags_u16: Vec<u16>,
    /// `PVTOPO01` v2 13-state marginal posteriors (`[L * 13]` `f16`), empty if omitted.
    pub pvtopo_posteriors_f16: Vec<u16>,
    pub aux_flags: AuxPresenceFlags,
}

/// Swiss-Prot reviewed functional site bitmasks in canonical `UniProt` 0-based coordinates.
#[derive(Clone, Debug, Default)]
pub struct SwissProtSiteMask {
    /// Canonical full-length `UniProt` sequence length (`SQ SEQUENCE N AA`), `0` if absent.
    pub canonical_len: u16,
    pub act_site_pos0: Vec<u16>,
    pub binding_pos0: Vec<u16>,
    pub disulfid_pos0: Vec<u16>,
    pub ptm_pos0: Vec<u16>,
    pub nucleic_bind_pos0: Vec<u16>,
}

/// Reusable scratch buffer for `PVTOPO01` inference and 3D feature construction.
#[derive(Default)]
pub struct StructAuxScratch {
    pvtopo: PvTopoScratch,
    s3d_feat_f32: Vec<f32>,
    s3d_mask: Vec<bool>,
}

impl StructAuxScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Inputs for 3D structure + privileged auxiliary target extraction.
pub struct StructAuxInputs<'a> {
    pub anchor_seq: &'a [Residue],
    pub anchor_cid: Option<P3dChainId>,
    pub secondary_cids: &'a [P3dChainId],
    pub p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub uniprot_stem: Option<&'a str>,
    pub sprot_sites: Option<&'a SwissProtSiteMask>,
    pub sprot_canonical_seq: Option<&'a [Residue]>,
    pub coarse_tax: CoarseTaxonomy,
    pub msa_profile_f32: &'a [f32],
    pub has_msa_col: &'a [bool],
    pub pvtopo_weights: Option<&'a PvTopoWeightsView<'a>>,
}

struct AnchorChainContext {
    chain: ResolvedP3dChain,
    atoms: Vec<BackboneResidueAtoms>,
    chain_to_anchor: Vec<Option<usize>>,
}

/// Extracts all 3D coordinates, secondary Kabsch-aligned experimental conformers + Cα RMSF,
/// z-scored B-factors, `BioAssembly` 1 interfaces, `BioLiP2` ligand/metal sites, Swiss-Prot active &
/// binding sites, and `PVTOPO01` v2 13-state posteriors.
#[must_use]
pub fn extract_struct_and_aux(
    inputs: &StructAuxInputs<'_>,
    scratch: &mut StructAuxScratch,
) -> ExtractedStructAndAux {
    let l = inputs.anchor_seq.len();
    let mut out = ExtractedStructAndAux {
        conformer_rmsf_f16: vec![0u16; l],
        norm_bfactor_z_f16: vec![0u16; l],
        aux_site_flags_u16: vec![0u16; l],
        ..ExtractedStructAndAux::default()
    };

    let anchor_ctx = extract_anchor_3d_and_exp_aux(inputs, &mut out);
    apply_sprot_site_annotations(inputs, anchor_ctx.as_ref(), &mut out);

    let afdb_chain_for_pvtopo = anchor_ctx
        .filter(|ctx| out.modality == StructureModality::AlphaFold && ctx.chain.residues.len() == l)
        .map(|ctx| (ctx.chain, ctx.atoms));

    // Aux Target 4: PVTOPO01 v2 13-state marginal posteriors.
    if let Some(weights) = inputs.pvtopo_weights {
        run_pvtopo_posteriors(
            weights,
            inputs,
            afdb_chain_for_pvtopo.as_ref(),
            scratch,
            &mut out,
        );
    }

    out
}

/// Maps canonical 0-based `UniProt` positions onto `anchor_seq` indices (`INV-VEP-PRIVILEGED-MASK-1`).
///
/// Uses verified correspondence only:
/// 1. Decoded canonical Swiss-Prot sequence (`sprot_canonical_seq`) via exact identity or
///    `FrameProjection` (`>= 70%` anchor coverage and `>= 85%` sequence identity).
/// 2. `PV3DREF1` `chain_ref_segments` piecewise-affine translation on the 3D anchor chain.
/// 3. Full-length un-gapped AFDB chain matching `canonical_len` starting at residue `0`.
///
/// Returns `None` when correspondence cannot be verified (fail-closed: `SPROT_ACTIVE_SITE` stays unset).
fn resolve_canonical_to_anchor_map(
    inputs: &StructAuxInputs<'_>,
    anchor_ctx: Option<&AnchorChainContext>,
    sp_sites: &SwissProtSiteMask,
) -> Option<Vec<Option<usize>>> {
    let anchor_len = inputs.anchor_seq.len();
    if let Some(canon_seq) = inputs.sprot_canonical_seq
        && !canon_seq.is_empty()
        && (sp_sites.canonical_len == 0 || canon_seq.len() == usize::from(sp_sites.canonical_len))
    {
        if canon_seq == inputs.anchor_seq {
            return Some((0..canon_seq.len()).map(Some).collect());
        }
        let proj = project_chain_to_anchor(inputs.anchor_seq, canon_seq);
        let mut aligned = 0usize;
        let mut identical = 0usize;
        for (c_idx, &q_opt) in proj.iter().enumerate() {
            if let Some(q_idx) = q_opt {
                aligned += 1;
                if canon_seq[c_idx] == inputs.anchor_seq[q_idx] {
                    identical += 1;
                }
            }
        }
        if aligned * 100 >= anchor_len * 70 && aligned > 0 && identical * 100 >= aligned * 85 {
            return Some(proj);
        }
    }

    if let (Some(cid), Some(ctx), Some(stem)) = (inputs.anchor_cid, anchor_ctx, inputs.uniprot_stem)
    {
        let ref_segs = inputs.p3d_reader.chain_ref_segments(cid);
        let gap_runs = canonicalize_polymer_gap_runs(
            &ctx.chain.ensemble.state0.gap_runs,
            ctx.chain.residues.len(),
        );
        if !ref_segs.is_empty()
            && ref_segs
                .iter()
                .any(|seg| seg.ref_accession_str().eq_ignore_ascii_case(stem))
        {
            let max_ref1 = ref_segs
                .iter()
                .filter(|seg| seg.ref_accession_str().eq_ignore_ascii_case(stem))
                .map(|seg| seg.ref_end_1based)
                .max()
                .unwrap_or(0);
            let canon_len = usize::from(sp_sites.canonical_len.max(max_ref1));
            let mut map = vec![None; canon_len];
            let mut mapped_any = false;
            for pos1 in 1..=u16::try_from(canon_len).unwrap_or(u16::MAX) {
                if let Ok(atom_idx) = translate_canonical_pos_1based_with_segments(
                    ctx.chain.span.start().get(),
                    ctx.chain.residues.len(),
                    &gap_runs,
                    ref_segs,
                    RefSegmentTarget::ExactAccession(stem),
                    pos1,
                ) && let Some(Some(q_idx)) = ctx.chain_to_anchor.get(atom_idx)
                {
                    map[usize::from(pos1 - 1)] = Some(*q_idx);
                    mapped_any = true;
                }
            }
            if mapped_any {
                return Some(map);
            }
        } else if matches!(
            ctx.chain.source,
            StructureSource::AfdbSwissProt | StructureSource::AfdbProteome
        ) && sp_sites.canonical_len != 0
            && usize::from(sp_sites.canonical_len) == anchor_len
            && ctx.chain.residues.len() == anchor_len
            && ctx.chain.span.start().get() == 0
            && gap_runs.is_empty()
        {
            return Some((0..anchor_len).map(Some).collect());
        }
    }

    None
}

fn apply_sprot_site_annotations(
    inputs: &StructAuxInputs<'_>,
    anchor_ctx: Option<&AnchorChainContext>,
    out: &mut ExtractedStructAndAux,
) {
    let Some(sp_sites) = inputs.sprot_sites else {
        return;
    };
    let Some(canon_to_anchor) = resolve_canonical_to_anchor_map(inputs, anchor_ctx, sp_sites)
    else {
        return;
    };
    stamp_sprot_sites_mapped(sp_sites, &canon_to_anchor, out);
}

fn stamp_sprot_sites_mapped(
    sp_sites: &SwissProtSiteMask,
    canon_to_anchor: &[Option<usize>],
    out: &mut ExtractedStructAndAux,
) {
    out.aux_flags.insert(AuxPresenceFlags::SPROT_ACTIVE_SITE);
    let mut stamp_track = |positions: &[u16], bit: u16| -> bool {
        let mut any = false;
        for &p in positions {
            if let Some(Some(q_idx)) = canon_to_anchor.get(usize::from(p))
                && let Some(slot) = out.aux_site_flags_u16.get_mut(*q_idx)
            {
                *slot |= bit;
                any = true;
            }
        }
        any
    };
    let any_act = stamp_track(&sp_sites.act_site_pos0, residue_aux_bits::SPROT_ACT_SITE);
    let any_bind = stamp_track(&sp_sites.binding_pos0, residue_aux_bits::SPROT_BINDING);
    let any_dis = stamp_track(&sp_sites.disulfid_pos0, residue_aux_bits::SPROT_DISULFID);
    let any_ptm = stamp_track(&sp_sites.ptm_pos0, residue_aux_bits::SPROT_PTM);
    let any_nuc = stamp_track(
        &sp_sites.nucleic_bind_pos0,
        residue_aux_bits::SPROT_NUCLEIC_BIND,
    );
    if any_act || any_bind {
        out.aux_flags
            .insert(AuxPresenceFlags::HAS_POSITIVE_SPROT_SITE);
    }
    if any_dis {
        out.aux_flags
            .insert(AuxPresenceFlags::HAS_POSITIVE_SPROT_DISULFID);
    }
    if any_ptm {
        out.aux_flags
            .insert(AuxPresenceFlags::HAS_POSITIVE_SPROT_PTM);
    }
    if any_nuc {
        out.aux_flags
            .insert(AuxPresenceFlags::HAS_POSITIVE_SPROT_NUCLEIC_BIND);
    }
}

fn extract_anchor_3d_and_exp_aux(
    inputs: &StructAuxInputs<'_>,
    out: &mut ExtractedStructAndAux,
) -> Option<AnchorChainContext> {
    let anchor_cid = inputs.anchor_cid?;
    let chain = inputs.p3d_reader.load_chain(anchor_cid).ok()?;
    let atoms = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    if atoms.len() != chain.residues.len() {
        return None;
    }

    let modality = match chain.source {
        StructureSource::WwPdb => StructureModality::Experimental,
        StructureSource::AfdbSwissProt | StructureSource::AfdbProteome => {
            StructureModality::AlphaFold
        }
        _ => return None,
    };

    let l = inputs.anchor_seq.len();
    let map = project_chain_to_anchor(inputs.anchor_seq, &chain.residues);
    let anchor_bb = populate_anchor_coords_and_quality(l, &atoms, &map, &chain, out)?;
    out.modality = modality;
    out.num_conformers = 1;
    out.resolution_hundredths = chain
        .resolution
        .map_or(0, pvault_core::types::ExperimentalResolution::hundredths);
    out.mean_plddt_x100 = chain.mean_plddt.map_or(0, |p| u16::from(p) * 100);
    out.aux_flags.insert(AuxPresenceFlags::HAS_3D_COORDS);
    populate_canonical_3d_geom_tracks(l, &atoms, &map, &chain, out);

    if modality == StructureModality::Experimental {
        extract_bioassembly_interfaces(inputs.p3d_reader, anchor_cid, &atoms, &map, out);
        extract_biolip2_ligand_metal(inputs.p3d_reader, anchor_cid, &map, out);
        extract_secondary_conformers_and_rmsf(
            inputs.p3d_reader,
            inputs.anchor_seq,
            &anchor_bb,
            inputs.secondary_cids,
            out,
        );
    }
    Some(AnchorChainContext {
        chain,
        atoms,
        chain_to_anchor: map,
    })
}

fn populate_anchor_coords_and_quality(
    l: usize,
    atoms: &[BackboneResidueAtoms],
    map: &[Option<usize>],
    chain: &ResolvedP3dChain,
    out: &mut ExtractedStructAndAux,
) -> Option<Vec<BackboneResidueAtoms>> {
    let mut coord = vec![0.0f32; l * BACKBONE_COORD_FLOATS];
    let mut mask = vec![0u8; l];
    let mut qual = vec![0u16; l];
    let mut anchor_bb = vec![
        BackboneResidueAtoms {
            n: [0.0; 3],
            ca: [0.0; 3],
            c: [0.0; 3],
            o: [0.0; 3],
            cb: [0.0; 3],
        };
        l
    ];

    let quality = chain.quality_track();
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            let zs = compute_experimental_bfactor_z_scores(qs, atoms.len());
            if zs.iter().any(|&v| v.is_finite() && v.abs() > 1e-4) {
                out.aux_flags.insert(AuxPresenceFlags::NORM_BFACTOR);
                Some(zs)
            } else {
                None
            }
        }
        PerResidue3dQuality::PredictedPlddt(_) | PerResidue3dQuality::Unannotated => None,
    };

    let mut modeled_cnt = 0usize;
    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        let bb = &atoms[c_idx];
        if !backbone_atoms_finite(bb) {
            continue;
        }
        write_backbone_floats(&mut coord[q_idx * 12..(q_idx + 1) * 12], bb);
        mask[q_idx] = 1;
        anchor_bb[q_idx] = *bb;
        modeled_cnt += 1;

        match quality {
            PerResidue3dQuality::PredictedPlddt(plddt) => {
                if let Some(&q_byte) = plddt.get(c_idx) {
                    qual[q_idx] = f32_to_f16_bits(f32::from(q_byte));
                }
            }
            PerResidue3dQuality::ExperimentalHalfBFactor(_) => {
                if let Some(ref zs) = exp_z
                    && let Some(&z) = zs.get(c_idx)
                    && z.is_finite()
                {
                    let z_f16 = f32_to_f16_bits(z);
                    qual[q_idx] = z_f16;
                    out.norm_bfactor_z_f16[q_idx] = z_f16;
                    out.aux_site_flags_u16[q_idx] |= residue_aux_bits::BFACTOR_VALID;
                }
            }
            PerResidue3dQuality::Unannotated => {}
        }
    }

    if modeled_cnt == 0 {
        return None;
    }
    out.coord_n_ca_c_o_f32 = coord;
    out.coord_mask_u8 = mask;
    out.coord_qual_f16 = qual;
    Some(anchor_bb)
}

/// Computes canonical `DSSP` (`2-bit`), `State3Di-v2` (`5-bit`), and normalized `HSE_up`/`HSE_down`
/// (`min(cnt, 32) / 32.0`) directly from `pvault-3d` on every 3D-bearing chain and projects onto the
/// anchor sequence frame `[0..l)` (`0` DSSP / `21` 3Di / `[0.0, 0.0]` HSE for unmodeled residues).
fn populate_canonical_3d_geom_tracks(
    l: usize,
    atoms: &[BackboneResidueAtoms],
    map: &[Option<usize>],
    chain: &ResolvedP3dChain,
    out: &mut ExtractedStructAndAux,
) {
    let gap_runs = canonicalize_polymer_gap_runs(&chain.ensemble.state0.gap_runs, atoms.len());
    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, Some(&chain.residues), &gap_runs);
    let hse_up_down = compute_hse_up_down_counts(atoms);
    let computed_3di;
    let states_3di: &[pvault_core::types::State3Di] = if chain.states_3di.len() == atoms.len() {
        &chain.states_3di
    } else {
        computed_3di = extract_3di_sequence_with_gaps(atoms, &gap_runs);
        &computed_3di
    };

    let unmodeled_packed = pack_dssp_3di_u8(0, STATE3DI_UNMODELED_CODE);
    let mut dssp_3di = vec![unmodeled_packed; l];
    let mut hse_f16 = vec![0u16; l * NUM_HSE_CHANNELS];

    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        if out.coord_mask_u8.get(q_idx).copied().unwrap_or(0) == 0 {
            continue;
        }
        let dssp_2bit = match dssp
            .states
            .get(c_idx)
            .copied()
            .unwrap_or(SecondaryStructure::Loop)
        {
            SecondaryStructure::Helix => 1u8,
            SecondaryStructure::Sheet => 2u8,
            SecondaryStructure::Loop | SecondaryStructure::Turn => 3u8,
        };
        let s3di_5bit = states_3di
            .get(c_idx)
            .map_or(STATE3DI_UNMODELED_CODE, |&s| (s as u8).min(20));
        dssp_3di[q_idx] = pack_dssp_3di_u8(dssp_2bit, s3di_5bit);

        let (up, down) = hse_up_down.get(c_idx).copied().unwrap_or((0, 0));
        let h_base = q_idx * NUM_HSE_CHANNELS;
        hse_f16[h_base] = f32_to_f16_bits(f32::from(up.min(32)) / 32.0);
        hse_f16[h_base + 1] = f32_to_f16_bits(f32::from(down.min(32)) / 32.0);
    }

    out.dssp_3di_u8 = dssp_3di;
    out.hse_up_down_f16 = hse_f16;
    out.aux_flags.insert(AuxPresenceFlags::HAS_3D_GEOM_TRACKS);
}

#[inline]
fn backbone_atoms_finite(bb: &BackboneResidueAtoms) -> bool {
    bb.n.iter().all(|v| v.is_finite())
        && bb.ca.iter().all(|v| v.is_finite())
        && bb.c.iter().all(|v| v.is_finite())
        && bb.o.iter().all(|v| v.is_finite())
}

#[inline]
fn write_backbone_floats(dst: &mut [f32], bb: &BackboneResidueAtoms) {
    dst[0..3].copy_from_slice(&bb.n);
    dst[3..6].copy_from_slice(&bb.ca);
    dst[6..9].copy_from_slice(&bb.c);
    dst[9..12].copy_from_slice(&bb.o);
}

fn project_chain_to_anchor(anchor: &[Residue], chain_seq: &[Residue]) -> Vec<Option<usize>> {
    let mut map = vec![None; chain_seq.len()];
    if anchor == chain_seq {
        for (i, slot) in map.iter_mut().enumerate() {
            *slot = Some(i);
        }
        return map;
    }
    let proj = FrameProjection::<Construct, Construct>::build(chain_seq, anchor);
    for (c_idx, slot) in map.iter_mut().enumerate().take(chain_seq.len()) {
        if let Some(c0) = ConstructPos0::try_from_usize(c_idx)
            && let Some(a0) = proj.project_0based(c0)
        {
            let ai = usize::from(a0.get());
            if ai < anchor.len() {
                *slot = Some(ai);
            }
        }
    }
    map
}

#[inline]
fn apply_se3_point(rot: &[f32; 9], trans: &[f32; 3], p: [f32; 3]) -> [f32; 3] {
    [
        rot[0].mul_add(p[0], rot[1].mul_add(p[1], rot[2].mul_add(p[2], trans[0]))),
        rot[3].mul_add(p[0], rot[4].mul_add(p[1], rot[5].mul_add(p[2], trans[1]))),
        rot[6].mul_add(p[0], rot[7].mul_add(p[1], rot[8].mul_add(p[2], trans[2]))),
    ]
}

fn transform_backbone_by_op(
    atoms: &[BackboneResidueAtoms],
    op: &RawAssemblyOp,
) -> Vec<BackboneResidueAtoms> {
    if op.is_exact_identity() {
        return atoms.to_vec();
    }
    atoms
        .iter()
        .map(|bb| BackboneResidueAtoms {
            n: apply_se3_point(&op.rot_3x3, &op.trans, bb.n),
            ca: apply_se3_point(&op.rot_3x3, &op.trans, bb.ca),
            c: apply_se3_point(&op.rot_3x3, &op.trans, bb.c),
            o: apply_se3_point(&op.rot_3x3, &op.trans, bb.o),
            cb: apply_se3_point(&op.rot_3x3, &op.trans, bb.cb),
        })
        .collect()
}

fn extract_bioassembly_interfaces(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    anchor_cid: P3dChainId,
    anchor_atoms: &[BackboneResidueAtoms],
    chain_to_anchor: &[Option<usize>],
    out: &mut ExtractedStructAndAux,
) {
    let Some(meta) = p3d_reader.chain_assembly_meta(anchor_cid) else {
        return;
    };
    if !(meta.has_assembly1_meta() && meta.in_assembly1() && meta.assembly1_total_chains >= 2) {
        return;
    }
    let Some(entry_id) = p3d_reader.assembly_entry_id(anchor_cid) else {
        return;
    };
    let ops = p3d_reader.assembly_ops_for_entry(entry_id);
    if ops.len() < 2 {
        return;
    }

    // Find reference op for anchor_cid (preferring exact identity op).
    let mut self_op_idx: Option<usize> = None;
    for (idx, op) in ops.iter().enumerate() {
        if (op.flags & ASM_OP_BIOMT_ASSEMBLY1) == 0 || !op.is_valid_proper_se3() {
            continue;
        }
        if op.source_chain_id == anchor_cid.get() {
            if op.is_exact_identity() {
                self_op_idx = Some(idx);
                break;
            }
            if self_op_idx.is_none() {
                self_op_idx = Some(idx);
            }
        }
    }
    let Some(my_idx) = self_op_idx else {
        return;
    };
    let world_self = transform_backbone_by_op(anchor_atoms, &ops[my_idx]);
    let mut chain_iface_mask = vec![false; anchor_atoms.len()];
    let mut partners_checked = 0usize;

    for (idx, op) in ops.iter().enumerate() {
        if idx == my_idx || (op.flags & ASM_OP_BIOMT_ASSEMBLY1) == 0 || !op.is_valid_proper_se3() {
            continue;
        }
        if partners_checked >= MAX_BIOASSEMBLY_PARTNERS {
            break;
        }
        let Some(partner_cid) = P3dChainId::new(op.source_chain_id) else {
            continue;
        };
        let partner_atoms = if partner_cid == anchor_cid {
            transform_backbone_by_op(anchor_atoms, op)
        } else if let Ok(p_chain) = p3d_reader.load_chain(partner_cid)
            && let Ok(p_bb) = p_chain.ensemble.state0.reconstruct_full(&p_chain.residues)
        {
            transform_backbone_by_op(&p_bb, op)
        } else {
            continue;
        };
        if partner_atoms.is_empty() {
            continue;
        }
        let _ = mark_interchain_interface_contacts(
            &world_self,
            &partner_atoms,
            8.0,
            &mut chain_iface_mask,
        );
        partners_checked += 1;
    }

    if partners_checked > 0 {
        out.aux_flags
            .insert(AuxPresenceFlags::BIOASSEMBLY_INTERFACE);
        let mut any_contact = false;
        for (c_idx, &is_iface) in chain_iface_mask.iter().enumerate() {
            if is_iface
                && let Some(Some(q_idx)) = chain_to_anchor.get(c_idx)
                && let Some(slot) = out.aux_site_flags_u16.get_mut(*q_idx)
            {
                *slot |= residue_aux_bits::BIOASSEMBLY_INTERFACE;
                any_contact = true;
            }
        }
        if any_contact {
            out.aux_flags
                .insert(AuxPresenceFlags::HAS_POSITIVE_INTERFACE);
        }
    }
}

fn is_metal_ccd_code(ccd: &str) -> bool {
    matches!(
        ccd,
        "ZN" | "MG"
            | "CA"
            | "MN"
            | "FE"
            | "FE2"
            | "CU"
            | "CU1"
            | "CO"
            | "NI"
            | "NA"
            | "K"
            | "CD"
            | "HG"
            | "MO"
            | "W"
            | "V"
            | "SF4"
            | "FES"
            | "F3S"
            | "HEC"
            | "HEM"
    )
}

fn extract_biolip2_ligand_metal(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    anchor_cid: P3dChainId,
    chain_to_anchor: &[Option<usize>],
    out: &mut ExtractedStructAndAux,
) {
    // Experimental PDB100 chains are always evaluated for BioLiP2 contacts; mark presence flag
    // explicitly for every PDB100 chain evaluated against PV3DCOF2.
    out.aux_flags.insert(AuxPresenceFlags::BIOLIP2_LIGAND_METAL);
    let mut any_pos = false;
    for entry in p3d_reader.chain_ligand_entries_iter(anchor_cid) {
        if entry.code.is_non_biological_hetatm() {
            continue;
        }
        let is_porphyrin_or_cluster =
            entry.code.is_porphyrin_heme() || entry.code.is_polynuclear_fe_s_cluster();
        let is_simple_metal = !is_porphyrin_or_cluster
            && (entry.code.is_non_porphyrin_metal_or_cluster()
                || is_metal_ccd_code(entry.code.as_str()));
        let bit = if is_porphyrin_or_cluster {
            residue_aux_bits::BIOLIP2_METAL
        } else if is_simple_metal {
            if !entry.chemistry.is_qualifying_biological_metal() {
                continue;
            }
            residue_aux_bits::BIOLIP2_METAL
        } else {
            residue_aux_bits::BIOLIP2_LIGAND
        };
        for &c_pos in entry.contact_positions {
            if let Some(Some(q_idx)) = chain_to_anchor.get(usize::from(c_pos))
                && let Some(slot) = out.aux_site_flags_u16.get_mut(*q_idx)
            {
                *slot |= bit;
                any_pos = true;
            }
        }
    }
    if any_pos {
        out.aux_flags
            .insert(AuxPresenceFlags::HAS_POSITIVE_LIGAND_OR_METAL);
    }
}

struct ConformerRmsfAcc {
    sum_ca: Vec<[f64; 3]>,
    sum_sq: Vec<f64>,
    cnt_ca: Vec<u32>,
}

impl ConformerRmsfAcc {
    fn from_anchor(anchor_bb: &[BackboneResidueAtoms], mask: &[u8]) -> Self {
        let l = anchor_bb.len();
        let mut acc = Self {
            sum_ca: vec![[0.0; 3]; l],
            sum_sq: vec![0.0; l],
            cnt_ca: vec![0; l],
        };
        for i in 0..l {
            if mask[i] != 0 {
                acc.push_ca(i, anchor_bb[i].ca);
            }
        }
        acc
    }

    #[inline]
    fn push_ca(&mut self, idx: usize, p: [f32; 3]) {
        self.sum_ca[idx][0] += f64::from(p[0]);
        self.sum_ca[idx][1] += f64::from(p[1]);
        self.sum_ca[idx][2] += f64::from(p[2]);
        self.sum_sq[idx] += f64::from(p[0]).mul_add(
            f64::from(p[0]),
            f64::from(p[1]).mul_add(f64::from(p[1]), f64::from(p[2]) * f64::from(p[2])),
        );
        self.cnt_ca[idx] += 1;
    }

    fn finalize_into(&self, out: &mut ExtractedStructAndAux) {
        out.aux_flags.insert(AuxPresenceFlags::CONFORMER_RMSF);
        for (i, &cnt) in self.cnt_ca.iter().enumerate() {
            if cnt < 2 {
                continue;
            }
            let n = f64::from(cnt);
            let mx = self.sum_ca[i][0] / n;
            let my = self.sum_ca[i][1] / n;
            let mz = self.sum_ca[i][2] / n;
            let var = (self.sum_sq[i] / n - (mx * mx + my * my + mz * mz)).max(0.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "C-alpha RMSF in Angstroms is non-negative and bounded"
            )]
            let rmsf = var.sqrt() as f32;
            out.conformer_rmsf_f16[i] = f32_to_f16_bits(rmsf);
            out.aux_site_flags_u16[i] |= residue_aux_bits::RMSF_VALID;
        }
    }
}

fn extract_secondary_conformers_and_rmsf(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    anchor_seq: &[Residue],
    anchor_bb: &[BackboneResidueAtoms],
    secondary_cids: &[P3dChainId],
    out: &mut ExtractedStructAndAux,
) {
    let l = anchor_seq.len();
    let max_extra = MAX_CONFORMERS.saturating_sub(1);
    if secondary_cids.is_empty() || max_extra == 0 || l == 0 {
        return;
    }
    let anchor_modeled = out.coord_mask_u8.iter().filter(|&&m| m != 0).count();
    if anchor_modeled < 16 {
        return;
    }

    let mut rmsf_acc = ConformerRmsfAcc::from_anchor(anchor_bb, &out.coord_mask_u8);
    let mut admitted_extra = 0usize;
    for &sec_cid in secondary_cids {
        if admitted_extra >= max_extra {
            break;
        }
        if append_one_secondary_conformer(
            p3d_reader,
            sec_cid,
            anchor_seq,
            anchor_bb,
            anchor_modeled,
            &mut rmsf_acc,
            out,
        ) {
            admitted_extra += 1;
        }
    }

    if admitted_extra > 0 {
        out.num_conformers = u8::try_from(1 + admitted_extra).unwrap_or(1);
        rmsf_acc.finalize_into(out);
    }
}

fn append_one_secondary_conformer(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    sec_cid: P3dChainId,
    anchor_seq: &[Residue],
    anchor_bb: &[BackboneResidueAtoms],
    anchor_modeled: usize,
    rmsf_acc: &mut ConformerRmsfAcc,
    out: &mut ExtractedStructAndAux,
) -> bool {
    let Ok(chain) = p3d_reader.load_chain(sec_cid) else {
        return false;
    };
    let Ok(atoms) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
        return false;
    };
    if atoms.len() != chain.residues.len() {
        return false;
    }

    let map = project_chain_to_anchor(anchor_seq, &chain.residues);
    let mut aligned_anchor_bb = Vec::new();
    let mut aligned_sec_bb = Vec::new();
    let mut aligned_pairs: Vec<(usize, usize)> = Vec::new();
    let mut identical = 0usize;

    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        if out.coord_mask_u8[q_idx] == 0 || !backbone_atoms_finite(&atoms[c_idx]) {
            continue;
        }
        if chain.residues[c_idx] == anchor_seq[q_idx] {
            identical += 1;
        }
        aligned_anchor_bb.push(anchor_bb[q_idx]);
        aligned_sec_bb.push(atoms[c_idx]);
        aligned_pairs.push((c_idx, q_idx));
    }

    let cov = (aligned_pairs.len() as f32) / (anchor_modeled as f32);
    let id = if aligned_pairs.is_empty() {
        0.0
    } else {
        (identical as f32) / (aligned_pairs.len() as f32)
    };
    if cov < MIN_CONFORMER_COVERAGE || id < MIN_CONFORMER_IDENTITY || aligned_pairs.len() < 16 {
        return false;
    }

    // `compute_kabsch_tm_score(ref_a, target_b)` fits `(R, t)` mapping `target_b` -> `ref_a`.
    let tm = compute_kabsch_tm_score(&aligned_anchor_bb, &aligned_sec_bb);
    let r_mat = tm.rotation.to_rotation_matrix();
    let rot_flat = [
        r_mat[0][0],
        r_mat[0][1],
        r_mat[0][2],
        r_mat[1][0],
        r_mat[1][1],
        r_mat[1][2],
        r_mat[2][0],
        r_mat[2][1],
        r_mat[2][2],
    ];
    if !rot_flat.iter().all(|v| v.is_finite()) || !tm.translation.iter().all(|v| v.is_finite()) {
        return false;
    }

    let l = anchor_seq.len();
    let conf_coord_base = out.sec_conf_n_ca_c_o_f32.len();
    let conf_mask_base = out.sec_conf_mask_u8.len();
    out.sec_conf_n_ca_c_o_f32
        .resize(conf_coord_base + l * BACKBONE_COORD_FLOATS, 0.0);
    out.sec_conf_mask_u8.resize(conf_mask_base + l, 0);

    for &(c_idx, q_idx) in &aligned_pairs {
        let bb = &atoms[c_idx];
        let tr = BackboneResidueAtoms {
            n: apply_se3_point(&rot_flat, &tm.translation, bb.n),
            ca: apply_se3_point(&rot_flat, &tm.translation, bb.ca),
            c: apply_se3_point(&rot_flat, &tm.translation, bb.c),
            o: apply_se3_point(&rot_flat, &tm.translation, bb.o),
            cb: apply_se3_point(&rot_flat, &tm.translation, bb.cb),
        };
        if !backbone_atoms_finite(&tr) {
            continue;
        }
        write_backbone_floats(
            &mut out.sec_conf_n_ca_c_o_f32
                [conf_coord_base + q_idx * 12..conf_coord_base + (q_idx + 1) * 12],
            &tr,
        );
        out.sec_conf_mask_u8[conf_mask_base + q_idx] = 1;
        rmsf_acc.push_ca(q_idx, tr.ca);
    }
    true
}

fn run_pvtopo_posteriors(
    weights: &PvTopoWeightsView<'_>,
    inputs: &StructAuxInputs<'_>,
    afdb_chain: Option<&(ResolvedP3dChain, Vec<BackboneResidueAtoms>)>,
    scratch: &mut StructAuxScratch,
    out: &mut ExtractedStructAndAux,
) {
    let anchor_seq = inputs.anchor_seq;
    let coarse_tax = inputs.coarse_tax;
    let msa_profile_f32 = inputs.msa_profile_f32;
    let has_msa_col = inputs.has_msa_col;
    let l = anchor_seq.len();
    let mut input = PvTopoInput::from_residues(anchor_seq).with_coarse_tax(coarse_tax);

    if has_msa_col.len() == l && msa_profile_f32.len() == l * 22 && has_msa_col.iter().any(|&v| v) {
        input = input.with_msa(PvTopoMsaInput {
            profile_f32: msa_profile_f32,
            has_msa_col,
        });
    }

    if let Some((chain, atoms)) = afdb_chain
        && atoms.len() == l
    {
        scratch.s3d_feat_f32.clear();
        scratch
            .s3d_feat_f32
            .resize(l * PVTOPO_STRUCT_3D_CHANNELS, 0.0);
        scratch.s3d_mask.clear();
        scratch.s3d_mask.resize(l, false);

        let plddt = match chain.quality_track() {
            PerResidue3dQuality::PredictedPlddt(q) => Some(q),
            _ => None,
        };

        for i in 0..l {
            if !backbone_atoms_finite(&atoms[i]) {
                continue;
            }
            let base = i * PVTOPO_STRUCT_3D_CHANNELS;
            let (dssp_2bit, _) = unpack_dssp_3di_u8(out.dssp_3di_u8.get(i).copied().unwrap_or(0));
            match dssp_2bit {
                1 => scratch.s3d_feat_f32[base] = 1.0,
                2 => scratch.s3d_feat_f32[base + 1] = 1.0,
                _ => scratch.s3d_feat_f32[base + 2] = 1.0,
            }
            let h_up_norm = out
                .hse_up_down_f16
                .get(i * NUM_HSE_CHANNELS)
                .copied()
                .map_or(0.0, f16_bits_to_f32);
            scratch.s3d_feat_f32[base + 3] = h_up_norm;
            let p_norm = plddt
                .and_then(|q| q.get(i).copied())
                .map_or(0.0, |v| (f32::from(v) / 100.0).clamp(0.0, 1.0));
            scratch.s3d_feat_f32[base + 4] = p_norm;
            scratch.s3d_feat_f32[base + 5] = 1.0;
            scratch.s3d_mask[i] = true;
        }
        input = input.with_struct_3d(PvTopo3dInput {
            features_f32: &scratch.s3d_feat_f32,
            has_3d_col: &scratch.s3d_mask,
        });
    }

    if let Ok(pred) = infer_pvtopo(weights, &input, &mut scratch.pvtopo)
        && pred.state_posteriors.len() == l
    {
        out.pvtopo_posteriors_f16.reserve(l * NUM_PVTOPO_STATES);
        for row in &pred.state_posteriors {
            for &p in row {
                out.pvtopo_posteriors_f16
                    .push(f32_to_f16_bits(p.clamp(0.0, 1.0)));
            }
        }
        out.aux_flags.insert(AuxPresenceFlags::PVTOPO_V2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::f16_bits_to_f32;

    #[test]
    fn sprot_site_annotations_set_presence_and_mask_without_bleeding() {
        let mut out = ExtractedStructAndAux {
            aux_site_flags_u16: vec![0u16; 10],
            ..ExtractedStructAndAux::default()
        };
        // Reviewed entry with all 5 Swiss-Prot site tracks mapped from canonical offset +10.
        let mask = SwissProtSiteMask {
            canonical_len: 20,
            act_site_pos0: vec![12],
            binding_pos0: vec![15, 99],
            disulfid_pos0: vec![11, 18],
            ptm_pos0: vec![14],
            nucleic_bind_pos0: vec![16, 17],
        };
        let mut canon_to_anchor = vec![None; 20];
        for i in 0..10 {
            canon_to_anchor[10 + i] = Some(i);
        }
        stamp_sprot_sites_mapped(&mask, &canon_to_anchor, &mut out);
        assert!(out.aux_flags.contains(AuxPresenceFlags::SPROT_ACTIVE_SITE));
        assert!(
            out.aux_flags
                .contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_SITE)
        );
        assert!(
            out.aux_flags
                .contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_DISULFID)
        );
        assert!(
            out.aux_flags
                .contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_PTM)
        );
        assert!(
            out.aux_flags
                .contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_NUCLEIC_BIND)
        );
        assert_eq!(out.aux_site_flags_u16[1], residue_aux_bits::SPROT_DISULFID);
        assert_eq!(out.aux_site_flags_u16[2], residue_aux_bits::SPROT_ACT_SITE);
        assert_eq!(out.aux_site_flags_u16[4], residue_aux_bits::SPROT_PTM);
        assert_eq!(out.aux_site_flags_u16[5], residue_aux_bits::SPROT_BINDING);
        assert_eq!(
            out.aux_site_flags_u16[6],
            residue_aux_bits::SPROT_NUCLEIC_BIND
        );
        assert_eq!(out.aux_site_flags_u16[8], residue_aux_bits::SPROT_DISULFID);
        assert_eq!(out.aux_site_flags_u16[0], 0);
    }

    #[test]
    fn kabsch_superposition_maps_rigidly_rotated_secondary_onto_anchor_with_zero_rmsf() {
        let mut anchor_bb = Vec::with_capacity(20);
        for i in 0..20 {
            #[expect(clippy::cast_precision_loss, reason = "small test index")]
            let t = (i as f32) * 0.9;
            let ca = [2.3 * t.cos(), 2.3 * t.sin(), 1.5 * t];
            anchor_bb.push(BackboneResidueAtoms {
                n: [ca[0] - 0.5, ca[1], ca[2] - 0.5],
                ca,
                c: [ca[0] + 0.5, ca[1], ca[2] + 0.5],
                o: [ca[0] + 0.5, ca[1] + 0.8, ca[2] + 0.5],
                cb: [ca[0], ca[1] + 1.0, ca[2]],
            });
        }
        let sec_bb: Vec<BackboneResidueAtoms> = anchor_bb
            .iter()
            .map(|b| {
                let xform = |p: [f32; 3]| [-p[1] + 12.0, p[0] - 7.0, p[2] + 5.0];
                BackboneResidueAtoms {
                    n: xform(b.n),
                    ca: xform(b.ca),
                    c: xform(b.c),
                    o: xform(b.o),
                    cb: xform(b.cb),
                }
            })
            .collect();

        let tm = compute_kabsch_tm_score(&anchor_bb, &sec_bb);
        let r_mat = tm.rotation.to_rotation_matrix();
        let rot_flat = [
            r_mat[0][0],
            r_mat[0][1],
            r_mat[0][2],
            r_mat[1][0],
            r_mat[1][1],
            r_mat[1][2],
            r_mat[2][0],
            r_mat[2][1],
            r_mat[2][2],
        ];
        let mask = vec![1u8; anchor_bb.len()];
        let mut acc = ConformerRmsfAcc::from_anchor(&anchor_bb, &mask);
        for (i, b) in sec_bb.iter().enumerate() {
            let ca_tr = apply_se3_point(&rot_flat, &tm.translation, b.ca);
            acc.push_ca(i, ca_tr);
        }
        let mut out = ExtractedStructAndAux {
            conformer_rmsf_f16: vec![0u16; anchor_bb.len()],
            aux_site_flags_u16: vec![0u16; anchor_bb.len()],
            ..ExtractedStructAndAux::default()
        };
        acc.finalize_into(&mut out);
        for &bits in &out.conformer_rmsf_f16 {
            assert!(
                f16_bits_to_f32(bits) < 1e-2,
                "rigidly rotated conformer must superpose to ~0 RMSF, got {}",
                f16_bits_to_f32(bits)
            );
        }
    }

    #[test]
    fn conformer_rmsf_accumulator_computes_exact_ca_rmsf_and_valid_bits() {
        let anchor_bb = vec![
            BackboneResidueAtoms {
                n: [0.0, 0.0, 0.0],
                ca: [0.0, 0.0, 0.0],
                c: [1.0, 0.0, 0.0],
                o: [1.0, 1.0, 0.0],
                cb: [0.0, 0.0, 0.0],
            },
            BackboneResidueAtoms {
                n: [0.0, 0.0, 0.0],
                ca: [10.0, 0.0, 0.0],
                c: [11.0, 0.0, 0.0],
                o: [11.0, 1.0, 0.0],
                cb: [10.0, 0.0, 0.0],
            },
        ];
        let mask = [1u8, 1u8];
        let mut acc = ConformerRmsfAcc::from_anchor(&anchor_bb, &mask);
        // Shift residue 0 by +2.0 A in X -> mean=1.0, rmsf=1.0 A. Residue 1 unshifted in 2nd conf? Omit residue 1.
        acc.push_ca(0, [2.0, 0.0, 0.0]);
        let mut out = ExtractedStructAndAux {
            conformer_rmsf_f16: vec![0u16; 2],
            aux_site_flags_u16: vec![0u16; 2],
            ..ExtractedStructAndAux::default()
        };
        acc.finalize_into(&mut out);
        assert!(out.aux_flags.contains(AuxPresenceFlags::CONFORMER_RMSF));
        assert_ne!(out.aux_site_flags_u16[0] & residue_aux_bits::RMSF_VALID, 0);
        assert_eq!(out.aux_site_flags_u16[1] & residue_aux_bits::RMSF_VALID, 0);
        assert!((f16_bits_to_f32(out.conformer_rmsf_f16[0]) - 1.0).abs() < 1e-2);

        // Verify DSSP + State3Di bit packing & HSE_up/down normalization roundtrip.
        let packed = pack_dssp_3di_u8(2, 19);
        assert_eq!(unpack_dssp_3di_u8(packed), (2, 19));
        let unmod = pack_dssp_3di_u8(0, STATE3DI_UNMODELED_CODE);
        assert_eq!(unpack_dssp_3di_u8(unmod), (0, 21));
        assert_eq!(unmod & 0x80, 0);
    }
}
