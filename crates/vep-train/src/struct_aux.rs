//! 3D Backbone Coordinates, Multi-Conformer Kabsch RMSF, Z-Scored B-Factors, `BioAssembly` 1
//! Oligomer Interfaces, `BioLiP2` Biological Ligand/Metal Contacts, Swiss-Prot Active/Binding
//! Sites, and `PVTOPO01` v2 13-State Orientation Posteriors (`INV-VEP-LEN-BOUNDS-1`,
//! `INV-VEP-PRIVILEGED-MASK-1`).

use crate::types::{
    AuxPresenceFlags, BACKBONE_COORD_FLOATS, MAX_CONFORMERS, MAX_PARTNER_RESIDUES, NUM_AA_CHANNELS,
    NUM_GNM_DYNAMICS_CHANNELS, NUM_HSE_CHANNELS, NUM_PVTOPO_STATES, StructureModality,
    VepShardFormatVersion, f16_bits_to_f32, f32_to_f16_bits, residue_aux_bits, unpack_dssp_3di_u8,
};
use pvault_3d::hse::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};
use pvault_3d::metrics::compute_kabsch_tm_score;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::pvtopo::{
    CoarseTaxonomy, PVTOPO_STRUCT_3D_CHANNELS, PvTopo3dInput, PvTopoInput, PvTopoMsaInput,
    PvTopoScratch, PvTopoWeightsView, infer_pvtopo,
};
use pvault_core::types::{
    P3dChainId, RefSegmentTarget, Residue, StructureSource, canonicalize_polymer_gap_runs,
    translate_canonical_pos_1based_with_segments,
};
pub use pvault_query::dms_scoring::vep_features::{
    ClosureAndIndelGeomTrack, CofactorPocketTrack, PartnerBackboneCrop,
    compute_sequence_free_closure_and_indel_geom, extract_aa_agnostic_cofactor_pocket,
};
use pvault_query::dms_scoring::vep_features::{
    compute_canonical_dssp_3di_hse_f16, project_chain_to_anchor,
};
use pvault_query::service::structure3d::resolve_pv3dasm2_oligomer_context;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::ResolvedP3dChain;
use pvault_storage::p3d::reader::StructureVaultReader;

/// Minimum anchor coverage required for a secondary experimental conformer (`INV-VEP-LEN-BOUNDS-1`).
const MIN_CONFORMER_COVERAGE: f32 = 0.75;
/// Minimum sequence identity over aligned residues for a secondary conformer (`INV-VEP-LEN-BOUNDS-1`).
const MIN_CONFORMER_IDENTITY: f32 = 0.85;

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
    /// `PVVSHD02` sections `#27..#28`: capped `<= 256` `BioAssembly` 1 partner backbones (empty in `V1`).
    pub partner_crop: PartnerBackboneCrop,
    /// `PVVSHD02` sections `#29..#30`: strictly AA-agnostic `PV3DCOF2` pocket tracks (empty in `V1` or `modality == None`).
    pub cofactor_pocket: CofactorPocketTrack,
    /// `PVVSHD02` sections `#31..#32`: sequence-free (`residues = None`) closure & H-bond tracks (empty in `V1` or `modality == None`).
    pub closure_geom: ClosureAndIndelGeomTrack,
    /// `PVVSHD04` section `#42`: bounded pure-Rust GNM spectral dynamics `[L * 3]` `f16` (`[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`, empty in `V1..V3` or `modality == None`).
    pub gnm_dynamics_f16: Vec<u16>,
    /// `PVVSHD04` section `#43`: pure-physics side-chain `ΔΔG` `[L * 20]` `f16` (`MJ+solv+steric+bb`, empty in `V1..V3` or `modality == None`).
    pub phys_ddg_f16: Vec<u16>,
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
/// binding sites, `PVTOPO01` v2 13-state posteriors, and (in `V2`) partner backbones, AA-agnostic
/// `PV3DCOF2` pockets, and sequence-free 3D closure/H-bond tracks.
#[must_use]
pub fn extract_struct_and_aux(
    inputs: &StructAuxInputs<'_>,
    format: VepShardFormatVersion,
    scratch: &mut StructAuxScratch,
) -> ExtractedStructAndAux {
    let l = inputs.anchor_seq.len();
    let mut out = ExtractedStructAndAux {
        conformer_rmsf_f16: vec![0u16; l],
        norm_bfactor_z_f16: vec![0u16; l],
        aux_site_flags_u16: vec![0u16; l],
        ..ExtractedStructAndAux::default()
    };

    let anchor_ctx = extract_anchor_3d_and_exp_aux(inputs, format, &mut out);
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
    format: VepShardFormatVersion,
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

    if format.has_v2_tracks() {
        out.closure_geom = compute_sequence_free_closure_and_indel_geom(
            l,
            &atoms,
            &chain.ensemble.state0.gap_runs,
            &map,
            &out.coord_mask_u8,
        );
        out.cofactor_pocket = CofactorPocketTrack::zeros(l);
    }

    if format.has_v4_tracks() {
        let gnm = compute_bounded_gnm_dynamics(&out.coord_n_ca_c_o_f32, &out.coord_mask_u8);
        if gnm.has_gnm_dynamics {
            out.aux_flags.insert(AuxPresenceFlags::HAS_GNM_DYNAMICS);
        }
        out.gnm_dynamics_f16 = gnm.gnm_dynamics_f16;

        let (phys_ddg_f16, has_phys_ddg) = compute_pure_physics_ddg_f16(
            inputs.anchor_seq,
            &out.coord_n_ca_c_o_f32,
            &out.coord_mask_u8,
            &out.hse_up_down_f16,
            &out.dssp_3di_u8,
        );
        if has_phys_ddg {
            out.aux_flags.insert(AuxPresenceFlags::HAS_PHYS_DDG);
        }
        out.phys_ddg_f16 = phys_ddg_f16;
    }

    if modality == StructureModality::Experimental {
        extract_bioassembly_interfaces_and_partners(
            inputs.p3d_reader,
            anchor_cid,
            &atoms,
            &map,
            format,
            out,
        );
        extract_biolip2_ligand_metal(inputs.p3d_reader, anchor_cid, &map, out);
        if format.has_v2_tracks() {
            let pocket = extract_aa_agnostic_cofactor_pocket(
                l,
                inputs.p3d_reader.chain_ligand_entries_iter(anchor_cid),
                &map,
            );
            if pocket.has_any_cofactor {
                out.aux_flags.insert(AuxPresenceFlags::HAS_COFACTOR_3D);
            }
            out.cofactor_pocket = pocket;
        }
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
/// (`min(cnt, 32) / 32.0`) reusing `pvault_query::dms_scoring::vep_features::compute_canonical_dssp_3di_hse_f16`.
fn populate_canonical_3d_geom_tracks(
    l: usize,
    atoms: &[BackboneResidueAtoms],
    map: &[Option<usize>],
    chain: &ResolvedP3dChain,
    out: &mut ExtractedStructAndAux,
) {
    let precomputed =
        (chain.states_3di.len() == atoms.len()).then_some(chain.states_3di.as_slice());
    let (dssp_3di, hse_f16) = compute_canonical_dssp_3di_hse_f16(
        l,
        atoms,
        &chain.residues,
        &chain.ensemble.state0.gap_runs,
        precomputed,
        map,
        &out.coord_mask_u8,
    );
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

#[inline]
fn apply_se3_point(rot: &[f32; 9], trans: &[f32; 3], p: [f32; 3]) -> [f32; 3] {
    [
        rot[0].mul_add(p[0], rot[1].mul_add(p[1], rot[2].mul_add(p[2], trans[0]))),
        rot[3].mul_add(p[0], rot[4].mul_add(p[1], rot[5].mul_add(p[2], trans[1]))),
        rot[6].mul_add(p[0], rot[7].mul_add(p[1], rot[8].mul_add(p[2], trans[2]))),
    ]
}

/// Fused single-pass `PV3DASM2` `BioAssembly` 1 interface (`<= 8.0 Å`) and partner backbone crop
/// (`<= 15.0 Å`, capped `<= 256` nearest residues in anchor local frame) via the canonical
/// `pvault-query::service::structure3d::resolve_pv3dasm2_oligomer_context` resolver.
fn extract_bioassembly_interfaces_and_partners(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    anchor_cid: P3dChainId,
    anchor_atoms: &[BackboneResidueAtoms],
    chain_to_anchor: &[Option<usize>],
    format: VepShardFormatVersion,
    out: &mut ExtractedStructAndAux,
) {
    let max_total_residues = match format {
        VepShardFormatVersion::V1 => anchor_atoms.len(),
        VepShardFormatVersion::V2 | VepShardFormatVersion::V3 | VepShardFormatVersion::V4 => {
            anchor_atoms.len().saturating_add(MAX_PARTNER_RESIDUES)
        }
    };
    let Some(ctx) =
        resolve_pv3dasm2_oligomer_context(p3d_reader, anchor_cid, anchor_atoms, max_total_residues)
    else {
        return;
    };

    if ctx.partners_evaluated > 0 {
        out.aux_flags
            .insert(AuxPresenceFlags::BIOASSEMBLY_INTERFACE);
        if let Some(chain_iface_mask) = ctx.interface_mask.as_deref() {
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

    if format.has_v2_tracks()
        && let Some(partner) = ctx.partner_context.as_ref()
    {
        let crop = PartnerBackboneCrop::from_mpnn_partner_context(partner);
        if !crop.is_empty() {
            out.aux_flags.insert(AuxPresenceFlags::HAS_PARTNER_3D);
            out.partner_crop = crop;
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
    use crate::types::{
        CofactorPocketBits, STATE3DI_UNMODELED_CODE, f16_bits_to_f32, pack_dssp_3di_u8,
    };
    use pvault_3d::mpnn::MpnnPartnerContext;
    use pvault_core::types::{LIGAND_MIN_DIST_UNKNOWN, LigandContactEntry, PolymerGapRun};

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

    #[test]
    fn closure_3d_and_indel_ss_class_are_backbone_only_proline_invariant_and_break_aware() {
        use core::f32::consts::PI;
        use pvault_3d::nerf::synthesize_ideal_backbone;

        let deg = PI / 180.0;
        let seq_ala = vec![Residue::A; 16];
        let mut seq_pro = seq_ala.clone();
        seq_pro[6] = Residue::P;
        seq_pro[7] = Residue::P;
        seq_pro[8] = Residue::P;
        let angles = vec![(-57.0 * deg, -47.0 * deg, PI); 16];
        // Note: synthesize_ideal_backbone uses identical N/CA/C/O for A and P given identical torsions.
        let atoms_ala = synthesize_ideal_backbone(&seq_ala, &angles);
        let atoms_pro = synthesize_ideal_backbone(&seq_pro, &angles);
        let map: Vec<Option<usize>> = (0..16).map(Some).collect();
        let mut mask = vec![1u8; 16];
        mask[15] = 0; // unmodeled site

        let track_a =
            compute_sequence_free_closure_and_indel_geom(16, &atoms_ala, &[], &map, &mask);
        let track_p =
            compute_sequence_free_closure_and_indel_geom(16, &atoms_pro, &[], &map, &mask);

        // Strictly sequence-free (`residues = None`): bit-identical across Ala vs. Pro triplet!
        assert_eq!(track_a.closure_3d_f16, track_p.closure_3d_f16);
        assert_eq!(track_a.indel_ss_class_u8, track_p.indel_ss_class_u8);

        // Terminus 0 has ca_bridge_valid == 0 (bit 7 == 0) and ch 0/1 == 0.0.
        assert_eq!(track_a.indel_ss_class_u8[0] & 0x80, 0);
        assert_eq!(track_a.closure_3d_f16[0], 0);
        assert_eq!(track_a.closure_3d_f16[1], 0);

        // Interior helix residue 7 has ca_bridge_valid == 1, HelixInterior (4), and non-zero H-bond norms.
        assert_eq!(track_a.indel_ss_class_u8[7] & 0x80, 0x80);
        assert_eq!(track_a.indel_ss_class_u8[7] & 0x7F, 4);
        assert!(f16_bits_to_f32(track_a.closure_3d_f16[7 * 5]) > 0.3);
        assert!(f16_bits_to_f32(track_a.closure_3d_f16[7 * 5 + 3]) >= 0.5);
        assert!(f16_bits_to_f32(track_a.closure_3d_f16[7 * 5 + 4]) >= 0.5);

        // Unmodeled residue 15 must be strictly 0 everywhere.
        assert_eq!(track_a.indel_ss_class_u8[15], 0);
        assert_eq!(&track_a.closure_3d_f16[15 * 5..16 * 5], &[0u16; 5]);

        // Gap at index 8 clears ca_bridge_valid at 7 and 8 (adjacent to break) and zeroes ch 0/1.
        let gapped = compute_sequence_free_closure_and_indel_geom(
            16,
            &atoms_ala,
            &[PolymerGapRun::new(8, 3)],
            &map,
            &mask,
        );
        for &idx in &[7usize, 8] {
            assert_eq!(gapped.indel_ss_class_u8[idx] & 0x80, 0);
            assert_eq!(gapped.closure_3d_f16[idx * 5], 0);
            assert_eq!(gapped.closure_3d_f16[idx * 5 + 1], 0);
        }
    }

    #[test]
    fn aa_agnostic_cofactor_pocket_gating_and_multi_ligand_aggregation() {
        use pvault_core::types::{
            CofactorCode, LIGAND_FLAG_COORD_VALENCE_VERIFIED, LIGAND_FLAG_COVALENT_LINK,
            LIGAND_FLAG_HAS_BACKBONE_DONOR, LIGAND_FLAG_INTERCHAIN_BRIDGE, RawLigandChemistryDesc,
        };

        let l = 10;
        let map: Vec<Option<usize>> = (0..l).map(Some).collect();
        let pos_2_3: &[u16] = &[2, 3];
        let pos_3_4: &[u16] = &[3, 4];
        let pos_5: &[u16] = &[5];
        let pos_6: &[u16] = &[6];

        let entries = [
            // 1. Crystal salt SO4 -> rejected.
            LigandContactEntry {
                code: CofactorCode::from_ascii_trimmed("SO4").expect("SO4"),
                chemistry: RawLigandChemistryDesc {
                    donor_atom_count: 4,
                    cys_donors: 0,
                    his_asp_glu_donors: 0,
                    min_dist_tenth_a: 25,
                    flags: 0,
                    reserved: 0,
                },
                contact_positions: pos_6,
            },
            // 2. Interchain crystal-packing ZN even with COORD_VALENCE_VERIFIED -> rejected!
            LigandContactEntry {
                code: CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
                chemistry: RawLigandChemistryDesc {
                    donor_atom_count: 3,
                    cys_donors: 2,
                    his_asp_glu_donors: 1,
                    min_dist_tenth_a: 22,
                    flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED | LIGAND_FLAG_INTERCHAIN_BRIDGE,
                    reserved: 0,
                },
                contact_positions: pos_6,
            },
            // 3. Vetted ZN (2 donors, not bridged) contacting 2, 3 with min_dist=2.4 A (0.40) and donor_density=2/8=0.25.
            LigandContactEntry {
                code: CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
                chemistry: RawLigandChemistryDesc {
                    donor_atom_count: 2,
                    cys_donors: 0,
                    his_asp_glu_donors: 0,
                    min_dist_tenth_a: 24,
                    flags: LIGAND_FLAG_HAS_BACKBONE_DONOR,
                    reserved: 0,
                },
                contact_positions: pos_2_3,
            },
            // 4. Vetted ATP contacting 3, 4 with unknown min_dist=255 and donor_density=6/8=0.75.
            LigandContactEntry {
                code: CofactorCode::from_ascii_trimmed("ATP").expect("ATP"),
                chemistry: RawLigandChemistryDesc {
                    donor_atom_count: 6,
                    cys_donors: 0,
                    his_asp_glu_donors: 0,
                    min_dist_tenth_a: LIGAND_MIN_DIST_UNKNOWN,
                    flags: 0,
                    reserved: 0,
                },
                contact_positions: pos_3_4,
            },
            // 5. Covalent HEC contacting 5 with min_dist=1.8 A (0.30).
            LigandContactEntry {
                code: CofactorCode::from_ascii_trimmed("HEC").expect("HEC"),
                chemistry: RawLigandChemistryDesc {
                    donor_atom_count: 8,
                    cys_donors: 2,
                    his_asp_glu_donors: 1,
                    min_dist_tenth_a: 18,
                    flags: LIGAND_FLAG_COVALENT_LINK,
                    reserved: 0,
                },
                contact_positions: pos_5,
            },
        ];

        let pocket = extract_aa_agnostic_cofactor_pocket(l, entries, &map);
        assert!(pocket.has_any_cofactor);

        // Residue 6 contacted only rejected SO4 + bridged ZN -> strictly 0 mask and 0 geom.
        assert_eq!(pocket.class_mask_u16[6], 0);
        assert_eq!(pocket.geom_f16[6 * 2], 0);
        assert_eq!(pocket.geom_f16[6 * 2 + 1], 0);

        // Residue 3 contacted BOTH ZN and ATP -> OR of masks, min finite dist (0.40 from ZN, ignoring 255 from ATP), max donor density (0.75 from ATP).
        let m3 = pocket.class_mask_u16[3];
        assert_ne!(m3 & CofactorPocketBits::PROSTHETIC_METAL_OR_REDOX, 0);
        assert_ne!(m3 & CofactorPocketBits::HAS_BACKBONE_DONOR, 0);
        assert_ne!(m3 & CofactorPocketBits::REVERSIBLE_SUBSTRATE, 0);
        assert_eq!(m3 & !CofactorPocketBits::KNOWN_MASK, 0);
        assert!((f16_bits_to_f32(pocket.geom_f16[3 * 2]) - 0.40).abs() < 1e-2);
        assert!((f16_bits_to_f32(pocket.geom_f16[3 * 2 + 1]) - 0.75).abs() < 1e-2);

        // Residue 4 contacted ONLY ATP (min_dist=255) -> fallback 0.75, donor_density 0.75.
        assert_eq!(
            pocket.class_mask_u16[4],
            CofactorPocketBits::REVERSIBLE_SUBSTRATE
        );
        assert!((f16_bits_to_f32(pocket.geom_f16[4 * 2]) - 0.75).abs() < 1e-2);
        assert!((f16_bits_to_f32(pocket.geom_f16[4 * 2 + 1]) - 0.75).abs() < 1e-2);
    }

    #[test]
    fn partner_backbone_crop_enforces_256_cap_and_deterministic_ordering() {
        let dummy = BackboneResidueAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.0, 0.0, 0.0],
            c: [2.0, 0.0, 0.0],
            o: [2.0, 1.0, 0.0],
            cb: [1.0, 1.0, 0.0],
        };
        // Feed 300 partner residues in reverse order across 2 chains -> must cap at 256 and sort by (chain_id, orig_res_idx).
        let n = 300usize;
        let atoms = vec![dummy; n];
        let residues = vec![Residue::A; n];
        let mut chain_ids = Vec::with_capacity(n);
        let mut orig_idx = Vec::with_capacity(n);
        for i in 0..n {
            chain_ids.push(if i % 2 == 0 { 2u16 } else { 1u16 });
            orig_idx.push(u16::try_from(n - i).unwrap_or(0));
        }
        let ctx = MpnnPartnerContext {
            atoms,
            residues,
            chain_ids,
            partner_orig_res_idx: orig_idx,
            partner_gap_runs: Vec::new(),
            membrane_labels: None,
        };
        let crop = PartnerBackboneCrop::from_mpnn_partner_context(&ctx);
        assert_eq!(crop.len(), MAX_PARTNER_RESIDUES);
        assert_eq!(crop.coord_n_ca_c_o_f32.len(), MAX_PARTNER_RESIDUES * 12);
        for w in crop.meta_u32.windows(2) {
            let k0 = (w[0] & 0xFFFF, w[0] >> 16);
            let k1 = (w[1] & 0xFFFF, w[1] >> 16);
            assert!(k0.0 >= 1 && k1.0 >= 1);
            assert!(
                k0 <= k1,
                "partner_meta_u32 must be sorted by (chain_id, orig_res_idx): {k0:?} > {k1:?}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end synthetic PV3DASM2 confirmed-negative fixture test"
    )]
    fn bioassembly_confirmed_negative_sets_eval_flag_without_positive_or_partner() {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{
            ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
            CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0, ExperimentalResolution, RawAssemblyOp,
            RawChainAssemblyMeta, TaxId,
        };
        use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

        let tmp = tempfile::tempdir().expect("tempdir");
        let p3d_path = tmp.path().join("bioasm_neg.p3d");
        let seq = vec![Residue::A; 40];
        let angles = vec![
            (
                -57.0_f32.to_radians(),
                -47.0_f32.to_radians(),
                core::f32::consts::PI,
            );
            seq.len()
        ];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("frame");
        let states_3di = extract_3di_sequence(&atoms);

        // Two chains separated by 120 A -> multi-chain BioAssembly 1 with zero <=8A or <=15A contacts!
        let mut pw = StructureVaultWriter::new();
        let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let op_a = RawAssemblyOp {
            source_chain_id: 0,
            rot_3x3: id_rot,
            trans: [0.0, 0.0, 0.0],
            flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
            mate_chain_label: [b'A', 0, 0, 0],
            assembly_id: 1,
            reserved: [0; 6],
        };
        let op_b = RawAssemblyOp {
            source_chain_id: 1,
            rot_3x3: id_rot,
            trans: [120.0, 0.0, 0.0],
            flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
            mate_chain_label: [b'B', 0, 0, 0],
            assembly_id: 1,
            reserved: [0; 6],
        };
        let eid = pw.register_assembly_entry(&[op_a, op_b]).expect("eid");
        for acc in ["9NEG_A", "9NEG_B"] {
            let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
                P3dChainInput {
                    accession: acc.to_owned(),
                    secondary_accession: None,
                    description: acc.to_owned(),
                    tax_id: TaxId::new(9606),
                    residues: seq.clone(),
                    span: CanonicalSpan0::from_raw(0, 40).expect("span"),
                    resolution: ExperimentalResolution::from_hundredths(180),
                    source: StructureSource::WwPdb,
                    col0_quality_q: 36,
                    col1_worst_quality_q: 44,
                    states_3di: states_3di.clone(),
                    state0_frame: state0.clone(),
                    variants: Vec::new(),
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                },
                None,
            )
            .expect("prep");
            prep.common.assembly_meta = RawChainAssemblyMeta {
                assembly1_homomer_copies: 1,
                assembly1_total_chains: 2,
                flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
                reserved: [0; 3],
            };
            prep.common.assembly_entry_id = eid;
            pw.add_prepared_chain(prep).expect("add");
        }
        pw.finish(&p3d_path).expect("finish");

        let reader =
            StructureVaultReader::<LocalP3dMmapStorage>::open_path(&p3d_path).expect("open");
        let cid_a = P3dChainId::new(0).expect("cid0");
        let map: Vec<Option<usize>> = (0..40).map(Some).collect();
        let mut out = ExtractedStructAndAux {
            aux_site_flags_u16: vec![0u16; 40],
            ..ExtractedStructAndAux::default()
        };
        extract_bioassembly_interfaces_and_partners(
            &reader,
            cid_a,
            &atoms,
            &map,
            VepShardFormatVersion::V2,
            &mut out,
        );
        assert!(
            out.aux_flags
                .contains(AuxPresenceFlags::BIOASSEMBLY_INTERFACE),
            "confirmed-negative multi-chain BioAssembly 1 must set BIOASSEMBLY_INTERFACE"
        );
        assert!(
            !out.aux_flags
                .contains(AuxPresenceFlags::HAS_POSITIVE_INTERFACE)
        );
        assert!(!out.aux_flags.contains(AuxPresenceFlags::HAS_PARTNER_3D));
        assert!(out.partner_crop.is_empty());
    }

    #[test]
    fn gnm_eigensolver_matches_path_graph_and_enforces_component_bounds() {
        // 1. Verify Householder + implicit QL on a synthetic 24-node helix/path Kirchhoff Laplacian.
        let l = 24usize;
        let mut coords = vec![0.0f32; l * BACKBONE_COORD_FLOATS];
        let mask = vec![1u8; l];
        for i in 0..l {
            let t = i as f32;
            let base = i * BACKBONE_COORD_FLOATS;
            // Helical C-alpha trace (~3.8 A consecutive spacing, contacts within 12 A).
            coords[base + 3] = 2.3 * (t * 1.745).cos();
            coords[base + 4] = 2.3 * (t * 1.745).sin();
            coords[base + 5] = 1.5 * t;
        }
        let gnm = compute_bounded_gnm_dynamics(&coords, &mask);
        assert!(gnm.has_gnm_dynamics);
        assert_eq!(gnm.valid_components, 1);
        assert_eq!(gnm.max_component_size, l);
        assert_eq!(gnm.gnm_dynamics_f16.len(), l * NUM_GNM_DYNAMICS_CHANNELS);
        // Terminal residues must have higher MSF than buried core middle residues.
        let msf_term = f16_bits_to_f32(gnm.gnm_dynamics_f16[0]);
        let msf_mid = f16_bits_to_f32(gnm.gnm_dynamics_f16[(l / 2) * 3]);
        let stiff_mid = f16_bits_to_f32(gnm.gnm_dynamics_f16[(l / 2) * 3 + 1]);
        let reff_mid = f16_bits_to_f32(gnm.gnm_dynamics_f16[(l / 2) * 3 + 2]);
        assert!(
            msf_term > msf_mid && msf_mid > 0.0 && stiff_mid > 8.0 && reff_mid > 0.0,
            "unexpected GNM profile: term_msf={msf_term}, mid_msf={msf_mid}, stiff={stiff_mid}, reff={reff_mid}"
        );

        // 2. Disconnected small fragment (< 16) alongside a valid 20-residue domain:
        // small fragment masked cleanly to 0.0, valid domain solved with finite values!
        let l_multi = 28usize;
        let mut coords_m = vec![0.0f32; l_multi * BACKBONE_COORD_FLOATS];
        let mut mask_m = vec![1u8; l_multi];
        for i in 0..20usize {
            let t = i as f32;
            let b = i * BACKBONE_COORD_FLOATS;
            coords_m[b + 3] = 2.3 * (t * 1.745).cos();
            coords_m[b + 4] = 2.3 * (t * 1.745).sin();
            coords_m[b + 5] = 1.5 * t;
        }
        // Unmodeled gap at residue 20 breaks sequential bond; residues 21..28 placed 100 A away (n_c = 7 < 16).
        mask_m[20] = 0;
        for i in 21..l_multi {
            let b = i * BACKBONE_COORD_FLOATS;
            coords_m[b + 3] = 100.0 + ((i - 21) as f32) * 3.8;
        }
        let gnm_m = compute_bounded_gnm_dynamics(&coords_m, &mask_m);
        assert!(gnm_m.has_gnm_dynamics);
        assert_eq!(gnm_m.valid_components, 1);
        for i in 20..l_multi {
            assert_eq!(
                &gnm_m.gnm_dynamics_f16[i * 3..(i + 1) * 3],
                &[0u16; 3],
                "isolated fragment residue {i} must be masked to 0.0"
            );
        }

        // 3. Component with n_c = 385 > 384 MUST deterministically abstain (`HAS_GNM_DYNAMICS = 0`, all zeros)!
        let l_big = GNM_MAX_COMPONENT_SIZE + 1;
        let mut coords_big = vec![0.0f32; l_big * BACKBONE_COORD_FLOATS];
        let mask_big = vec![1u8; l_big];
        for i in 0..l_big {
            let b = i * BACKBONE_COORD_FLOATS;
            coords_big[b + 3] = (i as f32) * 3.8;
        }
        let gnm_big = compute_bounded_gnm_dynamics(&coords_big, &mask_big);
        assert!(
            !gnm_big.has_gnm_dynamics,
            "component n_c={l_big} > 384 must deterministically abstain"
        );
        assert!(gnm_big.gnm_dynamics_f16.iter().all(|&b| b == 0));
    }

    #[test]
    fn pure_physics_ddg_is_zero_at_wt_finite_and_penalizes_proline_in_helix() {
        use pvault_3d::nerf::synthesize_ideal_backbone;
        let l = 32usize;
        let seq: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).expect("aa")).expect("res"))
            .collect();
        let angles = vec![
            (
                -57.0_f32.to_radians(),
                -47.0_f32.to_radians(),
                core::f32::consts::PI,
            );
            l
        ];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let mut coords = vec![0.0f32; l * BACKBONE_COORD_FLOATS];
        for (i, a) in atoms.iter().enumerate() {
            write_backbone_floats(&mut coords[i * 12..(i + 1) * 12], a);
        }
        let mask = vec![1u8; l];
        let hse = vec![f32_to_f16_bits(0.5); l * NUM_HSE_CHANNELS];
        let dssp_helix = vec![1u8; l]; // DSSP 2-bit code 1 = Helix
        let (ddg_f16, has_ddg) =
            compute_pure_physics_ddg_f16(&seq, &coords, &mask, &hse, &dssp_helix);
        assert!(has_ddg);
        assert_eq!(ddg_f16.len(), l * NUM_AA_CHANNELS);
        assert!(ddg_f16.iter().all(|&b| crate::types::f16_bits_is_finite(b)));
        for (i, &res) in seq.iter().enumerate() {
            let wt = res.as_usize();
            assert_eq!(
                ddg_f16[i * NUM_AA_CHANNELS + wt],
                0,
                "phys_ddg at WT must be exact 0.0"
            );
        }
        // Replacing Ala (idx 0) in an alpha-helix with Pro (idx 12) must incur strong negative ddG.
        let ala_site = 0usize;
        let pro_val = f16_bits_to_f32(ddg_f16[ala_site * NUM_AA_CHANNELS + 12]);
        assert!(
            pro_val < -1.5,
            "A->P mutation in alpha-helix must carry strong negative phys_ddg, got {pro_val}"
        );
    }
}

// ---------------------------------------------------------------------------
// PVVSHD04 Pure-Rust Bounded GNM Spectral Mechanics (`INV-V40-GNM-BOUNDED`) &
// Pure-Physics Side-Chain ΔΔG Proxy (`MJ + Solvation + Steric + Backbone`)
// ---------------------------------------------------------------------------

/// Minimum connected-component size evaluated in bounded pure-Rust GNM (`n_c < 16` masked to `0.0`).
pub const GNM_MIN_COMPONENT_SIZE: usize = 16;
/// Maximum connected-component size solved in bounded pure-Rust GNM (`n_c > 384` abstains cleanly).
pub const GNM_MAX_COMPONENT_SIZE: usize = 384;
const GNM_CONTACT_CUTOFF_A: f64 = 12.0;
const GNM_SIGMA_SQ: f64 = 49.0;
const GNM_SEQ_BOND_WEIGHT: f64 = 4.0;
const GNM_ZERO_EIG_TOL: f64 = 1e-6;
const GNM_MAX_QL_ITERS: usize = 40;

/// Cohesive output summary of bounded pure-Rust GNM spectral mechanics (`INV-V40-GNM-BOUNDED`).
#[derive(Clone, Debug, Default)]
pub struct GnmSpectrumSummary {
    /// `[L * 3]` `f16` bits: `[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`.
    pub gnm_dynamics_f16: Vec<u16>,
    /// `true` iff `>= 1` valid component (`16 <= n_c <= 384`) solved and zero components exceeded `384`.
    pub has_gnm_dynamics: bool,
    /// Number of solved connected components (`16 <= n_c <= 384`).
    pub valid_components: usize,
    /// Size of the largest connected component observed across all modeled Cα residues.
    pub max_component_size: usize,
}

/// Pure-Rust Householder tridiagonalization (`tred2`, Golub & Van Loan Alg. 8.3.1) of a symmetric
/// `n × n` matrix `a` (row-major). Overwrites `a` in-place with the orthogonal transformation `Q`
/// (`Q^T A Q = T`) and returns `(diag[0..n], subdiag[0..n])` (`subdiag[0] = 0.0`).
fn householder_tridiagonalize(mat: &mut [f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut diag = vec![0.0f64; dim];
    let mut subdiag = vec![0.0f64; dim];

    for row in (1..dim).rev() {
        let prev = row - 1;
        let mut norm_sq = 0.0f64;
        let mut scale = 0.0f64;
        if prev > 0 {
            for col in 0..=prev {
                scale += mat[row * dim + col].abs();
            }
            if scale == 0.0 {
                subdiag[row] = mat[row * dim + prev];
            } else {
                for col in 0..=prev {
                    let scaled = mat[row * dim + col] / scale;
                    mat[row * dim + col] = scaled;
                    norm_sq += scaled * scaled;
                }
                let head = mat[row * dim + prev];
                let signed_norm = if head >= 0.0 {
                    -norm_sq.sqrt()
                } else {
                    norm_sq.sqrt()
                };
                subdiag[row] = scale * signed_norm;
                norm_sq -= head * signed_norm;
                mat[row * dim + prev] = head - signed_norm;
                let mut dot_acc = 0.0f64;
                for j in 0..=prev {
                    mat[j * dim + row] = mat[row * dim + j] / norm_sq;
                    let mut g_sum = 0.0f64;
                    for col in 0..=j {
                        g_sum += mat[j * dim + col] * mat[row * dim + col];
                    }
                    for col in (j + 1)..=prev {
                        g_sum += mat[col * dim + j] * mat[row * dim + col];
                    }
                    subdiag[j] = g_sum / norm_sq;
                    dot_acc += subdiag[j] * mat[row * dim + j];
                }
                let half_proj = dot_acc / (norm_sq + norm_sq);
                for j in 0..=prev {
                    let f_j = mat[row * dim + j];
                    let g_j = subdiag[j] - half_proj * f_j;
                    subdiag[j] = g_j;
                    for col in 0..=j {
                        mat[j * dim + col] -= f_j * subdiag[col] + g_j * mat[row * dim + col];
                    }
                }
            }
        } else {
            subdiag[row] = mat[row * dim + prev];
        }
        diag[row] = norm_sq;
    }

    diag[0] = 0.0;
    subdiag[0] = 0.0;
    for row in 0..dim {
        if diag[row] != 0.0 {
            for j in 0..row {
                let mut dot = 0.0f64;
                for col in 0..row {
                    dot += mat[row * dim + col] * mat[col * dim + j];
                }
                for col in 0..row {
                    mat[col * dim + j] -= dot * mat[col * dim + row];
                }
            }
        }
        diag[row] = mat[row * dim + row];
        mat[row * dim + row] = 1.0;
        for j in 0..row {
            mat[j * dim + row] = 0.0;
            mat[row * dim + j] = 0.0;
        }
    }
    (diag, subdiag)
}

/// Pure-Rust implicit symmetric QL with Wilkinson shift (`tql2`) on tridiagonal `(diag, subdiag)` with
/// column-major orthogonal eigenvectors `z_col` (`z_col[col * dim + row]`). Returns `false` on
/// non-convergence or non-finite intermediate values.
fn implicit_ql_tridiagonal(
    diag: &mut [f64],
    subdiag: &mut [f64],
    z_col: &mut [f64],
    dim: usize,
) -> bool {
    if dim <= 1 {
        return true;
    }
    for row in 1..dim {
        subdiag[row - 1] = subdiag[row];
    }
    subdiag[dim - 1] = 0.0;

    for lo in 0..dim {
        let mut iter = 0usize;
        loop {
            let mut hi = lo;
            while hi + 1 < dim {
                let dd = diag[hi].abs() + diag[hi + 1].abs();
                if subdiag[hi].abs() <= f64::EPSILON * dd {
                    break;
                }
                hi += 1;
            }
            if hi == lo {
                break;
            }
            iter += 1;
            if iter > GNM_MAX_QL_ITERS {
                return false;
            }
            let mut shift = (diag[lo + 1] - diag[lo]) / (2.0 * subdiag[lo]);
            let rad = shift.hypot(1.0);
            shift = diag[hi] - diag[lo] + subdiag[lo] / (shift + rad.copysign(shift));
            let mut sin_r = 1.0f64;
            let mut cos_r = 1.0f64;
            let mut bulge = 0.0f64;

            for idx in (lo..hi).rev() {
                let off_s = sin_r * subdiag[idx];
                let off_c = cos_r * subdiag[idx];
                let hyp = off_s.hypot(shift);
                subdiag[idx + 1] = hyp;
                if hyp == 0.0 {
                    diag[idx + 1] -= bulge;
                    subdiag[hi] = 0.0;
                    break;
                }
                sin_r = off_s / hyp;
                cos_r = shift / hyp;
                shift = diag[idx + 1] - bulge;
                let step = (diag[idx] - shift) * sin_r + 2.0 * cos_r * off_c;
                bulge = sin_r * step;
                diag[idx + 1] = shift + bulge;
                shift = cos_r * step - off_c;

                // Rotate contiguous columns `idx` and `idx + 1` of `z_col`.
                let (left, right) = z_col.split_at_mut((idx + 1) * dim);
                let col_i = &mut left[idx * dim..(idx + 1) * dim];
                let col_ip1 = &mut right[..dim];
                for (zi, zip1) in col_i.iter_mut().zip(col_ip1.iter_mut()) {
                    let old_ip1 = *zip1;
                    let old_i = *zi;
                    *zip1 = sin_r * old_i + cos_r * old_ip1;
                    *zi = cos_r * old_i - sin_r * old_ip1;
                }
            }
            diag[lo] -= bulge;
            subdiag[lo] = shift;
            subdiag[hi] = 0.0;
            if !diag[lo].is_finite() {
                return false;
            }
        }
    }
    true
}

/// Solves exact GNM spectral mechanics (`[msf, fast_stiffness, mean_reff]`) for a single connected
/// component of `16 <= n_c <= 384` residues, writing results directly into `gnm_out`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "GNM MSF, Kirchhoff stiffness, and effective resistance are bounded non-negative f64 values"
)]
fn solve_gnm_single_component(
    comp_orig_indices: &[usize],
    ca_coords: &[[f64; 3]],
    gnm_out: &mut [u16],
) -> bool {
    let n = comp_orig_indices.len();
    let cutoff_sq = GNM_CONTACT_CUTOFF_A * GNM_CONTACT_CUTOFF_A;
    let mut gamma = vec![0.0f64; n * n];
    let mut deg = vec![0.0f64; n];
    let mut nbr12_offsets = Vec::with_capacity(n + 1);
    let mut nbr12_dst: Vec<usize> = Vec::with_capacity(n * 24);

    for a in 0..n {
        nbr12_offsets.push(nbr12_dst.len());
        let orig_a = comp_orig_indices[a];
        let pa = ca_coords[orig_a];
        for b in 0..n {
            if a == b {
                continue;
            }
            let orig_b = comp_orig_indices[b];
            let pb = ca_coords[orig_b];
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            let dz = pa[2] - pb[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let mut w = 0.0f64;
            if d2 <= cutoff_sq && d2 > 1e-12 {
                w += (-d2 / GNM_SIGMA_SQ).exp();
                nbr12_dst.push(b);
            }
            if orig_a.abs_diff(orig_b) == 1 {
                w += GNM_SEQ_BOND_WEIGHT;
            }
            if w > 0.0 {
                gamma[a * n + b] = -w;
                deg[a] += w;
            }
        }
        gamma[a * n + a] = deg[a];
    }
    nbr12_offsets.push(nbr12_dst.len());

    let (mut evals, mut subdiag) = householder_tridiagonalize(&mut gamma, n);
    // Transpose orthogonal Q in-place to column-major so `implicit_ql_tridiagonal` rotates contiguous slices.
    for r in 0..n {
        for c in (r + 1)..n {
            gamma.swap(r * n + c, c * n + r);
        }
    }
    if !implicit_ql_tridiagonal(&mut evals, &mut subdiag, &mut gamma, n) {
        return false;
    }

    // Identify single smallest eigenvalue (zero mode lambda_0 of this connected component) to drop.
    let zero_mode_idx = evals
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx);

    let mut g_diag = vec![0.0f64; n];
    let mut sum_gij = vec![0.0f64; n];
    let mut nz_modes = 0usize;
    for (k, &lam) in evals.iter().enumerate() {
        if k == zero_mode_idx || !lam.is_finite() || lam <= GNM_ZERO_EIG_TOL {
            continue;
        }
        nz_modes += 1;
        let inv_lam = 1.0 / lam;
        let v = &gamma[k * n..(k + 1) * n];
        for a in 0..n {
            let va = v[a];
            let scaled_va = inv_lam * va;
            g_diag[a] += scaled_va * va;
            let s = nbr12_offsets[a];
            let e = nbr12_offsets[a + 1];
            let mut sum_vb = 0.0f64;
            for &b in &nbr12_dst[s..e] {
                sum_vb += v[b];
            }
            sum_gij[a] += scaled_va * sum_vb;
        }
    }
    if nz_modes == 0 {
        return false;
    }

    for (a, &orig_idx) in comp_orig_indices.iter().enumerate() {
        let ga = g_diag[a].max(0.0);
        let msf = ga.ln_1p().clamp(0.0, 65_000.0) as f32;
        let fast_stiff = deg[a].clamp(0.0, 65_000.0) as f32;
        let s = nbr12_offsets[a];
        let e = nbr12_offsets[a + 1];
        let deg12 = e - s;
        let mean_reff = if deg12 > 0 {
            let mut sum_gb = 0.0f64;
            for &b in &nbr12_dst[s..e] {
                sum_gb += g_diag[b].max(0.0);
            }
            let num = ((deg12 as f64) * ga + sum_gb - 2.0 * sum_gij[a]).max(0.0);
            (num / (deg12 as f64)).clamp(0.0, 65_000.0) as f32
        } else {
            0.0f32
        };
        let dst = orig_idx * NUM_GNM_DYNAMICS_CHANNELS;
        gnm_out[dst] = f32_to_f16_bits(msf);
        gnm_out[dst + 1] = f32_to_f16_bits(fast_stiff);
        gnm_out[dst + 2] = f32_to_f16_bits(mean_reff);
    }
    true
}

/// Computes strictly sequence-free bounded pure-Rust GNM spectral mechanics (`[L, 3]` `f16`:
/// `[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`) with BFS connected-component decomposition
/// (`INV-V40-GNM-BOUNDED`):
/// - Isolated fragments with `n_c < 16` are masked cleanly to `0.0`.
/// - If ANY connected component exceeds `n_c > 384`, deterministically abstains
///   (`has_gnm_dynamics = false`, all zeros).
#[must_use]
pub fn compute_bounded_gnm_dynamics(
    coord_n_ca_c_o_f32: &[f32],
    coord_mask_u8: &[u8],
) -> GnmSpectrumSummary {
    let l = coord_mask_u8.len();
    let mut summary = GnmSpectrumSummary {
        gnm_dynamics_f16: vec![0u16; l * NUM_GNM_DYNAMICS_CHANNELS],
        has_gnm_dynamics: false,
        valid_components: 0,
        max_component_size: 0,
    };
    if l < GNM_MIN_COMPONENT_SIZE || coord_n_ca_c_o_f32.len() < l * BACKBONE_COORD_FLOATS {
        return summary;
    }

    let mut ca_coords = vec![[0.0f64; 3]; l];
    let mut valid_nodes: Vec<usize> = Vec::with_capacity(l);
    for (i, &m) in coord_mask_u8.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let b = i * BACKBONE_COORD_FLOATS;
        let ca = [
            f64::from(coord_n_ca_c_o_f32[b + 3]),
            f64::from(coord_n_ca_c_o_f32[b + 4]),
            f64::from(coord_n_ca_c_o_f32[b + 5]),
        ];
        if ca.iter().all(|v| v.is_finite()) {
            ca_coords[i] = ca;
            valid_nodes.push(i);
        }
    }
    let n_valid = valid_nodes.len();
    if n_valid < GNM_MIN_COMPONENT_SIZE {
        return summary;
    }

    // BFS connected-component decomposition on Cα <= 12 A + valid sequential |i - j| == 1 edges.
    let cutoff_sq = GNM_CONTACT_CUTOFF_A * GNM_CONTACT_CUTOFF_A;
    let mut visited = vec![false; n_valid];
    let mut queue = std::collections::VecDeque::new();
    let mut components: Vec<Vec<usize>> = Vec::new();

    for start in 0..n_valid {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            let orig_u = valid_nodes[u];
            comp.push(orig_u);
            let pu = ca_coords[orig_u];
            for v in 0..n_valid {
                if visited[v] {
                    continue;
                }
                let orig_v = valid_nodes[v];
                let connected = if orig_u.abs_diff(orig_v) == 1 {
                    true
                } else {
                    let pv = ca_coords[orig_v];
                    let dx = pu[0] - pv[0];
                    let dy = pu[1] - pv[1];
                    let dz = pu[2] - pv[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    d2 <= cutoff_sq && d2 > 1e-12
                };
                if connected {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if comp.len() > summary.max_component_size {
            summary.max_component_size = comp.len();
        }
        // Deterministic abstention whenever ANY component exceeds 384 residues (`INV-V40-GNM-BOUNDED`).
        if comp.len() > GNM_MAX_COMPONENT_SIZE {
            return summary;
        }
        if comp.len() >= GNM_MIN_COMPONENT_SIZE {
            comp.sort_unstable();
            components.push(comp);
        }
    }

    if components.is_empty() {
        return summary;
    }

    for comp in &components {
        if !solve_gnm_single_component(comp, &ca_coords, &mut summary.gnm_dynamics_f16) {
            summary.gnm_dynamics_f16.fill(0);
            summary.has_gnm_dynamics = false;
            summary.valid_components = 0;
            return summary;
        }
        summary.valid_components += 1;
    }
    summary.has_gnm_dynamics = true;
    summary
}

// Wimley-White whole-residue octanol-water hydrophobicity (`-DeltaG_woct`, kcal/mol, A..Y order).
const WW_HYDRO: [f64; NUM_AA_CHANNELS] = [
    -0.50, 0.02, -3.64, -3.63, 1.71, -1.15, -2.33, 1.12, -2.80, 1.25, 0.67, -0.85, -0.14, -0.77,
    -1.81, -0.46, -0.25, 0.46, 2.09, 0.71,
];

// Zamyatnin (1972) amino acid residue volumes (A^3, A..Y order).
const VOL_AA: [f64; NUM_AA_CHANNELS] = [
    88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8,
    173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
];

// Pace & Scholtz (1998) alpha-helix propensity penalty (kcal/mol, A..Y order).
const HELIX_PENALTY: [f64; NUM_AA_CHANNELS] = [
    0.00, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26, 0.21, 0.24, 0.65, 3.16, 0.39, 0.21, 0.50,
    0.66, 0.61, 0.49, 0.53,
];

// Kim & Berg (1993) / Minor & Kim beta-sheet propensity penalty (kcal/mol, A..Y order).
const SHEET_PENALTY: [f64; NUM_AA_CHANNELS] = [
    0.80, 0.48, 1.38, 0.99, 0.14, 1.80, 0.82, 0.00, 0.73, 0.49, 0.28, 0.92, 3.00, 0.77, 0.55, 0.30,
    0.17, 0.18, 0.46, 0.04,
];

/// Miyazawa & Jernigan (1996, *J. Mol. Biol.* 256:623–644, Table 3) symmetric `20×20` contact
/// energy matrix in canonical `ACDEFGHIKLMNPQRSTVWY` (`0..20`) order (`RT` units).
const MJ_MAT: [[f64; NUM_AA_CHANNELS]; NUM_AA_CHANNELS] = build_mj_matrix_canonical();

const fn build_mj_matrix_canonical() -> [[f64; NUM_AA_CHANNELS]; NUM_AA_CHANNELS] {
    // Original Table 3 order `CMFILVWYAGTSNQDEHRKP` mapped to alphabetical `ACDEFGHIKLMNPQRSTVWY`.
    const ORDER: [usize; 20] = [
        1, 10, 4, 7, 9, 17, 18, 19, 0, 5, 16, 15, 11, 13, 2, 3, 6, 14, 8, 12,
    ];
    const UPPER: [&[f64]; 20] = [
        &[
            -5.44, -4.99, -5.80, -5.50, -5.83, -4.96, -4.95, -4.16, -3.57, -3.16, -3.11, -2.86,
            -2.59, -2.85, -2.41, -2.27, -3.60, -2.57, -1.95, -3.07,
        ],
        &[
            -5.46, -6.56, -6.02, -6.41, -5.32, -5.55, -4.91, -3.94, -3.39, -3.51, -3.03, -2.95,
            -3.30, -2.57, -2.89, -3.98, -3.12, -2.48, -3.45,
        ],
        &[
            -7.26, -6.84, -7.28, -6.29, -6.16, -5.66, -4.81, -4.13, -4.28, -4.02, -3.75, -4.10,
            -3.48, -3.56, -4.77, -3.98, -3.36, -4.25,
        ],
        &[
            -6.54, -7.04, -6.05, -5.78, -5.25, -4.58, -3.78, -4.03, -3.52, -3.24, -3.67, -3.17,
            -3.27, -4.14, -3.63, -3.01, -3.76,
        ],
        &[
            -7.37, -6.48, -6.14, -5.67, -4.91, -4.16, -4.34, -3.92, -3.74, -4.04, -3.40, -3.59,
            -4.54, -4.03, -3.37, -4.20,
        ],
        &[
            -5.52, -5.18, -4.62, -4.04, -3.38, -3.46, -3.05, -2.83, -3.07, -2.48, -2.67, -3.58,
            -3.07, -2.49, -3.32,
        ],
        &[
            -5.06, -4.66, -3.82, -3.42, -3.22, -2.99, -3.07, -3.11, -2.84, -2.99, -3.98, -3.41,
            -2.69, -3.73,
        ],
        &[
            -4.17, -3.36, -3.01, -3.01, -2.78, -2.76, -2.97, -2.76, -2.79, -3.52, -3.16, -2.60,
            -3.19,
        ],
        &[
            -2.72, -2.31, -2.32, -2.01, -1.84, -1.89, -1.70, -1.51, -2.41, -1.83, -1.31, -2.03,
        ],
        &[
            -2.24, -2.08, -1.82, -1.74, -1.66, -1.59, -1.22, -2.15, -1.72, -1.15, -1.87,
        ],
        &[
            -2.12, -1.96, -1.88, -1.90, -1.80, -1.74, -2.42, -1.90, -1.31, -1.90,
        ],
        &[
            -1.67, -1.58, -1.49, -1.63, -1.48, -2.11, -1.62, -1.05, -1.57,
        ],
        &[-1.68, -1.71, -1.68, -1.51, -2.08, -1.64, -1.21, -1.53],
        &[-1.54, -1.46, -1.42, -1.98, -1.80, -1.29, -1.73],
        &[-1.21, -1.02, -2.32, -2.29, -1.68, -1.33],
        &[-0.91, -2.15, -2.27, -1.80, -1.26],
        &[-3.05, -2.16, -1.35, -2.25],
        &[-1.55, -0.59, -1.70],
        &[-0.12, -0.97],
        &[-1.75],
    ];
    let mut mat = [[0.0f64; 20]; 20];
    let mut i = 0usize;
    while i < 20 {
        let ai = ORDER[i];
        let row = UPPER[i];
        let mut off = 0usize;
        while off < row.len() {
            let aj = ORDER[i + off];
            let v = row[off];
            mat[ai][aj] = v;
            mat[aj][ai] = v;
            off += 1;
        }
        i += 1;
    }
    mat
}

#[inline]
fn cross_f64(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

#[inline]
fn dot3_f64(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
fn sub3_f64(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [u[0] - v[0], u[1] - v[1], u[2] - v[2]]
}

#[inline]
fn norm3_f64(u: [f64; 3]) -> f64 {
    dot3_f64(u, u).sqrt()
}

fn backbone_phi_deg(coord_n_ca_c_o_f32: &[f32], coord_mask_u8: &[u8], i: usize) -> Option<f64> {
    if i == 0 || coord_mask_u8[i - 1] == 0 || coord_mask_u8[i] == 0 {
        return None;
    }
    let bp = (i - 1) * BACKBONE_COORD_FLOATS;
    let bi = i * BACKBONE_COORD_FLOATS;
    let c_prev = [
        f64::from(coord_n_ca_c_o_f32[bp + 6]),
        f64::from(coord_n_ca_c_o_f32[bp + 7]),
        f64::from(coord_n_ca_c_o_f32[bp + 8]),
    ];
    let n_i = [
        f64::from(coord_n_ca_c_o_f32[bi]),
        f64::from(coord_n_ca_c_o_f32[bi + 1]),
        f64::from(coord_n_ca_c_o_f32[bi + 2]),
    ];
    if norm3_f64(sub3_f64(n_i, c_prev)) >= 2.5 {
        return None;
    }
    let ca_i = [
        f64::from(coord_n_ca_c_o_f32[bi + 3]),
        f64::from(coord_n_ca_c_o_f32[bi + 4]),
        f64::from(coord_n_ca_c_o_f32[bi + 5]),
    ];
    let c_i = [
        f64::from(coord_n_ca_c_o_f32[bi + 6]),
        f64::from(coord_n_ca_c_o_f32[bi + 7]),
        f64::from(coord_n_ca_c_o_f32[bi + 8]),
    ];
    let b0 = sub3_f64(c_prev, n_i);
    let b1_raw = sub3_f64(ca_i, n_i);
    let b2 = sub3_f64(c_i, ca_i);
    let n1 = norm3_f64(b1_raw);
    if !n1.is_finite() || n1 < 1e-6 {
        return None;
    }
    let b1 = [b1_raw[0] / n1, b1_raw[1] / n1, b1_raw[2] / n1];
    let b0_dot = dot3_f64(b0, b1);
    let b2_dot = dot3_f64(b2, b1);
    let proj_v = [
        b0[0] - b0_dot * b1[0],
        b0[1] - b0_dot * b1[1],
        b0[2] - b0_dot * b1[2],
    ];
    let proj_w = [
        b2[0] - b2_dot * b1[0],
        b2[1] - b2_dot * b1[1],
        b2[2] - b2_dot * b1[2],
    ];
    let cos_phi = dot3_f64(proj_v, proj_w);
    let sin_phi = dot3_f64(cross_f64(b1, proj_v), proj_w);
    let deg = sin_phi.atan2(cos_phi).to_degrees();
    deg.is_finite().then_some(deg)
}

struct PhysDdgNeighborhood {
    valid_idx: Vec<usize>,
    wt_idx: Vec<usize>,
    cv12: Vec<f64>,
    nbr_aa_counts: Vec<[u32; NUM_AA_CHANNELS]>,
}

fn build_phys_ddg_neighborhood(
    anchor_seq: &[Residue],
    coord_n_ca_c_o_f32: &[f32],
    coord_mask_u8: &[u8],
) -> PhysDdgNeighborhood {
    let l = anchor_seq.len();
    let mut valid_idx: Vec<usize> = Vec::with_capacity(l);
    let mut ca = vec![[0.0f64; 3]; l];
    let mut cb_eff = vec![[0.0f64; 3]; l];
    let mut wt_idx = vec![0usize; l];

    for i in 0..l {
        let aa = anchor_seq[i].as_usize();
        wt_idx[i] = aa.min(19);
        if coord_mask_u8[i] == 0 || aa >= NUM_AA_CHANNELS {
            continue;
        }
        let b = i * BACKBONE_COORD_FLOATS;
        let n_p = [
            f64::from(coord_n_ca_c_o_f32[b]),
            f64::from(coord_n_ca_c_o_f32[b + 1]),
            f64::from(coord_n_ca_c_o_f32[b + 2]),
        ];
        let ca_p = [
            f64::from(coord_n_ca_c_o_f32[b + 3]),
            f64::from(coord_n_ca_c_o_f32[b + 4]),
            f64::from(coord_n_ca_c_o_f32[b + 5]),
        ];
        let c_p = [
            f64::from(coord_n_ca_c_o_f32[b + 6]),
            f64::from(coord_n_ca_c_o_f32[b + 7]),
            f64::from(coord_n_ca_c_o_f32[b + 8]),
        ];
        if !ca_p.iter().all(|v| v.is_finite()) {
            continue;
        }
        ca[i] = ca_p;
        cb_eff[i] = if aa == 5 {
            ca_p
        } else {
            let bv = sub3_f64(ca_p, n_p);
            let cv = sub3_f64(c_p, ca_p);
            let av = cross_f64(bv, cv);
            [
                -0.582_734_31 * av[0] + 0.568_028_27 * bv[0] - 0.540_674_66 * cv[0] + ca_p[0],
                -0.582_734_31 * av[1] + 0.568_028_27 * bv[1] - 0.540_674_66 * cv[1] + ca_p[1],
                -0.582_734_31 * av[2] + 0.568_028_27 * bv[2] - 0.540_674_66 * cv[2] + ca_p[2],
            ]
        };
        valid_idx.push(i);
    }

    let mut cv12 = vec![0.0f64; l];
    let mut nbr_aa_counts = vec![[0u32; NUM_AA_CHANNELS]; l];
    if valid_idx.len() < 2 {
        return PhysDdgNeighborhood {
            valid_idx,
            wt_idx,
            cv12,
            nbr_aa_counts,
        };
    }

    for &i in &valid_idx {
        let ca_i = ca[i];
        let cb_i = cb_eff[i];
        let mut sum_u = [0.0f64; 3];
        let mut deg12 = 0u32;
        for &j in &valid_idx {
            if i == j {
                continue;
            }
            let diff_ca = sub3_f64(ca_i, ca[j]);
            let d2_ca = dot3_f64(diff_ca, diff_ca);
            if d2_ca <= 144.0 && d2_ca > 1e-12 {
                let inv_d = 1.0 / d2_ca.sqrt();
                sum_u[0] += diff_ca[0] * inv_d;
                sum_u[1] += diff_ca[1] * inv_d;
                sum_u[2] += diff_ca[2] * inv_d;
                deg12 += 1;
            }
            if i.abs_diff(j) >= 2 {
                let diff_cb = sub3_f64(cb_i, cb_eff[j]);
                if dot3_f64(diff_cb, diff_cb) <= 64.0 {
                    nbr_aa_counts[i][wt_idx[j]] += 1;
                }
            }
        }
        if deg12 > 0 {
            let inv_deg = 1.0 / f64::from(deg12);
            let mean_u = [sum_u[0] * inv_deg, sum_u[1] * inv_deg, sum_u[2] * inv_deg];
            cv12[i] = (1.0 - norm3_f64(mean_u)).clamp(0.0, 1.0);
        }
    }

    PhysDdgNeighborhood {
        valid_idx,
        wt_idx,
        cv12,
        nbr_aa_counts,
    }
}

/// Computes pure-physics side-chain `ΔΔG` (`[L * 20]` `f16` bits; `0` ML weights):
/// `0.6 * MJ(<8A Cβ) + Wimley-White solvation + steric clash/cavity + 0.7 * DSSP/Gly backbone strain`
/// (`INV-V40-SHARD-V4-2`). Higher = fitter / more stabilizing; exact `0.0` at WT and unmodeled sites.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Composite physical ddG is clamped to [-50.0, 50.0] before casting to f32/f16"
)]
pub fn compute_pure_physics_ddg_f16(
    anchor_seq: &[Residue],
    coord_n_ca_c_o_f32: &[f32],
    coord_mask_u8: &[u8],
    hse_up_down_f16: &[u16],
    dssp_3di_u8: &[u8],
) -> (Vec<u16>, bool) {
    let l = anchor_seq.len();
    let mut out = vec![0u16; l * NUM_AA_CHANNELS];
    if l < 2 || coord_mask_u8.len() != l || coord_n_ca_c_o_f32.len() < l * BACKBONE_COORD_FLOATS {
        return (out, false);
    }

    let nb = build_phys_ddg_neighborhood(anchor_seq, coord_n_ca_c_o_f32, coord_mask_u8);
    if nb.valid_idx.len() < 2 {
        return (out, false);
    }

    let has_hse = hse_up_down_f16.len() >= l * NUM_HSE_CHANNELS;
    let has_dssp = dssp_3di_u8.len() == l;

    for &i in &nb.valid_idx {
        let wt = nb.wt_idx[i];
        let burial = if has_hse {
            let hse_up =
                f64::from(f16_bits_to_f32(hse_up_down_f16[i * NUM_HSE_CHANNELS])).clamp(0.0, 1.0);
            f64::midpoint(hse_up, nb.cv12[i])
        } else {
            nb.cv12[i]
        };
        let b_centered = burial - 0.30;
        let b2 = burial * burial;
        let dssp_2bit = if has_dssp { dssp_3di_u8[i] & 0x03 } else { 0 };
        let pos_phi_gly = wt == 5
            && backbone_phi_deg(coord_n_ca_c_o_f32, coord_mask_u8, i)
                .is_some_and(|phi| phi > 15.0 && phi < 165.0);

        let mut e_mj = [0.0f64; NUM_AA_CHANNELS];
        for (a, slot) in e_mj.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (b, &cnt) in nb.nbr_aa_counts[i].iter().enumerate() {
                if cnt > 0 {
                    acc += f64::from(cnt) * MJ_MAT[a][b];
                }
            }
            *slot = acc;
        }
        let e_mj_wt = e_mj[wt];

        let base = i * NUM_AA_CHANNELS;
        for a in 0..NUM_AA_CHANNELS {
            if a == wt {
                out[base + a] = 0;
                continue;
            }
            let ddg_solv = b_centered * (WW_HYDRO[a] - WW_HYDRO[wt]);
            let dvol = (VOL_AA[a] - VOL_AA[wt]) / 100.0;
            let ddg_steric = if dvol > 0.0 {
                -2.5 * b2 * dvol
            } else {
                -1.2 * b2 * (-dvol)
            };
            let mut ddg_bb = match dssp_2bit {
                1 => -(HELIX_PENALTY[a] - HELIX_PENALTY[wt]),
                2 => -(SHEET_PENALTY[a] - SHEET_PENALTY[wt]),
                _ => 0.0,
            };
            if pos_phi_gly {
                ddg_bb -= 2.5;
            }
            let ddg_mj = -(e_mj[a] - e_mj_wt);
            let comp =
                (0.6 * ddg_mj + ddg_solv + ddg_steric + 0.7 * ddg_bb).clamp(-50.0, 50.0) as f32;
            out[base + a] = f32_to_f16_bits(comp);
        }
    }

    (out, true)
}
