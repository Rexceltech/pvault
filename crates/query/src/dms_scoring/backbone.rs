//! Unified 3D backbone loading (standalone `.pdb`/`.cif` and `.p3d` vault) plus 12.0 Å `Cα`
//! contact prior and analytical `Indel3dContext` construction.

use crate::reader::p3d_backbone::ResolvedP3dChainBackbone;
use crate::service::structure3d::resolve_pv3dasm2_oligomer_context;
use flate2::read::MultiGzDecoder;
use pvault_3d::PartnerBackboneContext;
use pvault_3d::hse::{
    PerResidue3dQuality, SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_oligomeric_interface_onto_reliability,
};
use pvault_3d::indel_3d::{Indel3dProfileInput, build_indel_3d_atom_sites};
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun};
use pvault_3d::pdb_ingest::{CompressionWrapping, parse_structure_bytes};
use pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN;
use pvault_core::epistasis::{
    HoistedClusterEpistasisTable, HoistedColumn3dContacts, Indel3dAtomSite, Indel3dContext,
    MsaFusionContext, SiteFusionReliability, build_tm_helix_mask, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms,
};
use pvault_core::types::{
    CentroidCol, Construct, FrameProjection, ModelAtom, Pos0, Residue, StructureSource,
};
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use std::io::Read;
use std::path::Path;

/// Policy governing how B-factor columns in standalone `.pdb`/`.cif` files are interpreted.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PdbSourcePolicy {
    /// Respect explicit experimental headers (`EXPDTA` / `REMARK 2 RESOLUTION.`); treat headerless
    /// AlphaFold/ESMFold PDBs (all B-factors in `0..=100`) as predicted `pLDDT`.
    #[default]
    Auto = 0,
    /// Force `StructureSource::AfdbSwissProt` (`pLDDT` in B-factor column, higher = better).
    Predicted = 1,
    /// Force `StructureSource::WwPdb` (crystallographic B-factors, lower = better).
    Experimental = 2,
}

const _: () = assert!(core::mem::size_of::<PdbSourcePolicy>() == 1);

/// Reconstructed 3D backbone coordinates, modality-pure per-residue quality track, optional
/// `PV3DASM2` Biological Assembly 1 inter-chain oligomeric interface mask, and optional
/// interface-cropped (`<= 15.0 Å` $C_\alpha$) Biological Assembly 1 partner backbone context.
#[derive(Clone, Debug)]
pub struct ResolvedBackbone {
    pub residues: Vec<Residue>,
    pub atoms0: Vec<BackboneResidueAtoms>,
    pub gap_runs: Vec<PolymerGapRun>,
    pub is_experimental: bool,
    pub quality_q: Vec<u8>,
    pub oligomer_interface_mask: Option<Vec<bool>>,
    pub oligomer_partner_context: Option<PartnerBackboneContext>,
}

/// Owned analytical 3D indel geometry context resolved once per indel assay.
#[derive(Clone, Debug)]
pub struct ResolvedIndel3dBundle {
    pub indel_sites: Vec<Indel3dAtomSite>,
    pub col_to_atom: Vec<Option<usize>>,
    pub msa_context: MsaFusionContext,
    pub atom_reliability: Vec<SiteFusionReliability>,
}

impl ResolvedIndel3dBundle {
    #[must_use]
    pub fn as_indel_3d_context(&self) -> Indel3dContext<'_> {
        Indel3dContext {
            sites: &self.indel_sites,
            col_to_atom: &self.col_to_atom,
            msa_context: self.msa_context,
        }
    }
}

fn has_experimental_pdb_header(raw_bytes: &[u8]) -> bool {
    let prefix_len = raw_bytes.len().min(16_384);
    let prefix = std::str::from_utf8(&raw_bytes[..prefix_len]).unwrap_or("");
    for line in prefix.lines() {
        let t = line.trim_start();
        if t.starts_with("EXPDTA")
            || t.starts_with("REMARK   2 RESOLUTION.")
            || t.starts_with("_exptl.method")
        {
            return true;
        }
    }
    false
}

/// Parses a standalone `.pdb`/`.cif` (plain or `.gz`) file into a [`ResolvedBackbone`].
#[must_use]
pub fn load_standalone_pdb_backbone(
    path: &Path,
    source_policy: PdbSourcePolicy,
) -> Option<ResolvedBackbone> {
    let raw_file_bytes = std::fs::read(path).ok()?;
    let file_name = path.file_name().and_then(|s| s.to_str());
    let uncompressed = match CompressionWrapping::detect(file_name, &raw_file_bytes) {
        CompressionWrapping::Gzip => {
            let mut dec = MultiGzDecoder::new(raw_file_bytes.as_slice());
            let mut buf = Vec::new();
            dec.read_to_end(&mut buf).ok()?;
            buf
        }
        CompressionWrapping::Uncompressed => raw_file_bytes,
    };
    let chains = parse_structure_bytes(&uncompressed, file_name).ok()?;
    let chain = chains
        .into_iter()
        .max_by_key(|c| c.models.first().map_or(0, |m| m.residues.len()))?;
    let model = chain.models.into_iter().next()?;
    if model.residues.is_empty() || model.atoms.len() != model.residues.len() {
        return None;
    }

    let resolved_source = match source_policy {
        PdbSourcePolicy::Predicted => StructureSource::AfdbSwissProt,
        PdbSourcePolicy::Experimental => StructureSource::WwPdb,
        PdbSourcePolicy::Auto => {
            if !chain.source.is_experimental() {
                chain.source
            } else if has_experimental_pdb_header(&uncompressed) {
                StructureSource::WwPdb
            } else {
                // Headerless AF2/ColabFold/ProteinGym PDBs store pLDDT in the B-factor column.
                StructureSource::AfdbSwissProt
            }
        }
    };
    let quantized = model.quantize_quality(resolved_source);
    Some(ResolvedBackbone {
        residues: model.residues,
        atoms0: model.atoms,
        gap_runs: model.gap_runs,
        is_experimental: resolved_source.is_experimental(),
        quality_q: quantized.quality_q,
        oligomer_interface_mask: None,
        oligomer_partner_context: None,
    })
}

pub(crate) fn resolved_backbone_with_oligomer_context(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    resolved: ResolvedP3dChainBackbone,
    max_residues: usize,
) -> ResolvedBackbone {
    let budget = max_residues.min(MAX_VEP_SEQ_LEN);
    let (oligomer_interface_mask, oligomer_partner_context) =
        resolve_pv3dasm2_oligomer_context(p3d, resolved.chain_id, &resolved.atoms0, budget)
            .map_or((None, None), |c| (c.interface_mask, c.partner_context));
    ResolvedBackbone {
        residues: resolved.residues,
        atoms0: resolved.atoms0,
        gap_runs: resolved.gap_runs,
        is_experimental: resolved.is_experimental,
        quality_q: resolved.quality_q,
        oligomer_interface_mask,
        oligomer_partner_context,
    }
}

struct WtBackboneOverlay {
    wt_to_atom: Vec<Option<usize>>,
    mapped_atoms: usize,
}

fn project_wt_onto_backbone(wt: &[Residue], bb_residues: &[Residue]) -> WtBackboneOverlay {
    let proj = FrameProjection::<Construct, ModelAtom>::build(wt, bb_residues);
    let mut wt_to_atom = vec![None; wt.len()];
    let mut mapped_atoms = 0usize;
    for (q_idx, slot) in wt_to_atom.iter_mut().enumerate() {
        if let Some(atom_idx) = proj.project_raw_0based(q_idx).map(Pos0::as_usize)
            && atom_idx < bb_residues.len()
        {
            *slot = Some(atom_idx);
            mapped_atoms += 1;
        }
    }
    WtBackboneOverlay {
        wt_to_atom,
        mapped_atoms,
    }
}

/// Projects `bb.atoms0` `Cα` coordinates onto `centroid` (`12.0 Å` contact cutoff) for 3D
/// epistatic contact priors (`HoistedColumn3dContacts`).
#[must_use]
pub fn build_3d_contacts_from_backbone(
    bb: &ResolvedBackbone,
    centroid: &[Residue],
) -> Option<HoistedColumn3dContacts> {
    if bb.atoms0.is_empty() || centroid.is_empty() {
        return None;
    }
    let proj = FrameProjection::<CentroidCol, ModelAtom>::build(centroid, &bb.residues);
    let mut coords = vec![None; centroid.len()];
    let mut mapped = 0usize;
    for (col_idx, slot) in coords.iter_mut().enumerate() {
        if let Some(atom_idx) = proj.project_raw_0based(col_idx).map(Pos0::as_usize)
            && let Some(atom) = bb.atoms0.get(atom_idx)
        {
            *slot = Some(atom.ca);
            mapped += 1;
        }
    }
    (mapped >= 10).then(|| HoistedColumn3dContacts::from_ca_coords(&coords, 12.0))
}

fn build_atom_reliability_for_backbone(
    bb: &ResolvedBackbone,
    wt: &[Residue],
    wt_to_atom: &[Option<usize>],
    msa_patch: Option<(&HoistedClusterEpistasisTable, &[Option<usize>])>,
) -> Vec<SiteFusionReliability> {
    let quality_track = PerResidue3dQuality::from_quality_q(bb.is_experimental, &bb.quality_q);
    let wt_tm_mask = build_tm_helix_mask(wt);
    let atom_tm_mask =
        project_seq_mask_to_atoms(wt_tm_mask.as_deref(), wt_to_atom, bb.atoms0.len());
    let atom_conservation = msa_patch.and_then(|(table, wt_to_col)| {
        project_table_patch_conservation_to_atoms(table, wt_to_col, wt_to_atom, bb.atoms0.len())
    });
    let mut atom_reliability = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        atoms: &bb.atoms0,
        residues: Some(&bb.residues),
        gap_runs: &bb.gap_runs,
        quality: quality_track,
        tm_atom_mask: atom_tm_mask.as_deref(),
        atom_conservation: atom_conservation.as_deref(),
    });
    if let Some(iface_mask) = bb.oligomer_interface_mask.as_deref() {
        overlay_oligomeric_interface_onto_reliability(iface_mask, &mut atom_reliability);
    }
    atom_reliability
}

/// Closed 3-variant coverage threshold policy for [`build_indel_3d_bundle_from_backbone`]
/// (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum IndelBackboneCoveragePolicy {
    /// Require `mapped_atoms >= wt.len() / 2` (full-length oracle criterion).
    FullLengthStrict = 1,
    /// Require `mapped_atoms >= wt.len() / 2` and `mapped_atoms >= 10` (vault mode).
    FullLengthMin10 = 2,
    /// Require `mapped_atoms >= min(wt.len(), bb.residues.len()) / 2` and `mapped_atoms >= 10` (standalone PDB domain).
    DomainSubstructureMin10 = 3,
}

const _: () = assert!(core::mem::size_of::<Option<IndelBackboneCoveragePolicy>>() == 1);

impl IndelBackboneCoveragePolicy {
    #[inline]
    #[must_use]
    const fn accepts(self, mapped_atoms: usize, wt_len: usize, bb_len: usize) -> bool {
        match self {
            Self::FullLengthStrict => mapped_atoms * 2 >= wt_len,
            Self::FullLengthMin10 => mapped_atoms * 2 >= wt_len && mapped_atoms >= 10,
            Self::DomainSubstructureMin10 => {
                let min_denom = if wt_len < bb_len { wt_len } else { bb_len };
                mapped_atoms * 2 >= min_denom && mapped_atoms >= 10
            }
        }
    }
}

/// Builds the analytical `Indel3dContext` bundle from a [`ResolvedBackbone`] and hoisted
/// [`HoistedClusterEpistasisTable`].
#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence lengths <= 16384 fit losslessly in f32"
)]
#[must_use]
pub fn build_indel_3d_bundle_from_backbone(
    bb: &ResolvedBackbone,
    table: &HoistedClusterEpistasisTable,
    wt: &[Residue],
    struct3d_ddg_nats: Option<&[[f32; 20]]>,
    coverage_policy: IndelBackboneCoveragePolicy,
) -> Option<ResolvedIndel3dBundle> {
    let overlay = project_wt_onto_backbone(wt, &bb.residues);
    if !coverage_policy.accepts(overlay.mapped_atoms, wt.len(), bb.residues.len()) {
        return None;
    }
    let wt_to_atom = overlay.wt_to_atom;

    let proj_col = FrameProjection::<Construct, CentroidCol>::build(wt, &table.centroid_residues);
    let mut wt_to_col = vec![None; wt.len()];
    let mut col_to_atom = vec![None; table.centroid_residues.len()];
    let mut aligned_cols = 0usize;
    let mut identical_cols = 0usize;
    for (q_idx, &wt_res) in wt.iter().enumerate() {
        if let Some(col_idx) = proj_col.project_raw_0based(q_idx).map(Pos0::as_usize)
            && col_idx < table.centroid_residues.len()
        {
            wt_to_col[q_idx] = Some(col_idx);
            aligned_cols += 1;
            if table.centroid_residues[col_idx] == wt_res {
                identical_cols += 1;
            }
            if let Some(atom_idx) = wt_to_atom[q_idx]
                && col_to_atom[col_idx].is_none()
            {
                col_to_atom[col_idx] = Some(atom_idx);
            }
        }
    }
    let wt_id_frac = if aligned_cols == 0 {
        0.0
    } else {
        (identical_cols as f32) / (aligned_cols as f32)
    };
    let msa_context = MsaFusionContext::from_table(table, wt_id_frac);
    let atom_reliability =
        build_atom_reliability_for_backbone(bb, wt, &wt_to_atom, Some((table, &wt_to_col)));

    let indel_sites = build_indel_3d_atom_sites(&Indel3dProfileInput {
        atoms: &bb.atoms0,
        native_residues: Some(&bb.residues),
        gap_runs: &bb.gap_runs,
        reliability: &atom_reliability,
        struct3d_ddg_nats,
    });

    Some(ResolvedIndel3dBundle {
        indel_sites,
        col_to_atom,
        msa_context,
        atom_reliability,
    })
}
