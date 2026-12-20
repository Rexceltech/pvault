//! Unified 3D backbone loading (standalone `.pdb`/`.cif` and `.p3d` vault) plus 12.0 Å `Cα`
//! contact prior and analytical `Indel3dContext` construction.

use crate::reader::p3d_backbone::ResolvedP3dChainBackbone;
use crate::service::structure3d::{
    SameFramePartnerChain, SameFrameSelfChain, TemplateCoverageTier, TemplateIdentityTier,
    build_same_frame_oligomer_context, resolve_pv3dasm2_oligomer_context,
};
use flate2::read::MultiGzDecoder;
use pvault_3d::PartnerBackboneContext;
use pvault_3d::hse::{
    PerResidue3dQuality, SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_oligomeric_interface_onto_reliability,
};
use pvault_3d::indel_3d::{Indel3dProfileInput, build_indel_3d_atom_sites};
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun};
use pvault_3d::pdb_ingest::{CompressionWrapping, ParsedConformationModel, parse_structure_bytes};
use pvault_core::biophysics::pvvep::{MAX_VEP_SEQ_LEN, PVVEP07_MAX_PARTNER_RESIDUES};
use pvault_core::epistasis::{
    HoistedClusterEpistasisTable, HoistedColumn3dContacts, Indel3dAtomSite, Indel3dContext,
    MsaFusionContext, SiteFusionReliability, build_tm_helix_mask,
    compute_pairwise_indel_consistent_identity, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms,
};
use pvault_core::types::{
    CentroidCol, Construct, FrameProjection, ModelAtom, Pos0, Residue, StructureSource,
};
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use std::cmp::Reverse;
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

struct StandaloneModel0Chain {
    chain_label: String,
    source: StructureSource,
    model: ParsedConformationModel,
}

#[inline]
fn resolve_standalone_chain_source(
    parsed_source: StructureSource,
    source_policy: PdbSourcePolicy,
    has_exp_header: bool,
) -> StructureSource {
    match source_policy {
        PdbSourcePolicy::Predicted => StructureSource::AfdbSwissProt,
        PdbSourcePolicy::Experimental => StructureSource::WwPdb,
        PdbSourcePolicy::Auto => {
            if !parsed_source.is_experimental() {
                parsed_source
            } else if has_exp_header {
                StructureSource::WwPdb
            } else {
                // Headerless AF2/ColabFold/ProteinGym PDBs store pLDDT in the B-factor column.
                StructureSource::AfdbSwissProt
            }
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct StandaloneChainRankKey {
    is_non_fragment: bool,
    identity_tier: Reverse<TemplateIdentityTier>,
    exact_matches: usize,
    pct_id_tenths: u16,
    aligned_positions: usize,
    len_diff: Reverse<usize>,
    chain_index: Reverse<usize>,
}

fn select_standalone_pdb_chain_index(
    chains: &[StandaloneModel0Chain],
    wt: Option<&[Residue]>,
) -> usize {
    if let Some(wt_res) = wt.filter(|w| !w.is_empty()) {
        let mut best: Option<(StandaloneChainRankKey, usize)> = None;
        for (idx, chain) in chains.iter().enumerate() {
            let seq = &chain.model.residues;
            let pair = compute_pairwise_indel_consistent_identity(wt_res, seq);
            let aligned = usize::from(pair.aligned_positions);
            let exact_matches = usize::from(pair.exact_matches);
            let min_len = wt_res.len().min(seq.len()).max(1);
            let pct_id = pair.pct_id_rounded_1dp();
            if aligned < 10.min(min_len)
                || aligned.saturating_mul(100) < 50 * min_len
                || pct_id < 50.0
            {
                continue;
            }
            let is_non_fragment = aligned
                >= usize::from(TemplateCoverageTier::FOLDED_SUBDOMAIN_MIN_AA)
                || aligned.saturating_mul(2) >= wt_res.len();
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "pct_id is clamped to [0.0, 100.0] so floor fits in u8 and *10.0 fits in u16"
            )]
            let (pct_id_u8, pct_id_tenths) = (
                pct_id.clamp(0.0, 100.0).floor() as u8,
                (pct_id.clamp(0.0, 100.0) * 10.0).round() as u16,
            );
            let key = StandaloneChainRankKey {
                is_non_fragment,
                identity_tier: Reverse(TemplateIdentityTier::from_pct_id(pct_id_u8)),
                exact_matches,
                pct_id_tenths,
                aligned_positions: aligned,
                len_diff: Reverse(seq.len().abs_diff(wt_res.len())),
                chain_index: Reverse(idx),
            };
            if best.is_none_or(|(cur, _)| key > cur) {
                best = Some((key, idx));
            }
        }
        if let Some((_, idx)) = best {
            return idx;
        }
    }
    chains
        .iter()
        .enumerate()
        .max_by_key(|&(idx, c)| (c.model.residues.len(), Reverse(idx)))
        .map_or(0, |(idx, _)| idx)
}

/// Parses a standalone `.pdb`/`.cif` (plain or `.gz`) file into a [`ResolvedBackbone`].
///
/// - For single-chain files (`chains.len() == 1`), executes the exact monomer fast path with
///   `oligomer_interface_mask: None` and `oligomer_partner_context: None` (`INV-MONOMER-ZERO-OVERHEAD-4`).
/// - For multi-chain files (`chains.len() > 1`), deterministically selects the best-matching chain
///   against `wt` (`INV-STANDALONE-MULTICHAIN-WT-SELECT-5`) and attaches same-frame partner
///   interface & cropped backbone context from all remaining model-0 sibling chains via
///   [`build_same_frame_oligomer_context`] (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`,
///   `INV-PREDICTED-PARTNER-PLDDT-GUARD-2`).
#[must_use]
pub fn load_standalone_pdb_backbone(
    path: &Path,
    source_policy: PdbSourcePolicy,
    wt: Option<&[Residue]>,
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
    let parsed = parse_structure_bytes(&uncompressed, file_name).ok()?;
    let mut valid_chains: Vec<StandaloneModel0Chain> = parsed
        .into_iter()
        .filter_map(|c| {
            let model = c.models.into_iter().next()?;
            (!model.residues.is_empty() && model.atoms.len() == model.residues.len()).then_some(
                StandaloneModel0Chain {
                    chain_label: c.chain_label,
                    source: c.source,
                    model,
                },
            )
        })
        .collect();
    if valid_chains.is_empty() {
        return None;
    }

    let has_exp_header = has_experimental_pdb_header(&uncompressed);
    if valid_chains.len() == 1 {
        let only = valid_chains.swap_remove(0);
        let resolved_source =
            resolve_standalone_chain_source(only.source, source_policy, has_exp_header);
        let quantized = only.model.quantize_quality(resolved_source);
        return Some(ResolvedBackbone {
            residues: only.model.residues,
            atoms0: only.model.atoms,
            gap_runs: only.model.gap_runs,
            is_experimental: resolved_source.is_experimental(),
            quality_q: quantized.quality_q,
            oligomer_interface_mask: None,
            oligomer_partner_context: None,
        });
    }

    let selected_idx = select_standalone_pdb_chain_index(&valid_chains, wt);
    let prepared_meta: Vec<(bool, Vec<u8>)> = valid_chains
        .iter()
        .map(|c| {
            let src = resolve_standalone_chain_source(c.source, source_policy, has_exp_header);
            let q = c.model.quantize_quality(src);
            (src.is_experimental(), q.quality_q)
        })
        .collect();
    let (self_is_exp, ref self_quality_q) = prepared_meta[selected_idx];
    let self_desc = SameFrameSelfChain {
        atoms: &valid_chains[selected_idx].model.atoms,
        quality: PerResidue3dQuality::from_quality_q(self_is_exp, self_quality_q),
    };
    let partners: Vec<SameFramePartnerChain<'_>> = valid_chains
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != selected_idx)
        .map(|(idx, sibling)| {
            let (p_is_exp, ref p_q) = prepared_meta[idx];
            SameFramePartnerChain {
                atoms: &sibling.model.atoms,
                residues: &sibling.model.residues,
                gap_runs: &sibling.model.gap_runs,
                quality: PerResidue3dQuality::from_quality_q(p_is_exp, p_q),
                chain_label: sibling.chain_label.as_str(),
            }
        })
        .collect();
    let max_total_residues = valid_chains[selected_idx]
        .model
        .atoms
        .len()
        .saturating_add(PVVEP07_MAX_PARTNER_RESIDUES);
    let (oligomer_interface_mask, oligomer_partner_context) =
        build_same_frame_oligomer_context(&self_desc, &partners, max_total_residues)
            .map_or((None, None), |ctx| {
                (ctx.interface_mask, ctx.partner_context)
            });

    let chosen = valid_chains.swap_remove(selected_idx);
    let (is_experimental, quality_q) = prepared_meta.into_iter().nth(selected_idx)?;
    Some(ResolvedBackbone {
        residues: chosen.model.residues,
        atoms0: chosen.model.atoms,
        gap_runs: chosen.model.gap_runs,
        is_experimental,
        quality_q,
        oligomer_interface_mask,
        oligomer_partner_context,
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

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use std::fmt::Write as _;

    fn aa3(r: Residue) -> &'static str {
        match r.to_ascii_upper() {
            b'A' => "ALA",
            b'C' => "CYS",
            b'D' => "ASP",
            b'E' => "GLU",
            b'F' => "PHE",
            b'G' => "GLY",
            b'H' => "HIS",
            b'I' => "ILE",
            b'K' => "LYS",
            b'L' => "LEU",
            b'M' => "MET",
            b'N' => "ASN",
            b'P' => "PRO",
            b'Q' => "GLN",
            b'R' => "ARG",
            b'S' => "SER",
            b'T' => "THR",
            b'V' => "VAL",
            b'W' => "TRP",
            b'Y' => "TYR",
            _ => "UNK",
        }
    }

    fn write_test_pdb(path: &Path, header: &str, chains: &[(char, &str, [f32; 3], f32)]) {
        let mut out = String::from(header);
        let mut serial = 1usize;
        for &(chain_id, seq, shift, bf) in chains {
            let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
            let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
            let atoms = synthesize_ideal_backbone(&residues, &angles);
            for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
                let rn = aa3(*res);
                let rs = idx + 1;
                for (aname, elem, xyz) in [
                    (" N  ", "N", bb.n),
                    (" CA ", "C", bb.ca),
                    (" C  ", "C", bb.c),
                    (" O  ", "O", bb.o),
                ] {
                    let _ = writeln!(
                        out,
                        "ATOM  {serial:5} {aname} {rn} {chain_id}{rs:4}    {:8.3}{:8.3}{:8.3}  1.00{:6.2}           {elem}",
                        xyz[0] + shift[0],
                        xyz[1] + shift[1],
                        xyz[2] + shift[2],
                        bf
                    );
                    serial += 1;
                }
            }
            let _ = writeln!(out, "TER");
        }
        out.push_str("END\n");
        std::fs::write(path, out).expect("write test pdb");
    }

    #[test]
    fn load_standalone_pdb_backbone_monomer_short_wt_and_homodimer() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let short_wt = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTAEELAKKVKEI"; // 50 aa
        let long_antigen = "GSVLKKLDEAAKTVAEELKKAGVEVKVDGKTVTFNPKTAEELAKKVKEWWPPYYFFQQNNGGHHIILLMMRRSSVVTTWWPPYYFFQQNN";
        let wt_res: Vec<Residue> = short_wt.bytes().filter_map(Residue::from_ascii).collect();

        // 1. Single-chain monomer fast path keeps None oligomer fields (0-ULP parity).
        let mono_path = tmp.path().join("mono.pdb");
        write_test_pdb(&mono_path, "", &[('A', short_wt, [0.0, 0.0, 0.0], 92.0)]);
        let mono_bb =
            load_standalone_pdb_backbone(&mono_path, PdbSourcePolicy::Auto, Some(&wt_res))
                .expect("monomer");
        assert_eq!(mono_bb.residues, wt_res);
        assert!(mono_bb.oligomer_interface_mask.is_none());
        assert!(mono_bb.oligomer_partner_context.is_none());

        // 2. Short target WT (50 aa, chain B) bound to longer antigen (90 aa, chain A).
        let complex_path = tmp.path().join("nanobody_antigen.pdb");
        write_test_pdb(
            &complex_path,
            "EXPDTA    X-RAY DIFFRACTION\nREMARK   2 RESOLUTION.    1.80 ANGSTROMS.\n",
            &[
                ('A', long_antigen, [0.0, 0.0, 0.0], 22.0),
                ('B', short_wt, [5.5, 0.0, 0.0], 20.0),
            ],
        );
        let complex_bb =
            load_standalone_pdb_backbone(&complex_path, PdbSourcePolicy::Auto, Some(&wt_res))
                .expect("short-chain WT in complex");
        assert_eq!(complex_bb.residues, wt_res);
        assert!(complex_bb.is_experimental);
        assert!(
            complex_bb
                .oligomer_interface_mask
                .as_deref()
                .is_some_and(|m| m.iter().any(|&v| v))
        );
        assert!(
            complex_bb
                .oligomer_partner_context
                .as_ref()
                .is_some_and(|p| !p.is_empty())
        );

        // 3. Homodimer: deterministic earliest chain (A) selected with copy B as partner.
        let homo_path = tmp.path().join("homodimer.pdb");
        write_test_pdb(
            &homo_path,
            "EXPDTA    X-RAY DIFFRACTION\n",
            &[
                ('A', short_wt, [0.0, 0.0, 0.0], 20.0),
                ('B', short_wt, [5.5, 0.0, 0.0], 20.0),
            ],
        );
        let homo_bb =
            load_standalone_pdb_backbone(&homo_path, PdbSourcePolicy::Auto, Some(&wt_res))
                .expect("homodimer");
        assert_eq!(homo_bb.residues, wt_res);
        assert!((homo_bb.atoms0[0].ca[0] - mono_bb.atoms0[0].ca[0]).abs() < 1e-2);
        assert!(homo_bb.oligomer_interface_mask.is_some());
        assert!(homo_bb.oligomer_partner_context.is_some());
    }

    #[test]
    fn load_standalone_pdb_backbone_paralog_heterodimer_and_predicted_plddt_guard() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let short_wt = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTAEELAKKVKEI"; // 50 aa
        let long_antigen = "GSVLKKLDEAAKTVAEELKKAGVEVKVDGKTVTFNPKTAEELAKKVKEWWPPYYFFQQNNGGHHIILLMMRRSSVVTTWWPPYYFFQQNN";
        let wt_res: Vec<Residue> = short_wt.bytes().filter_map(Residue::from_ascii).collect();

        // 1. Paralogous heterodimer: truncated 100%-ID WT domain (50 aa of 100-aa WT) must beat
        //    a longer ~60%-ID paralog partner (100 aa, 60 exact matches > 50 exact matches).
        let full_wt = format!("{short_wt}QQNNGGHHIILLMMRRSSVVTTWWPPYYFFQQNNGGHHIILLMMRRSSVV");
        let full_wt_res: Vec<Residue> = full_wt.bytes().filter_map(Residue::from_ascii).collect();
        let paralog_100: String = full_wt
            .chars()
            .enumerate()
            .map(|(i, c)| {
                if i % 5 < 2 {
                    if c == 'A' { 'W' } else { 'A' }
                } else {
                    c
                }
            })
            .collect();
        let paralog_path = tmp.path().join("paralog_heterodimer.pdb");
        write_test_pdb(
            &paralog_path,
            "EXPDTA    X-RAY DIFFRACTION\n",
            &[
                ('A', &paralog_100, [0.0, 0.0, 0.0], 22.0),
                ('B', short_wt, [5.5, 0.0, 0.0], 20.0),
            ],
        );
        let paralog_bb =
            load_standalone_pdb_backbone(&paralog_path, PdbSourcePolicy::Auto, Some(&full_wt_res))
                .expect("paralog heterodimer");
        assert_eq!(
            paralog_bb.residues, wt_res,
            "100%-ID truncated WT domain must beat longer ~60%-ID paralog partner"
        );
        assert!(paralog_bb.oligomer_partner_context.is_some());

        // 2. Predicted complex with disordered pLDDT < 50 partner tail yields 0 partner contacts.
        let pred_low_path = tmp.path().join("af3_disordered_partner.pdb");
        write_test_pdb(
            &pred_low_path,
            "",
            &[
                ('A', short_wt, [0.0, 0.0, 0.0], 90.0),
                ('B', long_antigen, [5.5, 0.0, 0.0], 35.0),
            ],
        );
        let pred_low_bb =
            load_standalone_pdb_backbone(&pred_low_path, PdbSourcePolicy::Predicted, Some(&wt_res))
                .expect("predicted complex with disordered partner");
        assert!(!pred_low_bb.is_experimental);
        assert!(pred_low_bb.oligomer_interface_mask.is_none());
        assert!(pred_low_bb.oligomer_partner_context.is_none());
    }
}
