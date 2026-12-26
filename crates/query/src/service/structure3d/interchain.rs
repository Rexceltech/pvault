//! Inter-Chain All-Heavy-Atom Contact Resolution & Cross-Chain Pair Measurement
//! (`pvault_query::service::structure3d::interchain`, `RM-196`,
//! `INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`, `INV-GEOM-INTERCHAIN-SE3-2`).
//!
//! Resolves Biological Assembly 1 (`PV3DASM2`), crystallographic ASU fallback, and staged
//! `@s_<16-hex>` same-frame sibling chains, applies symmetric `.p3djoin` canonicalization,
//! evaluates exact heavy-atom contacts via [`pvault_3d::scan_interchain_heavy_atom_contacts`],
//! and measures cross-chain `residue_pairs` (including Katz & Kossiakoff 1986 disulfide DSE).

use super::super::dto::{
    Geometry3dReportDto, PartnerGeometrySpec, PartnerSelectorKind, ResidueContactMeasurementDto,
    ResidueContactQuery,
};
use super::resolve::{
    canonical_se3_pose_key, compose_relative_se3_op, compute_atoms_bounding_sphere,
    dedup_valid_assembly1_ops, is_near_duplicate_self_pose, transform_backbone_atoms_by_op,
};
use super::staged::{
    StagedChainEntry, StagedStructureBundle, looks_like_staged_structure_handle,
    parse_staged_structure_ref,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, PolymerGapRun, dist_sq};
use pvault_3d::{
    CaBlockAabb, HeavyAtomChainView, InterfaceCutoffA, MAX_TWO_RESIDUE_CA_REACH_A,
    build_canonical_pos1_map, measure_residue_pair_heavy_atoms, min_ca_distance_sq_pruned,
    scan_interchain_heavy_atom_contacts,
};
use pvault_core::types::{
    CanonicalPos1, CanonicalPosError, P3dChainId, RawAssemblyOp, RawRefSeqSegment,
    RefSegmentTarget, Residue, SeqId, canonicalize_polymer_gap_runs,
    translate_canonical_pos_1based_with_segments,
};
use pvault_storage::p3d::{
    GeometryCoordError, LocalP3dMmapStorage, ResolvedP3dChain, StructureVaultReader,
};
use std::collections::BTreeMap;

/// Borrowed coordinate-frame & backbone context of the query (`self`) chain.
pub(super) struct SelfInterchainContext<'a> {
    pub(super) accession: &'a str,
    pub(super) p3d_chain_id: Option<P3dChainId>,
    pub(super) residues: &'a [Residue],
    pub(super) frame: &'a AnchoredTorsionFrame,
    pub(super) is_experimental: bool,
    pub(super) origin_0based: u16,
    pub(super) ref_segments: &'a [RawRefSeqSegment],
    pub(super) ref_segment_target: RefSegmentTarget<'a>,
}

struct PreparedPartnerChain {
    chain_label: String,
    residues: Vec<Residue>,
    atoms: Vec<BackboneResidueAtoms>,
    frame: AnchoredTorsionFrame,
    is_experimental: bool,
    origin_0based: u16,
    canon_gap_runs: Vec<PolymerGapRun>,
    ref_segments: Vec<RawRefSeqSegment>,
    pos1_map: Vec<Option<CanonicalPos1>>,
}

impl PreparedPartnerChain {
    fn as_heavy_view(&self) -> HeavyAtomChainView<'_> {
        HeavyAtomChainView {
            chain_label: &self.chain_label,
            residues: &self.residues,
            atoms: &self.atoms,
            frame: &self.frame,
            pos1_map: &self.pos1_map,
        }
    }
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

/// Splits an experimental PDB chain accession `"<ENTRY>_<CHAIN>"` into `("<ENTRY>", "<CHAIN>")`,
/// returning `None` for AFDB models (`AF-...`) or bare accessions without `_`.
fn split_pdb_entry_and_chain(acc: &str) -> Option<(&str, &str)> {
    let trimmed = acc.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("AF-")
        || trimmed.starts_with("af-")
        || trimmed.contains('/')
    {
        return None;
    }
    let (entry, chain) = trimmed.rsplit_once('_')?;
    if entry.is_empty() || chain.is_empty() {
        return None;
    }
    Some((entry, chain))
}

fn chain_suffix_label(acc: &str) -> &str {
    acc.rsplit_once('_').map_or(acc, |(_, s)| s)
}

fn p3d_chain_primary_accession(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
) -> Option<String> {
    SeqId::new(cid.get()).and_then(|sid| p3d.metadata().get_accession(sid).ok())
}

fn lookup_p3d_chain_id_by_accession(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    acc: &str,
) -> Option<P3dChainId> {
    p3d.metadata()
        .lookup_accession(acc)
        .and_then(|sid| P3dChainId::new(sid.get()))
}

fn resolve_specific_partner_p3d_chain_id(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    self_cid: P3dChainId,
    self_p3d_acc: &str,
    partner_req: &str,
) -> Result<(P3dChainId, String), GeometryCoordError> {
    let self_pdb = split_pdb_entry_and_chain(self_p3d_acc).map(|(e, _)| e);

    // If partner explicitly names `<ENTRY>_<CHAIN>`, verify target belongs to the exact same PDB entry.
    if let Some((req_entry, req_chain)) = split_pdb_entry_and_chain(partner_req) {
        match self_pdb {
            Some(sp) if req_entry.eq_ignore_ascii_case(sp) => {}
            Some(sp) => {
                return Err(GeometryCoordError::IncompatiblePartnerFrame {
                    target: self_p3d_acc.to_owned(),
                    partner: partner_req.to_owned(),
                    reason: format!(
                        "partner entry '{req_entry}' differs from target entry '{sp}' (distinct PDB coordinate frames)"
                    ),
                });
            }
            None => {
                return Err(GeometryCoordError::IncompatiblePartnerFrame {
                    target: self_p3d_acc.to_owned(),
                    partner: partner_req.to_owned(),
                    reason: format!(
                        "target '{self_p3d_acc}' does not belong to PDB entry '{req_entry}' (distinct coordinate frames)"
                    ),
                });
            }
        }
        let candidates = [
            partner_req.to_owned(),
            format!("{}_{req_chain}", req_entry.to_ascii_uppercase()),
            format!(
                "{}_{}",
                req_entry.to_ascii_uppercase(),
                req_chain.to_ascii_uppercase()
            ),
        ];
        for cand in candidates {
            if let Some(cid) = lookup_p3d_chain_id_by_accession(p3d, &cand) {
                let acc = p3d_chain_primary_accession(p3d, cid).unwrap_or(cand);
                return Ok((cid, acc));
            }
        }
        return Err(GeometryCoordError::PartnerChainNotFound {
            target: self_p3d_acc.to_owned(),
            partner: partner_req.to_owned(),
            available_hint: format_assembly_partner_hint(p3d, self_cid),
        });
    }

    // Bare chain suffix (e.g. `"i"` or `"B"`) expanded against `self`'s PDB entry prefix.
    if let Some(sp) = self_pdb {
        let exact = format!("{sp}_{partner_req}");
        if let Some(cid) = lookup_p3d_chain_id_by_accession(p3d, &exact) {
            let acc = p3d_chain_primary_accession(p3d, cid).unwrap_or(exact);
            return Ok((cid, acc));
        }
        let upper_entry_exact_chain = format!("{}_{partner_req}", sp.to_ascii_uppercase());
        if let Some(cid) = lookup_p3d_chain_id_by_accession(p3d, &upper_entry_exact_chain) {
            let acc = p3d_chain_primary_accession(p3d, cid).unwrap_or(upper_entry_exact_chain);
            return Ok((cid, acc));
        }
        if partner_req.bytes().any(|b| b.is_ascii_lowercase()) {
            let upper_both = format!(
                "{}_{}",
                sp.to_ascii_uppercase(),
                partner_req.to_ascii_uppercase()
            );
            if let Some(cid) = lookup_p3d_chain_id_by_accession(p3d, &upper_both) {
                let acc = p3d_chain_primary_accession(p3d, cid).unwrap_or(upper_both);
                return Ok((cid, acc));
            }
        }
        return Err(GeometryCoordError::PartnerChainNotFound {
            target: self_p3d_acc.to_owned(),
            partner: partner_req.to_owned(),
            available_hint: format_assembly_partner_hint(p3d, self_cid),
        });
    }

    // Fallback: direct accession match in `.p3d` only if sharing the same `PV3DASM2` entry_id.
    if let Some(cid) = lookup_p3d_chain_id_by_accession(p3d, partner_req) {
        let same_entry = p3d.assembly_entry_id(self_cid).is_some()
            && p3d.assembly_entry_id(self_cid) == p3d.assembly_entry_id(cid);
        if same_entry {
            let acc =
                p3d_chain_primary_accession(p3d, cid).unwrap_or_else(|| partner_req.to_owned());
            return Ok((cid, acc));
        }
        return Err(GeometryCoordError::IncompatiblePartnerFrame {
            target: self_p3d_acc.to_owned(),
            partner: partner_req.to_owned(),
            reason: "structures do not belong to the same PDB entry or biological assembly"
                .to_owned(),
        });
    }

    Err(GeometryCoordError::PartnerChainNotFound {
        target: self_p3d_acc.to_owned(),
        partner: partner_req.to_owned(),
        available_hint: format_assembly_partner_hint(p3d, self_cid),
    })
}

fn format_assembly_partner_hint(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    self_cid: P3dChainId,
) -> String {
    let Some(entry_id) = p3d.assembly_entry_id(self_cid) else {
        return String::new();
    };
    let mut labels = Vec::new();
    for op in dedup_valid_assembly1_ops(p3d.assembly_ops_for_entry(entry_id)) {
        if let Some(cid) = P3dChainId::new(op.source_chain_id)
            && let Some(acc) = p3d_chain_primary_accession(p3d, cid)
        {
            let lbl = chain_suffix_label(&acc).to_owned();
            if !labels.contains(&lbl) {
                labels.push(lbl);
            }
        }
    }
    labels.sort();
    if labels.is_empty() {
        String::new()
    } else {
        format!("assembly1 chains: [{}]", labels.join(", "))
    }
}

fn build_prepared_partner_from_atoms(
    loaded: ResolvedP3dChain,
    chain_label: String,
    atoms: Vec<BackboneResidueAtoms>,
) -> PreparedPartnerChain {
    let origin_0based = loaded.span.start().get();
    let canon_gap_runs =
        canonicalize_polymer_gap_runs(&loaded.ensemble.state0.gap_runs, loaded.residues.len())
            .into_owned();
    let pos1_map = build_canonical_pos1_map(
        origin_0based,
        loaded.residues.len(),
        &canon_gap_runs,
        &loaded.ref_segments,
        RefSegmentTarget::PrimaryAccession,
    );
    let is_experimental = loaded.source.is_experimental();
    PreparedPartnerChain {
        chain_label,
        residues: loaded.residues,
        atoms,
        frame: loaded.ensemble.state0,
        is_experimental,
        origin_0based,
        canon_gap_runs,
        ref_segments: loaded.ref_segments,
        pos1_map,
    }
}

fn resolve_assembly1_self_op(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    self_cid: P3dChainId,
) -> Option<(Vec<RawAssemblyOp>, usize, RawAssemblyOp)> {
    let meta = p3d.chain_assembly_meta(self_cid)?;
    if !meta.has_assembly1_meta() || !meta.in_assembly1() {
        return None;
    }
    let entry_id = p3d.assembly_entry_id(self_cid)?;
    let mut dedup_ops = dedup_valid_assembly1_ops(p3d.assembly_ops_for_entry(entry_id));
    dedup_ops.sort_unstable_by_key(canonical_se3_pose_key);
    let self_idx = dedup_ops
        .iter()
        .position(|op| op.source_chain_id == self_cid.get() && op.is_exact_identity())
        .or_else(|| {
            dedup_ops
                .iter()
                .position(|op| op.source_chain_id == self_cid.get())
        })?;
    let self_op = dedup_ops[self_idx];
    Some((dedup_ops, self_idx, self_op))
}

fn collect_non_self_rel_ops_by_chain(
    dedup_ops: &[RawAssemblyOp],
    self_idx: usize,
    self_op: &RawAssemblyOp,
    self_cid: P3dChainId,
    self_atoms: &[BackboneResidueAtoms],
) -> BTreeMap<u32, Vec<RawAssemblyOp>> {
    let self_sphere = compute_atoms_bounding_sphere(self_atoms);
    let mut grouped: BTreeMap<u32, Vec<RawAssemblyOp>> = BTreeMap::new();
    for (idx, &op) in dedup_ops.iter().enumerate() {
        if idx == self_idx {
            continue;
        }
        if op.source_chain_id == self_cid.get()
            && let Some((c_local, _)) = self_sphere
            && is_near_duplicate_self_pose(self_op, &op, c_local, self_op.transform_point(c_local))
        {
            continue;
        }
        let rel_op = compose_relative_se3_op(self_op, &op);
        grouped.entry(op.source_chain_id).or_default().push(rel_op);
    }
    for ops in grouped.values_mut() {
        ops.sort_unstable_by_key(|op| (!op.is_exact_identity(), canonical_se3_pose_key(op)));
    }
    grouped
}

/// Formats deterministic unique `partner_chain` labels for all symmetry copies of `partner_cid`
/// under `partner = "*"` (`INV-GEOM-INTERCHAIN-SE3-2`).
fn assign_symmetry_partner_labels(
    base_label: &str,
    is_homomer: bool,
    ops: &[RawAssemblyOp],
) -> Vec<String> {
    if is_homomer {
        return (1..=ops.len())
            .map(|k| format!("{base_label}#sym{k}"))
            .collect();
    }
    if ops.len() == 1 {
        return vec![base_label.to_owned()];
    }
    if ops.first().is_some_and(RawAssemblyOp::is_exact_identity) {
        let mut labels = Vec::with_capacity(ops.len());
        labels.push(base_label.to_owned());
        for k in 1..ops.len() {
            labels.push(format!("{base_label}#sym{k}"));
        }
        labels
    } else {
        (1..=ops.len())
            .map(|k| format!("{base_label}#sym{k}"))
            .collect()
    }
}

struct UniqueAssemblyPartner {
    loaded: ResolvedP3dChain,
    local_atoms: Vec<BackboneResidueAtoms>,
    pos1_map: Vec<Option<CanonicalPos1>>,
    /// Passing symmetry mates: `(label, None)` borrows `local_atoms` zero-copy for exact identity
    /// ops; `(label, Some(transformed))` holds the transformed atoms for non-identity ops.
    passing_mates: Vec<(String, Option<Vec<BackboneResidueAtoms>>)>,
}

#[derive(Copy, Clone)]
struct AssemblyWildcardScanCtx {
    self_cid: P3dChainId,
    self_sphere: Option<([f32; 3], f32)>,
    cutoff: InterfaceCutoffA,
}

fn build_unique_assembly_partner(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    ctx: AssemblyWildcardScanCtx,
    partner_cid: P3dChainId,
    canon_loaded: ResolvedP3dChain,
    rel_ops: &[RawAssemblyOp],
) -> Option<UniqueAssemblyPartner> {
    let local_atoms = canon_loaded
        .ensemble
        .state0
        .reconstruct_full(&canon_loaded.residues)
        .ok()?;
    let partner_sphere = compute_atoms_bounding_sphere(&local_atoms);
    let base_label = p3d_chain_primary_accession(p3d, partner_cid).map_or_else(
        || chain_suffix_label(&canon_loaded.accession).to_owned(),
        |acc| chain_suffix_label(&acc).to_owned(),
    );
    let labels = assign_symmetry_partner_labels(&base_label, partner_cid == ctx.self_cid, rel_ops);
    let max_sep_sq = match (ctx.self_sphere, partner_sphere) {
        (Some((_, sr)), Some((_, pr))) => {
            let max_sep = sr + pr + ctx.cutoff.angstroms() + MAX_TWO_RESIDUE_CA_REACH_A + 1e-2;
            Some(max_sep * max_sep)
        }
        _ => None,
    };
    let mut passing_mates = Vec::new();
    for (rel_op, label) in rel_ops.iter().zip(labels) {
        if let (Some((sc, _)), Some((pc, _)), Some(limit_sq)) =
            (ctx.self_sphere, partner_sphere, max_sep_sq)
            && dist_sq(sc, rel_op.transform_point(pc)) > limit_sq
        {
            continue;
        }
        let transformed = if rel_op.is_exact_identity() {
            None
        } else {
            Some(transform_backbone_atoms_by_op(&local_atoms, rel_op))
        };
        passing_mates.push((label, transformed));
    }
    if passing_mates.is_empty() {
        return None;
    }
    let origin_0based = canon_loaded.span.start().get();
    let canon_gap_runs = canonicalize_polymer_gap_runs(
        &canon_loaded.ensemble.state0.gap_runs,
        canon_loaded.residues.len(),
    );
    let pos1_map = build_canonical_pos1_map(
        origin_0based,
        canon_loaded.residues.len(),
        canon_gap_runs.as_ref(),
        &canon_loaded.ref_segments,
        RefSegmentTarget::PrimaryAccession,
    );
    Some(UniqueAssemblyPartner {
        loaded: canon_loaded,
        local_atoms,
        pos1_map,
        passing_mates,
    })
}

fn scan_all_assembly1_p3d_partners<F>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    self_cid: P3dChainId,
    self_view: &HeavyAtomChainView<'_>,
    cutoff: InterfaceCutoffA,
    canonicalize: &mut F,
) -> Vec<pvault_3d::InterchainHeavyAtomContactDto>
where
    F: FnMut(ResolvedP3dChain) -> ResolvedP3dChain,
{
    let Some((dedup_ops, self_idx, self_op)) = resolve_assembly1_self_op(p3d, self_cid) else {
        return Vec::new();
    };
    let grouped = collect_non_self_rel_ops_by_chain(
        &dedup_ops,
        self_idx,
        &self_op,
        self_cid,
        self_view.atoms,
    );
    let scan_ctx = AssemblyWildcardScanCtx {
        self_cid,
        self_sphere: compute_atoms_bounding_sphere(self_view.atoms),
        cutoff,
    };
    let mut cached_partners: Vec<UniqueAssemblyPartner> = Vec::new();
    for (raw_cid, rel_ops) in grouped {
        let Some(partner_cid) = P3dChainId::new(raw_cid) else {
            continue;
        };
        let Ok(raw_loaded) = p3d.load_chain_state0(partner_cid) else {
            continue;
        };
        let canon_loaded = canonicalize(raw_loaded);
        if let Some(up) =
            build_unique_assembly_partner(p3d, scan_ctx, partner_cid, canon_loaded, &rel_ops)
        {
            cached_partners.push(up);
        }
    }
    let views: Vec<HeavyAtomChainView<'_>> = cached_partners
        .iter()
        .flat_map(|up| {
            up.passing_mates
                .iter()
                .map(|(label, opt_atoms)| HeavyAtomChainView {
                    chain_label: label.as_str(),
                    residues: &up.loaded.residues,
                    atoms: opt_atoms.as_deref().unwrap_or(&up.local_atoms),
                    frame: &up.loaded.ensemble.state0,
                    pos1_map: &up.pos1_map,
                })
        })
        .collect();
    scan_interchain_heavy_atom_contacts(self_view, &views, cutoff)
}

struct BestSymmetryMate {
    min_d2: f32,
    pose_key: (u32, [i32; 9], [i32; 3]),
    atoms: Vec<BackboneResidueAtoms>,
}

fn select_closest_assembly1_mate_atoms(
    self_atoms: &[BackboneResidueAtoms],
    local_partner_atoms: Vec<BackboneResidueAtoms>,
    rel_ops: &[RawAssemblyOp],
) -> Option<Vec<BackboneResidueAtoms>> {
    if rel_ops.is_empty() {
        return None;
    }
    if rel_ops.len() == 1 {
        let op = &rel_ops[0];
        return Some(if op.is_exact_identity() {
            local_partner_atoms
        } else {
            transform_backbone_atoms_by_op(&local_partner_atoms, op)
        });
    }
    let self_blocks = CaBlockAabb::from_points_with(self_atoms, |a| a.ca);
    let self_sphere = compute_atoms_bounding_sphere(self_atoms);
    let partner_sphere = compute_atoms_bounding_sphere(&local_partner_atoms);
    let mut chosen: Option<BestSymmetryMate> = None;
    for &rel_op in rel_ops {
        if let (Some((sc, sr)), Some((pc, pr))) = (self_sphere, partner_sphere)
            && let Some(best) = &chosen
            && best.min_d2.is_finite()
        {
            let center_d = dist_sq(sc, rel_op.transform_point(pc)).sqrt();
            let lower_bound = (center_d - sr - pr).max(0.0);
            if lower_bound * lower_bound > best.min_d2 + 1e-3 {
                continue;
            }
        }
        let candidate_atoms = if rel_op.is_exact_identity() {
            std::borrow::Cow::Borrowed(local_partner_atoms.as_slice())
        } else {
            std::borrow::Cow::Owned(transform_backbone_atoms_by_op(
                &local_partner_atoms,
                &rel_op,
            ))
        };
        let upper_d2 = chosen.as_ref().map_or(f32::INFINITY, |b| b.min_d2);
        let min_d2 =
            min_ca_distance_sq_pruned(self_atoms, &self_blocks, candidate_atoms.as_ref(), upper_d2);
        let pose_key = canonical_se3_pose_key(&rel_op);
        let better = match &chosen {
            None => true,
            Some(best) => {
                min_d2
                    .total_cmp(&best.min_d2)
                    .then_with(|| pose_key.cmp(&best.pose_key))
                    == core::cmp::Ordering::Less
            }
        };
        if better {
            chosen = Some(BestSymmetryMate {
                min_d2,
                pose_key,
                atoms: candidate_atoms.into_owned(),
            });
        }
    }
    chosen.map(|c| c.atoms)
}

fn load_specific_p3d_partner<F>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    self_cid: P3dChainId,
    self_p3d_acc: &str,
    self_atoms: &[BackboneResidueAtoms],
    partner_req: &str,
    canonicalize: &mut F,
) -> anyhow::Result<(PreparedPartnerChain, String)>
where
    F: FnMut(ResolvedP3dChain) -> ResolvedP3dChain,
{
    let (partner_cid, partner_acc) =
        resolve_specific_partner_p3d_chain_id(p3d, self_cid, self_p3d_acc, partner_req)?;
    let is_homomer = partner_cid == self_cid;
    let base_label = chain_suffix_label(&partner_acc).to_owned();
    let canon_loaded = canonicalize(p3d.load_chain_state0(partner_cid)?);
    let local_atoms = canon_loaded
        .ensemble
        .state0
        .reconstruct_full(&canon_loaded.residues)?;

    let assembly_rel_ops =
        resolve_assembly1_self_op(p3d, self_cid).and_then(|(dedup_ops, self_idx, self_op)| {
            let mut grouped = collect_non_self_rel_ops_by_chain(
                &dedup_ops, self_idx, &self_op, self_cid, self_atoms,
            );
            grouped.remove(&partner_cid.get())
        });

    let partner_atoms = match assembly_rel_ops {
        Some(rel_ops) if !rel_ops.is_empty() => {
            select_closest_assembly1_mate_atoms(self_atoms, local_atoms, &rel_ops).ok_or_else(
                || GeometryCoordError::NoPartnerSymmetryMate {
                    target: self_p3d_acc.to_owned(),
                    partner: partner_req.to_owned(),
                },
            )?
        }
        _ if is_homomer => {
            return Err(GeometryCoordError::NoPartnerSymmetryMate {
                target: self_p3d_acc.to_owned(),
                partner: partner_req.to_owned(),
            }
            .into());
        }
        _ => local_atoms,
    };

    let partner_label = if is_homomer {
        format!("{base_label}#sym1")
    } else {
        base_label
    };
    let prepared = build_prepared_partner_from_atoms(canon_loaded, partner_label, partner_atoms);
    Ok((prepared, partner_acc))
}

/// Evaluates explicit cross-chain `residue_pairs: [[r_self, r_partner]]` between `self_ctx`
/// and a single resolved partner chain (`INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`,
/// `INV-GEOM-DISULFIDE-DSE-3`).
fn measure_cross_chain_contact_pairs(
    self_ctx: &SelfInterchainContext<'_>,
    self_view: &HeavyAtomChainView<'_>,
    self_canon_gaps: &[PolymerGapRun],
    partner: &PreparedPartnerChain,
    contact_pairs: &[ResidueContactQuery],
) -> anyhow::Result<Vec<ResidueContactMeasurementDto>> {
    if contact_pairs.is_empty() {
        return Ok(Vec::new());
    }
    let self_hse_up = pvault_3d::compute_hse_up_counts(self_view.atoms);
    let self_dssp = pvault_3d::compute_dssp_secondary_structure_with_gaps(
        self_view.atoms,
        Some(self_ctx.residues),
        self_canon_gaps,
    );
    let self_quality = pvault_3d::PerResidue3dQuality::from_quality_q(
        self_ctx.is_experimental,
        &self_ctx.frame.quality_q,
    );
    let partner_hse_up = pvault_3d::compute_hse_up_counts(&partner.atoms);
    let partner_dssp = pvault_3d::compute_dssp_secondary_structure_with_gaps(
        &partner.atoms,
        Some(&partner.residues),
        &partner.canon_gap_runs,
    );
    let partner_quality = pvault_3d::PerResidue3dQuality::from_quality_q(
        partner.is_experimental,
        &partner.frame.quality_q,
    );

    let partner_view = partner.as_heavy_view();
    let mut out = Vec::with_capacity(contact_pairs.len());
    for pair in contact_pairs {
        let r1_0 = translate_canonical_pos_1based_with_segments(
            self_ctx.origin_0based,
            self_ctx.residues.len(),
            self_canon_gaps,
            self_ctx.ref_segments,
            self_ctx.ref_segment_target,
            pair.r1.get(),
        )
        .map_err(map_canonical_pos_error)?;
        let r2_0 = translate_canonical_pos_1based_with_segments(
            partner.origin_0based,
            partner.residues.len(),
            &partner.canon_gap_runs,
            &partner.ref_segments,
            RefSegmentTarget::PrimaryAccession,
            pair.r2.get(),
        )
        .map_err(map_canonical_pos_error)?;

        let measured = measure_residue_pair_heavy_atoms(self_view, r1_0, &partner_view, r2_0)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Cross-chain residue pair ({}, {}) contains non-finite coordinates",
                    pair.r1.get(),
                    pair.r2.get()
                )
            })?;
        let cb_raw = dist_sq(self_view.atoms[r1_0].cb, partner.atoms[r2_0].cb).sqrt();
        let cb_rounded = (cb_raw * 1000.0).round() / 1000.0;
        let r1_site = self_hse_up
            .get(r1_0)
            .zip(self_dssp.states.get(r1_0))
            .map(|(&up, &ss)| pvault_3d::format_residue_site_context(up, ss, self_quality, r1_0));
        let r2_site = partner_hse_up
            .get(r2_0)
            .zip(partner_dssp.states.get(r2_0))
            .map(|(&up, &ss)| {
                pvault_3d::format_residue_site_context(up, ss, partner_quality, r2_0)
            });
        out.push(ResidueContactMeasurementDto {
            r1: pair.r1,
            r2: pair.r2,
            r1_aa: char::from(self_ctx.residues[r1_0].to_ascii_upper()),
            r2_aa: char::from(partner.residues[r2_0].to_ascii_upper()),
            r1_site,
            r2_site,
            anchor_blocks_decoded: [
                self_ctx.frame.anchor_block_index(r1_0),
                partner.frame.anchor_block_index(r2_0),
            ],
            ca_ca_angstroms: measured.ca_dist_a,
            cb_cb_angstroms: measured.cb_dist_a.unwrap_or(cb_rounded),
            contact_8a: cb_raw <= 8.0,
            partner_chain: Some(partner.chain_label.clone()),
            min_heavy_atom_dist_a: Some(measured.min_heavy_atom_dist_a),
            self_atom: Some(measured.self_atom.to_owned()),
            partner_atom: Some(measured.partner_atom.to_owned()),
            disulfide_dse: measured.disulfide_dse,
        });
    }
    Ok(out)
}

/// Evaluates `.p3d` inter-chain heavy-atom contacts (and cross-chain `contact_pairs` when
/// `spec` targets a single specific chain) and stamps them onto `report`.
pub(super) fn attach_p3d_interchain_geometry<F>(
    p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    self_ctx: &SelfInterchainContext<'_>,
    spec: &PartnerGeometrySpec,
    cross_chain_pairs: &[ResidueContactQuery],
    report: &mut Geometry3dReportDto,
    mut canonicalize_partner: F,
) -> anyhow::Result<()>
where
    F: FnMut(ResolvedP3dChain) -> ResolvedP3dChain,
{
    let self_atoms = self_ctx.frame.reconstruct_full(self_ctx.residues)?;
    let self_canon_gaps =
        canonicalize_polymer_gap_runs(&self_ctx.frame.gap_runs, self_ctx.residues.len());
    let self_pos1_map = build_canonical_pos1_map(
        self_ctx.origin_0based,
        self_ctx.residues.len(),
        self_canon_gaps.as_ref(),
        self_ctx.ref_segments,
        self_ctx.ref_segment_target,
    );
    let self_view = HeavyAtomChainView {
        chain_label: chain_suffix_label(self_ctx.accession),
        residues: self_ctx.residues,
        atoms: &self_atoms,
        frame: self_ctx.frame,
        pos1_map: &self_pos1_map,
    };

    let Some(p3d) = p3d else {
        return handle_no_p3d_partner(self_ctx.accession, spec, report);
    };
    let Some(self_cid) = self_ctx.p3d_chain_id else {
        return handle_no_p3d_partner(self_ctx.accession, spec, report);
    };
    let self_p3d_acc =
        p3d_chain_primary_accession(p3d, self_cid).unwrap_or_else(|| self_ctx.accession.to_owned());

    match spec.selector_kind() {
        PartnerSelectorKind::AllAssemblyPartners => {
            let contacts = scan_all_assembly1_p3d_partners(
                p3d,
                self_cid,
                &self_view,
                spec.interface_cutoff_a,
                &mut canonicalize_partner,
            );
            stamp_interchain_contacts(report, "*".to_owned(), spec.interface_cutoff_a, contacts);
        }
        PartnerSelectorKind::SpecificChain(partner_req) => {
            let (partner, partner_acc) = load_specific_p3d_partner(
                p3d,
                self_cid,
                &self_p3d_acc,
                &self_atoms,
                partner_req,
                &mut canonicalize_partner,
            )?;
            let views = [partner.as_heavy_view()];
            let contacts =
                scan_interchain_heavy_atom_contacts(&self_view, &views, spec.interface_cutoff_a);
            if !cross_chain_pairs.is_empty() {
                report.pair_distances = measure_cross_chain_contact_pairs(
                    self_ctx,
                    &self_view,
                    self_canon_gaps.as_ref(),
                    &partner,
                    cross_chain_pairs,
                )?;
            }
            stamp_interchain_contacts(report, partner_acc, spec.interface_cutoff_a, contacts);
        }
    }
    Ok(())
}

fn handle_no_p3d_partner(
    self_accession: &str,
    spec: &PartnerGeometrySpec,
    report: &mut Geometry3dReportDto,
) -> anyhow::Result<()> {
    match spec.selector_kind() {
        PartnerSelectorKind::AllAssemblyPartners => {
            stamp_interchain_contacts(report, "*".to_owned(), spec.interface_cutoff_a, Vec::new());
            Ok(())
        }
        PartnerSelectorKind::SpecificChain(partner_req) => {
            Err(GeometryCoordError::PartnerChainNotFound {
                target: self_accession.to_owned(),
                partner: partner_req.to_owned(),
                available_hint: "target structure has no attached .p3d biological assembly"
                    .to_owned(),
            }
            .into())
        }
    }
}

fn stamp_interchain_contacts(
    report: &mut Geometry3dReportDto,
    partner_accession: String,
    cutoff: InterfaceCutoffA,
    contacts: Vec<pvault_3d::InterchainHeavyAtomContactDto>,
) {
    report.partner_accession = Some(partner_accession);
    report.interface_cutoff_a = Some(cutoff.angstroms());
    report.total_interchain_contacts = Some(contacts.len());
    report.interchain_contacts_truncated = false;
    report.interchain_contacts_artifact_uri = None;
    report.interchain_contacts = contacts;
}

fn prepare_staged_partner(chain: &StagedChainEntry) -> anyhow::Result<PreparedPartnerChain> {
    let resolved_3d = &chain.precomputed_3d.resolved_3d;
    let residues = chain.precomputed_3d.active_3d_residues().to_vec();
    let atoms = if chain.precomputed_3d.atoms0.len() == residues.len() {
        chain.precomputed_3d.atoms0.clone()
    } else {
        resolved_3d.ensemble.state0.reconstruct_full(&residues)?
    };
    let origin_0based = resolved_3d.span.map_or(0, |s| s.start().get());
    let canon_gap_runs =
        canonicalize_polymer_gap_runs(&resolved_3d.ensemble.state0.gap_runs, residues.len())
            .into_owned();
    let pos1_map = build_canonical_pos1_map(
        origin_0based,
        residues.len(),
        &canon_gap_runs,
        &resolved_3d.ref_segments,
        RefSegmentTarget::PrimaryAccession,
    );
    Ok(PreparedPartnerChain {
        chain_label: chain.chain_id.clone(),
        residues,
        atoms,
        frame: resolved_3d.ensemble.state0.clone(),
        is_experimental: chain.source.is_experimental(),
        origin_0based,
        canon_gap_runs,
        ref_segments: resolved_3d.ref_segments.clone(),
        pos1_map,
    })
}

fn resolve_staged_partner_entry<'a>(
    self_handle: Option<&str>,
    bundle: &'a StagedStructureBundle,
    self_chain: &StagedChainEntry,
    partner_req: &str,
) -> anyhow::Result<&'a StagedChainEntry> {
    let target_chain_label = if looks_like_staged_structure_handle(partner_req) {
        let parsed = parse_staged_structure_ref(partner_req)?;
        if let Some(sh) = self_handle
            && parsed.handle != sh
        {
            return Err(GeometryCoordError::IncompatiblePartnerFrame {
                target: format!("{sh}#{}", self_chain.chain_id),
                partner: partner_req.to_owned(),
                reason: "staged partner handle belongs to a different uploaded structure bundle"
                    .to_owned(),
            }
            .into());
        }
        parsed
            .chain
            .ok_or_else(|| GeometryCoordError::PartnerChainNotFound {
                target: self_chain.accession.clone(),
                partner: partner_req.to_owned(),
                available_hint: format!(
                    "specify #<chain>; available chains: [{}]",
                    bundle.available_chain_labels()
                ),
            })?
    } else {
        partner_req
    };

    let partner_entry = bundle.select_chain(Some(target_chain_label)).map_err(|_| {
        GeometryCoordError::PartnerChainNotFound {
            target: self_chain.accession.clone(),
            partner: partner_req.to_owned(),
            available_hint: format!("available chains: [{}]", bundle.available_chain_labels()),
        }
    })?;
    if partner_entry.chain_id == self_chain.chain_id {
        return Err(GeometryCoordError::NoPartnerSymmetryMate {
            target: self_chain.accession.clone(),
            partner: partner_req.to_owned(),
        }
        .into());
    }
    Ok(partner_entry)
}

/// Evaluates same-frame inter-chain heavy-atom contacts (and cross-chain `residue_pairs`) on a
/// staged `@s_<16-hex>` multi-chain complex (`INV-GEOM-INTERCHAIN-SE3-2`).
pub(super) fn attach_staged_interchain_geometry(
    self_handle: Option<&str>,
    bundle: &StagedStructureBundle,
    self_chain: &StagedChainEntry,
    spec: &PartnerGeometrySpec,
    cross_chain_pairs: &[ResidueContactQuery],
    report: &mut Geometry3dReportDto,
) -> anyhow::Result<()> {
    let resolved_3d = &self_chain.precomputed_3d.resolved_3d;
    let active_residues = self_chain.precomputed_3d.active_3d_residues();
    let reconstructed_self;
    let self_atoms: &[BackboneResidueAtoms] =
        if self_chain.precomputed_3d.atoms0.len() == active_residues.len() {
            &self_chain.precomputed_3d.atoms0
        } else {
            reconstructed_self = resolved_3d
                .ensemble
                .state0
                .reconstruct_full(active_residues)?;
            &reconstructed_self
        };
    let origin_0based = resolved_3d.span.map_or(0, |s| s.start().get());
    let self_canon_gaps =
        canonicalize_polymer_gap_runs(&resolved_3d.ensemble.state0.gap_runs, active_residues.len());
    let self_pos1_map = build_canonical_pos1_map(
        origin_0based,
        active_residues.len(),
        self_canon_gaps.as_ref(),
        &resolved_3d.ref_segments,
        RefSegmentTarget::PrimaryAccession,
    );
    let self_ctx = SelfInterchainContext {
        accession: &self_chain.accession,
        p3d_chain_id: None,
        residues: active_residues,
        frame: &resolved_3d.ensemble.state0,
        is_experimental: self_chain.source.is_experimental(),
        origin_0based,
        ref_segments: &resolved_3d.ref_segments,
        ref_segment_target: RefSegmentTarget::PrimaryAccession,
    };
    let self_view = HeavyAtomChainView {
        chain_label: &self_chain.chain_id,
        residues: active_residues,
        atoms: self_atoms,
        frame: &resolved_3d.ensemble.state0,
        pos1_map: &self_pos1_map,
    };

    match spec.selector_kind() {
        PartnerSelectorKind::AllAssemblyPartners => {
            let mut partners = Vec::new();
            for sibling in &bundle.chains {
                if sibling.chain_id != self_chain.chain_id {
                    partners.push(prepare_staged_partner(sibling)?);
                }
            }
            let views: Vec<HeavyAtomChainView<'_>> = partners
                .iter()
                .map(PreparedPartnerChain::as_heavy_view)
                .collect();
            let contacts =
                scan_interchain_heavy_atom_contacts(&self_view, &views, spec.interface_cutoff_a);
            stamp_interchain_contacts(report, "*".to_owned(), spec.interface_cutoff_a, contacts);
        }
        PartnerSelectorKind::SpecificChain(partner_req) => {
            let partner_entry =
                resolve_staged_partner_entry(self_handle, bundle, self_chain, partner_req)?;
            let partner = prepare_staged_partner(partner_entry)?;
            let views = [partner.as_heavy_view()];
            let contacts =
                scan_interchain_heavy_atom_contacts(&self_view, &views, spec.interface_cutoff_a);
            if !cross_chain_pairs.is_empty() {
                report.pair_distances = measure_cross_chain_contact_pairs(
                    &self_ctx,
                    &self_view,
                    self_canon_gaps.as_ref(),
                    &partner,
                    cross_chain_pairs,
                )?;
            }
            stamp_interchain_contacts(
                report,
                partner_entry.accession.clone(),
                spec.interface_cutoff_a,
                contacts,
            );
        }
    }
    Ok(())
}
