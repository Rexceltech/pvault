//! Per-Chain/Model Accumulation, Metal/Cofactor Contact Detection, Gap Extraction &
//! `MODEL 1..M` Chain Grouping (`pvault_3d::pdb_ingest::chain_builder`).

use super::accumulator::{
    BackboneAtomSlot, ChiAtomSlot, HetatmDonorKind, HetatmHeavyAtom, ResidueAccumulatorKey,
    ResidueAtomAccumulator, ResidueAtomHeader, SeqIdOrigin,
};
use super::assembly::{ChainAssemblyInputSnapshot, resolve_entry_assembly1_info};
use super::entity_meta::{
    ChainRefSequenceMapping, ExtractedStructureMeta, ParsedUniprotRefSegment,
};
use super::{ParsedConformationModel, ParsedStructureChain};
use crate::math::dist_sq;
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, PolymerGapRun};
use pvault_core::types::{
    COFACTOR_CONTACT_DIST_SQ_ANGSTROM, CofactorCode, MAX_COFACTORS_PER_CHAIN,
    MAX_REF_SEGMENTS_PER_CHAIN, RawRefSeqSegment, Residue, elect_primary_ref_accession_flags,
    polymer_sep_slice, validate_chain_ref_segments_bijection,
};
use std::collections::{HashMap, HashSet};

/// Squared heavy-atom coordination sphere cutoff (`2.8 Å * 2.8 Å = 7.84 Å²`, Harding 2004/2006)
/// for entry-wide Model-1 metal ion valence validation (`INV-COFACTOR-VALENCE-28A`).
const METAL_COORD_DIST_SQ_ANGSTROM: f32 = 7.84_f32;
/// Coarse CA-to-metal prefilter radius squared (`10.5 Å * 10.5 Å = 110.25 Å²`, `INV-S1B-6`)
/// strictly bounding Engh & Huber (1991) max sidechain reach (`Arg NH2 7.31 Å`, `Tyr OH 6.43 Å`,
/// `Lys NZ 6.35 Å`) + `2.80 Å` coordination cutoff (`10.11 Å < 10.5 Å`).
const METAL_COORD_CA_COARSE_SQ: f32 = 10.5_f32 * 10.5_f32;
/// Chain $C_\alpha$ AABB padding (`12.0 Å`, `INV-S1B-6`) strictly bounding Engh & Huber (1991)
/// extended `Arg NH2` reach (`7.31 Å`) + `4.50 Å` cofactor contact cutoff (`11.81 Å < 12.0 Å`).
const COFACTOR_AABB_MARGIN_A: f32 = 12.0_f32;
/// Per-residue coarse $C_\alpha$-to-cofactor rejection radius squared (`12.0 Å * 12.0 Å = 144.0 Å²`,
/// `INV-S1B-6`) matching [`COFACTOR_AABB_MARGIN_A`].
const COFACTOR_CA_COARSE_SQ: f32 = COFACTOR_AABB_MARGIN_A * COFACTOR_AABB_MARGIN_A;

#[derive(Default)]
pub(super) struct ChainModelBuilder {
    pub(super) chain_label: String,
    pub(super) model_num: u16,
    pub(super) sifts_accession: String,
    pub(super) label_asym_ids: Vec<String>,
    pub(super) entity_id: String,
    pub(super) accumulators: Vec<ResidueAtomAccumulator>,
    pub(super) index_by_key: HashMap<ResidueAccumulatorKey, usize>,
}

pub(super) struct FinalizedChainModel {
    pub(super) chain_label: String,
    pub(super) sifts_accession: String,
    pub(super) label_asym_ids: Vec<String>,
    pub(super) entity_id: String,
    pub(super) model: ParsedConformationModel,
    pub(super) bound_cofactors: Vec<CofactorCode>,
    pub(super) cofactor_contact_positions: Vec<u16>,
    pub(super) ref_segments: Vec<RawRefSeqSegment>,
}

#[inline]
fn is_valence_gated_metal_ion(code: CofactorCode) -> bool {
    code.is_structural_transition_metal() || code.is_catalytic_alkaline_earth_cation()
}

/// Counts `(protein_nos_donors, protein_on_donors)` within `<= 2.8 Å` of `metal_xyz` across ALL
/// `MODEL 1` polymer chains in the entry (`INV-COFACTOR-VALENCE-28A`).
///
/// Uses strictly modeled backbone `N`, **modeled-only** backbone `O` (never analytically
/// reconstructed `O`), and `altLoc`-compacted coordinating sidechain `N/O/S` heavy atoms.
fn count_entry_protein_metal_donors(
    builders: &[ChainModelBuilder],
    metal_xyz: [f32; 3],
) -> (u32, u32) {
    let mut protein_nos = 0u32;
    let mut protein_on = 0u32;
    let o_bit = BackboneAtomSlot::O.bit();

    for builder in builders {
        if builder.model_num != 1 {
            continue;
        }
        for acc in &builder.accumulators {
            if !acc.has_mandatory_triad() {
                continue;
            }
            let ca = acc.coords[BackboneAtomSlot::Ca as usize];
            if dist_sq(ca, metal_xyz) > METAL_COORD_CA_COARSE_SQ {
                continue;
            }
            if dist_sq(acc.coords[BackboneAtomSlot::N as usize], metal_xyz)
                <= METAL_COORD_DIST_SQ_ANGSTROM
            {
                protein_nos += 1;
                protein_on += 1;
            }
            if (acc.present_mask & o_bit) != 0
                && dist_sq(acc.coords[BackboneAtomSlot::O as usize], metal_xyz)
                    <= METAL_COORD_DIST_SQ_ANGSTROM
            {
                protein_nos += 1;
                protein_on += 1;
            }
            for k in 0..usize::from(acc.sidechain_count) {
                if dist_sq(acc.sidechain_coords[k], metal_xyz) <= METAL_COORD_DIST_SQ_ANGSTROM {
                    protein_nos += 1;
                    if (acc.sidechain_is_sulfur_mask & (1u8 << k)) == 0 {
                        protein_on += 1;
                    }
                }
            }
        }
    }
    (protein_nos, protein_on)
}

/// Filters `hetatm_atoms` entry-wide on `MODEL 1` by applying full-atom `<= 2.8 Å` ion-class-aware
/// coordination valence validation to every distinct monoatomic metal ion instance (`ZN/FE/...`
/// and `MG/MN/MN3/CA`) before per-chain `<= 4.5 Å` pocket attribution (`INV-COFACTOR-VALENCE-28A`).
fn filter_validated_hetatm_atoms(
    builders: &[ChainModelBuilder],
    hetatm_atoms: &[HetatmHeavyAtom],
) -> Vec<HetatmHeavyAtom> {
    if hetatm_atoms.is_empty() {
        return Vec::new();
    }
    let has_any_metal = hetatm_atoms
        .iter()
        .any(|h| is_valence_gated_metal_ion(h.code));
    if !has_any_metal {
        return hetatm_atoms.to_vec();
    }

    let coligand_donors: Vec<[f32; 3]> = hetatm_atoms
        .iter()
        .filter(|h| h.donor_kind != HetatmDonorKind::None)
        .map(|h| h.xyz)
        .collect();

    let mut validated_instances: HashSet<(CofactorCode, u64)> = HashSet::new();
    let mut evaluated_instances: HashSet<(CofactorCode, u64)> = HashSet::new();

    for het in hetatm_atoms {
        if !is_valence_gated_metal_ion(het.code) {
            continue;
        }
        let key = (het.code, het.instance_key);
        if !evaluated_instances.insert(key) {
            continue;
        }
        let (protein_nos, protein_on) = count_entry_protein_metal_donors(builders, het.xyz);
        let coligand_nos = coligand_donors
            .iter()
            .filter(|&&pt| dist_sq(pt, het.xyz) <= METAL_COORD_DIST_SQ_ANGSTROM)
            .count();
        let coligand_u32 = u32::try_from(coligand_nos).unwrap_or(u32::MAX);

        let passes = if het.code.is_structural_transition_metal() {
            protein_nos >= 3 || (protein_nos >= 2 && coligand_u32 >= 1)
        } else {
            // Catalytic / alkaline-earth cations (MG, MN, MN3, CA): require >= 1 protein O/N donor
            // and >= 3 combined protein O/N + organic co-ligand N/O/S donors within <= 2.8 Å.
            protein_on >= 1 && protein_on.saturating_add(coligand_u32) >= 3
        };
        if passes {
            validated_instances.insert(key);
        }
    }

    hetatm_atoms
        .iter()
        .copied()
        .filter(|h| {
            !is_valence_gated_metal_ion(h.code)
                || validated_instances.contains(&(h.code, h.instance_key))
        })
        .collect()
}

/// Derives verified crystallized construct `SEQRES` metrics `(seqres_full_len, seqres_n_lead)`
/// atomically for `model0`, failing closed to `(0, 0)` whenever `full_chain_len == 0`,
/// `full_chain_len > u16::MAX`, coordinates overflow `full_chain_len`, `LabelPolySeq` lacks a
/// valid `>= 1` `first_modeled_polymer_seq`, or a legacy `.pdb` `AuthorResSeq` chain lacks a
/// unique unambiguous `SEQRES` prefix match.
fn derive_chain_seqres_metrics(
    model0: &ParsedConformationModel,
    full_chain_len: u32,
    seqres_residues: &[Residue],
) -> (u16, u16) {
    let Ok(full_len_u16) = u16::try_from(full_chain_len) else {
        return (0, 0);
    };
    let full_len = usize::from(full_len_u16);
    if full_len == 0 || model0.residues.is_empty() {
        return (0, 0);
    }
    let gap_missing: usize = model0
        .gap_runs
        .iter()
        .map(|g| usize::from(g.missing_residues))
        .sum();
    let polymer_span_len = model0.residues.len().saturating_add(gap_missing);
    if polymer_span_len > full_len {
        return (0, 0);
    }
    match model0.seq_origin {
        SeqIdOrigin::LabelPolySeq => {
            let Some(first_seq) = model0.first_modeled_polymer_seq.filter(|&v| v >= 1) else {
                return (0, 0);
            };
            let Ok(lead) = usize::try_from(first_seq - 1) else {
                return (0, 0);
            };
            if lead.saturating_add(polymer_span_len) <= full_len
                && let Ok(lead_u16) = u16::try_from(lead)
            {
                (full_len_u16, lead_u16)
            } else {
                (0, 0)
            }
        }
        SeqIdOrigin::AuthorResSeq => {
            let probe_len = model0.residues.len().min(6);
            if probe_len < 3 || seqres_residues.len() < probe_len {
                return (0, 0);
            }
            let probe = &model0.residues[..probe_len];
            let mut matched_idx: Option<usize> = None;
            for idx in 0..=(seqres_residues.len() - probe_len) {
                if &seqres_residues[idx..idx + probe_len] == probe {
                    if matched_idx.is_some() {
                        // Ambiguous repeating prefix -> fail closed atomically to (0, 0)
                        return (0, 0);
                    }
                    matched_idx = Some(idx);
                }
            }
            match matched_idx {
                Some(idx) if idx.saturating_add(polymer_span_len) <= full_len => {
                    u16::try_from(idx).map_or((0, 0), |lead_u16| (full_len_u16, lead_u16))
                }
                _ => (0, 0),
            }
        }
    }
}

fn compute_chain_cofactor_contacts(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    atoms: &[BackboneResidueAtoms],
    hetatm_atoms: &[HetatmHeavyAtom],
) -> (Vec<CofactorCode>, Vec<u16>) {
    if hetatm_atoms.is_empty() || valid_indices.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Expand chain CA AABB by 12.0 Å (Engh & Huber extended Arg NH2 7.31 Å + 4.50 Å contact cutoff).
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    for bb in atoms {
        for k in 0..3 {
            if bb.ca[k] < min_xyz[k] {
                min_xyz[k] = bb.ca[k];
            }
            if bb.ca[k] > max_xyz[k] {
                max_xyz[k] = bb.ca[k];
            }
        }
    }
    let margin = COFACTOR_AABB_MARGIN_A;
    let nearby_het: Vec<HetatmHeavyAtom> = hetatm_atoms
        .iter()
        .copied()
        .filter(|h| {
            h.xyz[0] >= min_xyz[0] - margin
                && h.xyz[0] <= max_xyz[0] + margin
                && h.xyz[1] >= min_xyz[1] - margin
                && h.xyz[1] <= max_xyz[1] + margin
                && h.xyz[2] >= min_xyz[2] - margin
                && h.xyz[2] <= max_xyz[2] + margin
        })
        .collect();
    if nearby_het.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut bound_cofactors: Vec<CofactorCode> = Vec::new();
    let mut contact_positions: Vec<u16> = Vec::new();

    for (pos, (&acc_idx, bb)) in valid_indices.iter().zip(atoms.iter()).enumerate() {
        let Ok(pos_u16) = u16::try_from(pos) else {
            break;
        };
        let acc = &accumulators[acc_idx];
        let sc_slice = &acc.sidechain_coords[..usize::from(acc.sidechain_count)];
        let bb_coords = [bb.n, bb.ca, bb.c, bb.o, bb.cb];

        let mut res_in_contact = false;
        for het in &nearby_het {
            // Fast 12.0 Å CA coarse rejection before testing up to 11 residue heavy atoms (`INV-S1B-6`)
            if dist_sq(bb.ca, het.xyz) > COFACTOR_CA_COARSE_SQ {
                continue;
            }
            let hit = bb_coords
                .iter()
                .chain(sc_slice.iter())
                .any(|&pt| dist_sq(pt, het.xyz) <= COFACTOR_CONTACT_DIST_SQ_ANGSTROM);
            if hit {
                res_in_contact = true;
                if !bound_cofactors.contains(&het.code)
                    && bound_cofactors.len() < MAX_COFACTORS_PER_CHAIN
                {
                    bound_cofactors.push(het.code);
                }
            }
        }
        if res_in_contact {
            contact_positions.push(pos_u16);
        }
    }

    bound_cofactors.sort_unstable();
    bound_cofactors.dedup();
    (bound_cofactors, contact_positions)
}

fn resolve_segment_poly_bounds(
    seg: &ParsedUniprotRefSegment,
    seq_origin: SeqIdOrigin,
) -> Option<(i32, i32)> {
    let (pb, pe) = match seq_origin {
        SeqIdOrigin::LabelPolySeq => (seg.seq_align_beg?, seg.seq_align_end?),
        SeqIdOrigin::AuthorResSeq => (
            seg.auth_seq_align_beg.or(seg.seq_align_beg)?,
            seg.auth_seq_align_end.or(seg.seq_align_end)?,
        ),
    };
    if pe < pb || seg.db_align_beg == 0 || seg.db_align_end < seg.db_align_beg {
        return None;
    }
    let poly_len = i64::from(pe) - i64::from(pb);
    let db_len = i64::from(seg.db_align_end) - i64::from(seg.db_align_beg);
    (poly_len == db_len).then_some((pb, pe))
}

fn push_projected_ref_segment_run(
    out: &mut Vec<RawRefSeqSegment>,
    seg: &ParsedUniprotRefSegment,
    poly_beg: i32,
    run_start_pos: usize,
    run_end_excl: usize,
    run_start_res_seq: i32,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if run_start_pos >= run_end_excl || out.len() >= MAX_REF_SEGMENTS_PER_CHAIN {
        return false;
    }
    let (Ok(atom_start), Ok(atom_end)) =
        (u16::try_from(run_start_pos), u16::try_from(run_end_excl))
    else {
        return false;
    };
    let delta_beg = i64::from(run_start_res_seq) - i64::from(poly_beg);
    let ref_start_i64 = i64::from(seg.db_align_beg) + delta_beg;
    let poly_span = polymer_sep_slice(gap_runs, run_start_pos, run_end_excl - 1);
    let ref_end_i64 = ref_start_i64 + i64::try_from(poly_span).unwrap_or(i64::MAX);
    let (Ok(ref_start), Ok(ref_end)) = (u16::try_from(ref_start_i64), u16::try_from(ref_end_i64))
    else {
        return false;
    };
    if ref_start == 0 || ref_end < ref_start || ref_end > seg.db_align_end {
        return false;
    }
    out.push(RawRefSeqSegment {
        ref_accession: seg.ref_accession,
        chain_atom_start: atom_start,
        chain_atom_end: atom_end,
        ref_start_1based: ref_start,
        ref_end_1based: ref_end,
        flags: 0,
        reserved: [0; 7],
    });
    true
}

/// Projects validated chimeric `UniProt` `_struct_ref_seq` / `DBREF` segments onto exact modeled
/// `ModelAtomIdx0` intervals, splitting legacy `.pdb` `AuthorResSeq` intact-bond numbering skips
/// so every emitted [`RawRefSeqSegment`] strictly obeys `INV-PV3DREF1-BIJECTION-2`.
fn project_chimeric_ref_segments(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    gap_runs: &[PolymerGapRun],
    ref_mapping: &ChainRefSequenceMapping,
) -> Vec<RawRefSeqSegment> {
    let raw_segs = ref_mapping.chimeric_segments();
    if raw_segs.is_empty()
        || valid_indices.is_empty()
        || valid_indices.len() > usize::from(u16::MAX)
    {
        return Vec::new();
    }
    let seq_origin = accumulators[valid_indices[0]].seq_origin;
    let resolved_segs: Vec<(&ParsedUniprotRefSegment, i32, i32)> = raw_segs
        .iter()
        .filter_map(|seg| {
            let (pb, pe) = resolve_segment_poly_bounds(seg, seq_origin)?;
            Some((seg, pb, pe))
        })
        .collect();
    if resolved_segs.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    // Single-pass scan in modeled atom order so legacy PDB non-monotonic AuthorResSeq
    // fusion numbering (e.g. 2RH1: 29..230 -> 1002..1161 -> 263..342) projects faithfully.
    let mut active: Option<(usize, usize, i32)> = None;
    for (pos, &acc_idx) in valid_indices.iter().enumerate() {
        let acc = &accumulators[acc_idx];
        let matched = if acc.seq_origin == seq_origin {
            let mut hit: Option<usize> = None;
            for (s_idx, &(_, pb, pe)) in resolved_segs.iter().enumerate() {
                if acc.res_seq >= pb && acc.res_seq <= pe {
                    if hit.is_some() {
                        return Vec::new();
                    }
                    hit = Some(s_idx);
                }
            }
            hit
        } else {
            None
        };

        if let Some((cur_s_idx, rs_pos, rs_seq)) = active {
            let still_same_run = matched == Some(cur_s_idx) && {
                let expected_sep = i64::from(acc.res_seq) - i64::from(rs_seq);
                let actual_sep =
                    i64::try_from(polymer_sep_slice(gap_runs, rs_pos, pos)).unwrap_or(i64::MAX);
                expected_sep == actual_sep
            };
            if !still_same_run {
                let (seg, pb, _) = resolved_segs[cur_s_idx];
                if !push_projected_ref_segment_run(&mut out, seg, pb, rs_pos, pos, rs_seq, gap_runs)
                {
                    return Vec::new();
                }
                active = matched.map(|s_idx| (s_idx, pos, acc.res_seq));
            }
        } else if let Some(s_idx) = matched {
            active = Some((s_idx, pos, acc.res_seq));
        }
    }
    if let Some((cur_s_idx, rs_pos, rs_seq)) = active {
        let (seg, pb, _) = resolved_segs[cur_s_idx];
        if !push_projected_ref_segment_run(
            &mut out,
            seg,
            pb,
            rs_pos,
            valid_indices.len(),
            rs_seq,
            gap_runs,
        ) {
            return Vec::new();
        }
    }

    if out.is_empty() || out.len() > MAX_REF_SEGMENTS_PER_CHAIN {
        return Vec::new();
    }
    elect_primary_ref_accession_flags(&mut out);
    if !validate_chain_ref_segments_bijection(&out, valid_indices.len(), gap_runs) {
        return Vec::new();
    }
    out
}

fn extract_polymer_gap_runs(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    atoms: &[BackboneResidueAtoms],
) -> Vec<PolymerGapRun> {
    let mut gap_runs = Vec::new();
    for pos in 1..valid_indices.len() {
        let Ok(pos_u16) = u16::try_from(pos) else {
            break;
        };
        let prev = &accumulators[valid_indices[pos - 1]];
        let curr = &accumulators[valid_indices[pos]];
        let physical_break =
            dist_sq(atoms[pos - 1].c, atoms[pos].n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX;
        let missing_polymer: u16 = if prev.seq_origin == curr.seq_origin {
            let raw_delta = i64::from(curr.res_seq) - i64::from(prev.res_seq);
            // For AuthorResSeq (e.g., Kabat/Chothia antibody numbering or His-tag -1 -> 1 skips),
            // an intact covalent peptide bond (dist(C_{r-1}, N_r) <= 2.5 Å) proves zero missing
            // polymer residues regardless of author numbering jumps (`INV-S1B-7`).
            let intact_author_numbering_skip =
                curr.seq_origin == SeqIdOrigin::AuthorResSeq && !physical_break;
            if raw_delta > 1 && !intact_author_numbering_skip {
                let missing = (raw_delta - 1).min(i64::from(u16::MAX));
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "missing is in 1..=u16::MAX"
                )]
                {
                    missing as u16
                }
            } else {
                0
            }
        } else {
            0
        };
        if missing_polymer > 0 {
            gap_runs.push(PolymerGapRun {
                atom_idx: pos_u16,
                missing_residues: missing_polymer,
            });
        } else if physical_break {
            gap_runs.push(PolymerGapRun {
                atom_idx: pos_u16,
                missing_residues: 0,
            });
        }
    }
    gap_runs
}

impl ChainModelBuilder {
    #[inline]
    fn resolve_or_insert_accumulator_mut(
        &mut self,
        key: ResidueAccumulatorKey,
        residue: Residue,
    ) -> &mut ResidueAtomAccumulator {
        if self
            .accumulators
            .last()
            .is_some_and(|last| last.key() == key)
        {
            let last_idx = self.accumulators.len() - 1;
            return &mut self.accumulators[last_idx];
        }
        if let Some(&existing_idx) = self.index_by_key.get(&key) {
            return &mut self.accumulators[existing_idx];
        }
        let new_idx = self.accumulators.len();
        self.accumulators
            .push(ResidueAtomAccumulator::new_with_origin(
                key.seq_origin,
                key.res_seq,
                key.ins_code,
                residue,
            ));
        self.index_by_key.insert(key, new_idx);
        &mut self.accumulators[new_idx]
    }

    /// Returns `true` iff `record_atom_with_alt_occ_res` will actually consume `b_factor` for `(hdr, slot)`.
    #[inline]
    pub(super) fn needs_b_factor(&self, hdr: ResidueAtomHeader, slot: BackboneAtomSlot) -> bool {
        if slot != BackboneAtomSlot::Ca {
            return false;
        }
        if let Some(last) = self.accumulators.last()
            && last.key() == hdr.key
        {
            return last.will_accept_backbone_slot(hdr.alt_loc, hdr.occ_q, slot);
        }
        if let Some(&idx) = self.index_by_key.get(&hdr.key) {
            return self.accumulators[idx].will_accept_backbone_slot(hdr.alt_loc, hdr.occ_q, slot);
        }
        true
    }

    #[inline]
    pub(super) fn push_atom(
        &mut self,
        hdr: ResidueAtomHeader,
        slot: BackboneAtomSlot,
        xyz: [f32; 3],
        b_factor: f32,
    ) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_atom_with_alt_occ_res(
                hdr.alt_loc,
                hdr.occ_q,
                Some(hdr.residue),
                slot,
                xyz,
                b_factor,
            );
    }

    #[inline]
    pub(super) fn push_chi_atom(
        &mut self,
        hdr: ResidueAtomHeader,
        slot: ChiAtomSlot,
        xyz: [f32; 3],
    ) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_chi_atom_with_alt_occ_res(hdr.alt_loc, hdr.occ_q, Some(hdr.residue), slot, xyz);
    }

    #[inline]
    pub(super) fn push_sidechain_atom_with_sulfur(
        &mut self,
        hdr: ResidueAtomHeader,
        xyz: [f32; 3],
        is_sulfur: bool,
    ) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_sidechain_atom_with_alt_occ_res(
                hdr.alt_loc,
                hdr.occ_q,
                Some(hdr.residue),
                xyz,
                is_sulfur,
            );
    }

    pub(super) fn finalize_model(
        self,
        global_plddt_override: Option<f32>,
        ref_mapping: &ChainRefSequenceMapping,
        hetatm_atoms: &[HetatmHeavyAtom],
    ) -> Option<FinalizedChainModel> {
        let valid_indices: Vec<usize> = self
            .accumulators
            .iter()
            .enumerate()
            .filter_map(|(idx, acc)| acc.has_mandatory_triad().then_some(idx))
            .collect();
        if valid_indices.len() < 2 {
            return None;
        }

        let mut residues = Vec::with_capacity(valid_indices.len());
        let mut atoms = Vec::with_capacity(valid_indices.len());
        let mut chi_radians_per_res = Vec::with_capacity(valid_indices.len());
        let mut raw_b_factors = Vec::with_capacity(valid_indices.len());

        for (pos, &idx) in valid_indices.iter().enumerate() {
            let acc = &self.accumulators[idx];
            let next_n = valid_indices.get(pos + 1).and_then(|&next_idx| {
                let cand_n = self.accumulators[next_idx].coords[BackboneAtomSlot::N as usize];
                let curr_c = acc.coords[BackboneAtomSlot::C as usize];
                (dist_sq(curr_c, cand_n) <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX).then_some(cand_n)
            });
            let (bb_atoms, ca_b) = acc.finalize(next_n)?;
            let chi_rads = acc.finalize_chi_radians(&bb_atoms);
            residues.push(acc.residue);
            atoms.push(bb_atoms);
            chi_radians_per_res.push(chi_rads);
            raw_b_factors.push(ca_b);
        }

        let gap_runs = extract_polymer_gap_runs(&self.accumulators, &valid_indices, &atoms);

        let (bound_cofactors, cofactor_contact_positions) = if self.model_num == 1 {
            compute_chain_cofactor_contacts(
                &self.accumulators,
                &valid_indices,
                &atoms,
                hetatm_atoms,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let first_acc = &self.accumulators[valid_indices[0]];
        let first_res_seq = first_acc.res_seq;
        let seq_origin = first_acc.seq_origin;
        let (span_start_1based, has_explicit_db_align) =
            ref_mapping.resolve_span_start_1based(first_res_seq, seq_origin);
        let ref_segments = if self.model_num == 1 {
            project_chimeric_ref_segments(
                &self.accumulators,
                &valid_indices,
                &gap_runs,
                ref_mapping,
            )
        } else {
            Vec::new()
        };

        Some(FinalizedChainModel {
            chain_label: self.chain_label,
            sifts_accession: self.sifts_accession,
            label_asym_ids: self.label_asym_ids,
            entity_id: self.entity_id,
            model: ParsedConformationModel {
                model_num: self.model_num,
                residues,
                atoms,
                chi_radians_per_res,
                raw_b_factors,
                global_plddt_override,
                span_start_1based,
                first_modeled_polymer_seq: Some(first_res_seq),
                seq_origin,
                has_explicit_db_align,
                gap_runs,
            },
            bound_cofactors,
            cofactor_contact_positions,
            ref_segments,
        })
    }
}

#[inline]
pub(super) fn resolve_or_create_builder_idx(
    builders: &mut Vec<ChainModelBuilder>,
    chain_bytes: &[u8],
    model_num: u16,
) -> usize {
    let len = builders.len();
    if len > 0 {
        let last_b = &builders[len - 1];
        if last_b.chain_label.as_bytes() == chain_bytes && last_b.model_num == model_num {
            return len - 1;
        }
        if let Some(pos) = builders
            .iter()
            .position(|b| b.chain_label.as_bytes() == chain_bytes && b.model_num == model_num)
        {
            return pos;
        }
    }
    let chain_label = std::str::from_utf8(chain_bytes).unwrap_or("A").to_owned();
    builders.push(ChainModelBuilder {
        chain_label,
        model_num,
        sifts_accession: String::new(),
        label_asym_ids: Vec::new(),
        entity_id: String::new(),
        accumulators: Vec::with_capacity(256),
        index_by_key: HashMap::with_capacity(256),
    });
    builders.len() - 1
}

struct ChainModelsAccum {
    chain_label: String,
    sifts_accession: String,
    label_asym_ids: Vec<String>,
    entity_id: String,
    models: Vec<ParsedConformationModel>,
    bound_cofactors: Vec<CofactorCode>,
    cofactor_contact_positions: Vec<u16>,
    ref_segments: Vec<RawRefSeqSegment>,
}

fn finalize_parsed_structure_chain(
    entry: ChainModelsAccum,
    assembly1: super::assembly::ParsedChainAssembly1Info,
    meta: &ExtractedStructureMeta,
    file_name_hint: Option<&str>,
    num_chains: usize,
) -> ParsedStructureChain {
    let chain_meta_owned = meta.resolve_for_chain(&entry.chain_label, &entry.sifts_accession);
    let chain_meta = chain_meta_owned.as_ref().unwrap_or(meta);
    let description = chain_meta.format_description();
    let primary_seg_acc = entry
        .ref_segments
        .iter()
        .find(|s| s.is_primary_accession())
        .map(RawRefSeqSegment::ref_accession_str)
        .filter(|s| !s.is_empty());
    let effective_db_acc = primary_seg_acc.unwrap_or(&chain_meta.db_accession);
    let (primary_accession, secondary_entry_code, fragment_id, source) = chain_meta
        .resolve_identifiers(
            file_name_hint,
            &entry.chain_label,
            num_chains,
            Some(effective_db_acc),
        );
    let (seqres_full_len, seqres_n_lead) = derive_chain_seqres_metrics(
        &entry.models[0],
        chain_meta.full_chain_len,
        meta.seqres_residues_for_chain(&entry.chain_label),
    );
    ParsedStructureChain {
        primary_accession,
        secondary_entry_code,
        fragment_id,
        chain_label: entry.chain_label,
        description,
        tax_id: chain_meta.tax_id,
        source,
        resolution: chain_meta.resolution,
        models: entry.models,
        bound_cofactors: entry.bound_cofactors,
        cofactor_contact_positions: entry.cofactor_contact_positions,
        full_chain_len: chain_meta.full_chain_len,
        seqres_full_len,
        seqres_n_lead,
        assembly1,
        ref_segments: entry.ref_segments,
    }
}

pub(super) fn group_builders_into_chains(
    builders: Vec<ChainModelBuilder>,
    meta: &ExtractedStructureMeta,
    file_name_hint: Option<&str>,
    hetatm_atoms: &[HetatmHeavyAtom],
) -> Vec<ParsedStructureChain> {
    let validated_hetatm = filter_validated_hetatm_atoms(&builders, hetatm_atoms);
    let mut models_by_chain: Vec<ChainModelsAccum> = Vec::new();
    for builder in builders {
        let chain_ref_mapping = meta.resolve_chain_ref_mapping(&builder.chain_label);
        let Some(fin) =
            builder.finalize_model(meta.global_plddt, &chain_ref_mapping, &validated_hetatm)
        else {
            continue;
        };
        if let Some(entry) = models_by_chain
            .iter_mut()
            .find(|e| e.chain_label == fin.chain_label)
        {
            if entry.sifts_accession.is_empty() && !fin.sifts_accession.is_empty() {
                entry.sifts_accession = fin.sifts_accession;
            }
            if entry.entity_id.is_empty() && !fin.entity_id.is_empty() {
                entry.entity_id = fin.entity_id;
            }
            for la in fin.label_asym_ids {
                if !entry.label_asym_ids.iter().any(|existing| existing == &la) {
                    entry.label_asym_ids.push(la);
                }
            }
            // Only attach MODEL 2..M if residue count and sequence match MODEL 1
            if entry.models[0].residues == fin.model.residues {
                entry.models.push(fin.model);
            }
        } else {
            models_by_chain.push(ChainModelsAccum {
                chain_label: fin.chain_label,
                sifts_accession: fin.sifts_accession,
                label_asym_ids: fin.label_asym_ids,
                entity_id: fin.entity_id,
                models: vec![fin.model],
                bound_cofactors: fin.bound_cofactors,
                cofactor_contact_positions: fin.cofactor_contact_positions,
                ref_segments: fin.ref_segments,
            });
        }
    }

    let (oper_list, gen_rules) = meta.finalize_assembly_tables();
    let snapshots: Vec<ChainAssemblyInputSnapshot<'_>> = models_by_chain
        .iter()
        .map(|entry| {
            let entity_id = if entry.entity_id.is_empty() {
                meta.entity_id_for_strand(&entry.chain_label)
            } else {
                Some(entry.entity_id.clone())
            };
            ChainAssemblyInputSnapshot {
                chain_label: &entry.chain_label,
                entity_id,
                label_asym_ids: entry.label_asym_ids.clone(),
                residues: &entry.models[0].residues,
            }
        })
        .collect();
    let assembly_infos = resolve_entry_assembly1_info(&snapshots, &oper_list, &gen_rules);

    let num_chains = models_by_chain.len();
    models_by_chain
        .into_iter()
        .zip(assembly_infos)
        .map(|(entry, assembly1)| {
            finalize_parsed_structure_chain(entry, assembly1, meta, file_name_hint, num_chains)
        })
        .collect()
}
