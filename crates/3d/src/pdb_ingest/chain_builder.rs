//! Per-Chain/Model Accumulation, Metal/Cofactor Contact Detection, Gap Extraction &
//! `MODEL 1..M` Chain Grouping (`pvault_3d::pdb_ingest::chain_builder`).

use super::accumulator::{
    BackboneAtomSlot, ChiAtomSlot, HetatmHeavyAtom, ResidueAccumulatorKey, ResidueAtomAccumulator,
    ResidueAtomHeader, SeqIdOrigin, SidechainDonorFlags,
};
use super::assembly::{ChainAssemblyInputSnapshot, resolve_entry_assembly1_info};
use super::entity_meta::{
    ChainRefSequenceMapping, ExtractedStructureMeta, ParsedUniprotRefSegment,
    RawDisulfideBondRecord, RawDisulfidePartnerRef,
};
use super::{ParsedConformationModel, ParsedStructureChain};
use crate::math::dist_sq;
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, PolymerGapRun};
use pvault_core::types::{
    COFACTOR_CONTACT_DIST_SQ_ANGSTROM, CofactorCode, LIGAND_FLAG_COORD_VALENCE_VERIFIED,
    LIGAND_FLAG_COVALENT_LINK, LIGAND_FLAG_HAS_BACKBONE_DONOR, LIGAND_FLAG_INTERCHAIN_BRIDGE,
    LIGAND_MIN_DIST_UNKNOWN, LigandSiteRankKey, MAX_COFACTORS_PER_CHAIN,
    MAX_REF_SEGMENTS_PER_CHAIN, P3dLigandContactInput, RawDisulfidePair, RawLigandChemistryDesc,
    RawRefSeqSegment, Residue, elect_primary_ref_accession_flags, polymer_sep_slice,
    validate_chain_ref_segments_bijection,
};
use std::collections::{HashMap, HashSet};

/// Squared heavy-atom coordination sphere cutoff (`2.8 Å * 2.8 Å = 7.84 Å²`, Harding 2004/2006)
/// for entry-wide Model-1 metal ion valence validation (`INV-COFACTOR-VALENCE-28A`) and
/// `PV3DCOF2` non-porphyrin metal/Fe-S first-shell donor counting (`INV-COF2-CHEM-SHELL-5`).
const METAL_COORD_DIST_SQ_ANGSTROM: f32 = 7.84_f32;
/// Squared heavy-atom axial metal-center coordination cutoff (`2.70 Å * 2.70 Å = 7.29 Å²`,
/// Bowman & Bren 2008; Poulos 2014; Harding 2004) for porphyrin/tetrapyrrole/corrin/chlorophyll
/// and metal-bearing organic cofactors (`INV-COF2-DIRECT-METAL-1`).
const PORPHYRIN_DIRECT_METAL_DIST_SQ_ANGSTROM: f32 = 2.70_f32 * 2.70_f32;
/// Squared heavy-atom donor shell cutoff (`4.0 Å * 4.0 Å = 16.0 Å²`) for porphyrins (`HEM`/`HEC`)
/// and organic cofactors/ligands (`INV-COF2-CHEM-SHELL-5`).
const ORGANIC_DONOR_DIST_SQ_ANGSTROM: f32 = 16.0_f32;
/// Squared heavy-atom covalent linkage cutoff (`2.0 Å * 2.0 Å = 4.0 Å²`), gated strictly to
/// `!code.is_non_porphyrin_metal_or_cluster()` (`INV-COF2-CHEM-SHELL-5`).
const COVALENT_LINK_DIST_SQ_ANGSTROM: f32 = 4.0_f32;
/// Coarse CA-to-metal prefilter radius squared (`13.5 Å * 13.5 Å = 182.25 Å²`, `INV-S1B-6`,
/// `INV-PDB-MODIFIED-DONOR-1`) strictly bounding both canonical Engh & Huber (1991) sidechain reach
/// (`Arg NH2 7.31 Å`) and extended modified-residue sidechains (`KCX` `~8.5 Å`, `PTR` `~9.1 Å`,
/// `LLP` `~10.0 Å`) + `2.80 Å` coordination cutoff (`12.80 Å < 13.5 Å`).
const METAL_COORD_CA_COARSE_SQ: f32 = 13.5_f32 * 13.5_f32;
/// Chain $C_\alpha$ AABB padding (`15.0 Å`, `INV-S1B-6`, `INV-PDB-MODIFIED-DONOR-1`) strictly
/// bounding extended modified-residue reach (`10.0 Å`) + `4.50 Å` cofactor contact cutoff
/// (`14.50 Å < 15.0 Å`).
const COFACTOR_AABB_MARGIN_A: f32 = 15.0_f32;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct LigandInstanceKey {
    code: CofactorCode,
    instance_key: u64,
}

struct InstanceChainEval {
    key: LigandInstanceKey,
    chemistry: RawLigandChemistryDesc,
    contact_positions: Vec<u16>,
    direct_metal_contact_positions: Vec<u16>,
}

#[derive(Copy, Clone, Debug, Default)]
struct ResidueContactFlags(u8);

impl ResidueContactFlags {
    const CONTACT_45A: u8 = 1 << 0;
    const DIRECT_METAL: u8 = 1 << 1;
    const BACKBONE_DONOR: u8 = 1 << 2;
    const SIDECHAIN_DONOR: u8 = 1 << 3;
    const MODIFIED_ACIDIC_DONOR: u8 = 1 << 4;
    const MODIFIED_SELENOLATE_DONOR: u8 = 1 << 5;

    #[inline]
    fn set(&mut self, flag: u8) {
        self.0 |= flag;
    }

    #[inline]
    const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }
}

struct ResidueInstanceMetrics {
    min_dist_sq: f32,
    donor_atoms_hit: u8,
    flags: ResidueContactFlags,
}

#[derive(Default)]
struct ChainDisulfideLookup {
    chain_label: String,
    label_asym_ids: Vec<String>,
    by_label_seq: HashMap<i32, (u16, Residue)>,
    by_auth_seq: HashMap<(i32, u8), (u16, Residue)>,
}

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
    raw_ligand_evals: Vec<InstanceChainEval>,
    pub(super) ref_segments: Vec<RawRefSeqSegment>,
    disulfide_lookup: Option<ChainDisulfideLookup>,
}

#[inline]
fn is_valence_gated_metal_ion(code: CofactorCode) -> bool {
    code.is_monoatomic_biological_metal()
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
        .filter(|h| h.donor_kind.is_organic_nos_donor())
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

#[inline]
fn min_dist_sq_to_instance(pt: [f32; 3], inst_atoms: &[HetatmHeavyAtom]) -> f32 {
    let mut best = f32::INFINITY;
    for het in inst_atoms {
        let d2 = dist_sq(pt, het.xyz);
        if d2 < best {
            best = d2;
        }
    }
    best
}

#[inline]
fn min_dist_sq_to_metal_centers(pt: [f32; 3], inst_atoms: &[HetatmHeavyAtom]) -> f32 {
    let mut best = f32::INFINITY;
    for het in inst_atoms {
        if het.donor_kind.is_metal_center() {
            let d2 = dist_sq(pt, het.xyz);
            if d2 < best {
                best = d2;
            }
        }
    }
    best
}

struct ResidueInstanceEvalAcc {
    min_d2: f32,
    donor_atoms_hit: u8,
    flags: ResidueContactFlags,
}

#[inline]
fn eval_backbone_donor_atom(
    xyz: [f32; 3],
    inst_atoms: &[HetatmHeavyAtom],
    shell_dist_sq: f32,
    direct_metal_dist_sq: f32,
    has_metal_center: bool,
    out: &mut ResidueInstanceEvalAcc,
) {
    let d2 = min_dist_sq_to_instance(xyz, inst_atoms);
    if d2 < out.min_d2 {
        out.min_d2 = d2;
    }
    if d2 <= shell_dist_sq {
        out.donor_atoms_hit = out.donor_atoms_hit.saturating_add(1);
        out.flags.set(ResidueContactFlags::BACKBONE_DONOR);
    }
    if has_metal_center
        && !out.flags.has(ResidueContactFlags::DIRECT_METAL)
        && d2 <= direct_metal_dist_sq
        && min_dist_sq_to_metal_centers(xyz, inst_atoms) <= direct_metal_dist_sq
    {
        out.flags.set(ResidueContactFlags::DIRECT_METAL);
    }
}

#[inline]
fn eval_sidechain_donors_against_instance(
    acc: &ResidueAtomAccumulator,
    inst_atoms: &[HetatmHeavyAtom],
    code: CofactorCode,
    shell_dist_sq: f32,
    direct_metal_dist_sq: f32,
    has_metal_center: bool,
    out: &mut ResidueInstanceEvalAcc,
) {
    let is_porphyrin_cys = code.is_porphyrin_heme() && acc.residue == Residue::C;
    let is_monoatomic_metal = code.is_monoatomic_biological_metal();

    for (k, &sc_xyz) in acc.sidechain_coords[..usize::from(acc.sidechain_count)]
        .iter()
        .enumerate()
    {
        let sc_d2 = min_dist_sq_to_instance(sc_xyz, inst_atoms);
        if sc_d2 < out.min_d2 {
            out.min_d2 = sc_d2;
        }
        if sc_d2 <= shell_dist_sq {
            out.donor_atoms_hit = out.donor_atoms_hit.saturating_add(1);
            out.flags.set(ResidueContactFlags::SIDECHAIN_DONOR);
        }
        let bit_k = 1u8 << k;
        let hit_direct_metal_atom = has_metal_center
            && sc_d2 <= direct_metal_dist_sq
            && min_dist_sq_to_metal_centers(sc_xyz, inst_atoms) <= direct_metal_dist_sq;
        if hit_direct_metal_atom {
            out.flags.set(ResidueContactFlags::DIRECT_METAL);
            if acc.residue == Residue::U && (acc.sidechain_is_sulfur_mask & bit_k) != 0 {
                out.flags
                    .set(ResidueContactFlags::MODIFIED_SELENOLATE_DONOR);
            }
        }
        if is_monoatomic_metal
            && sc_d2 <= direct_metal_dist_sq
            && (acc.sidechain_is_acidic_mask & bit_k) != 0
        {
            out.flags.set(ResidueContactFlags::MODIFIED_ACIDIC_DONOR);
        }
        // Covalent heme-c (`HEC`) `CXXCH` thioether Cys SG–vinyl (`<= 2.00 Å`, strictly below
        // non-bonded vdW contact `~3.50 Å`, `INV-COF2-DIRECT-METAL-1`).
        if is_porphyrin_cys
            && !out.flags.has(ResidueContactFlags::DIRECT_METAL)
            && (acc.sidechain_is_sulfur_mask & bit_k) != 0
            && sc_d2 <= COVALENT_LINK_DIST_SQ_ANGSTROM
        {
            out.flags.set(ResidueContactFlags::DIRECT_METAL);
        }
    }
}

/// Evaluates a single residue's **modeled-only** heavy atoms (`N`, `CA`, `C`, modeled `O`,
/// modeled `CB`, and coordinating sidechain `N/O/S`) against one contiguous ligand instance
/// (`INV-COF2-CHEM-SHELL-5`, `INV-COF2-DIRECT-METAL-1`). Each distinct protein heavy donor atom
/// is counted at most once.
fn eval_residue_against_instance(
    acc: &ResidueAtomAccumulator,
    inst_atoms: &[HetatmHeavyAtom],
    code: CofactorCode,
    shell_dist_sq: f32,
    direct_metal_dist_sq: f32,
    has_metal_center: bool,
) -> ResidueInstanceMetrics {
    let mut out = ResidueInstanceEvalAcc {
        min_d2: f32::INFINITY,
        donor_atoms_hit: 0,
        flags: ResidueContactFlags::default(),
    };

    eval_backbone_donor_atom(
        acc.coords[BackboneAtomSlot::N as usize],
        inst_atoms,
        shell_dist_sq,
        direct_metal_dist_sq,
        has_metal_center,
        &mut out,
    );
    out.min_d2 = out.min_d2.min(min_dist_sq_to_instance(
        acc.coords[BackboneAtomSlot::Ca as usize],
        inst_atoms,
    ));
    out.min_d2 = out.min_d2.min(min_dist_sq_to_instance(
        acc.coords[BackboneAtomSlot::C as usize],
        inst_atoms,
    ));
    if (acc.present_mask & BackboneAtomSlot::O.bit()) != 0 {
        eval_backbone_donor_atom(
            acc.coords[BackboneAtomSlot::O as usize],
            inst_atoms,
            shell_dist_sq,
            direct_metal_dist_sq,
            has_metal_center,
            &mut out,
        );
    }
    if (acc.present_mask & BackboneAtomSlot::Cb.bit()) != 0 {
        out.min_d2 = out.min_d2.min(min_dist_sq_to_instance(
            acc.coords[BackboneAtomSlot::Cb as usize],
            inst_atoms,
        ));
    }

    eval_sidechain_donors_against_instance(
        acc,
        inst_atoms,
        code,
        shell_dist_sq,
        direct_metal_dist_sq,
        has_metal_center,
        &mut out,
    );

    if out.min_d2 <= COFACTOR_CONTACT_DIST_SQ_ANGSTROM {
        out.flags.set(ResidueContactFlags::CONTACT_45A);
    }
    ResidueInstanceMetrics {
        min_dist_sq: out.min_d2,
        donor_atoms_hit: out.donor_atoms_hit,
        flags: out.flags,
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "finite sqrt(min_dist_sq) * 10.0 is clamped onto [0.0, 254.0] before u8 cast"
)]
fn quantize_min_dist_tenth_a(min_dist_sq: f32) -> u8 {
    if min_dist_sq.is_finite() && min_dist_sq >= 0.0 {
        (min_dist_sq.sqrt() * 10.0).round().clamp(0.0, 254.0) as u8
    } else {
        LIGAND_MIN_DIST_UNKNOWN
    }
}

fn compute_hetatm_aabb(inst_atoms: &[HetatmHeavyAtom]) -> ([f32; 3], [f32; 3]) {
    let mut inst_min = [f32::INFINITY; 3];
    let mut inst_max = [f32::NEG_INFINITY; 3];
    for het in inst_atoms {
        for k in 0..3 {
            inst_min[k] = inst_min[k].min(het.xyz[k]);
            inst_max[k] = inst_max[k].max(het.xyz[k]);
        }
    }
    (inst_min, inst_max)
}

fn build_ligand_chemistry_flags(
    is_metal_or_cluster: bool,
    has_backbone_donor: bool,
    donor_atom_count: u8,
    cys_donors: u8,
    his_asp_glu_donors: u8,
    min_dist_sq: f32,
) -> u16 {
    let mut flags = 0u16;
    if has_backbone_donor {
        flags |= LIGAND_FLAG_HAS_BACKBONE_DONOR;
    }
    if is_metal_or_cluster
        && donor_atom_count >= 3
        && cys_donors.saturating_add(his_asp_glu_donors) >= 2
    {
        flags |= LIGAND_FLAG_COORD_VALENCE_VERIFIED;
    }
    if !is_metal_or_cluster && min_dist_sq <= COVALENT_LINK_DIST_SQ_ANGSTROM {
        flags |= LIGAND_FLAG_COVALENT_LINK;
    }
    flags
}

fn evaluate_single_ligand_instance(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    atoms: &[BackboneResidueAtoms],
    inst_atoms: &[HetatmHeavyAtom],
) -> Option<InstanceChainEval> {
    let first = inst_atoms.first()?;
    let code = first.code;
    let (inst_min, inst_max) = compute_hetatm_aabb(inst_atoms);
    let margin = COFACTOR_AABB_MARGIN_A;
    let is_metal_or_cluster = code.is_non_porphyrin_metal_or_cluster();
    let shell_dist_sq = if is_metal_or_cluster {
        METAL_COORD_DIST_SQ_ANGSTROM
    } else {
        ORGANIC_DONOR_DIST_SQ_ANGSTROM
    };
    let direct_metal_dist_sq = if is_metal_or_cluster {
        METAL_COORD_DIST_SQ_ANGSTROM
    } else {
        PORPHYRIN_DIRECT_METAL_DIST_SQ_ANGSTROM
    };
    let has_metal_center = inst_atoms.iter().any(|h| h.donor_kind.is_metal_center());

    let mut contact_positions: Vec<u16> = Vec::new();
    let mut direct_metal_contact_positions: Vec<u16> = Vec::new();
    let mut donor_atom_count = 0u8;
    let mut cys_donors = 0u8;
    let mut his_asp_glu_donors = 0u8;
    let mut has_backbone_donor = false;
    let mut min_dist_sq = f32::INFINITY;

    for (pos, (&acc_idx, bb)) in valid_indices.iter().zip(atoms.iter()).enumerate() {
        let Ok(pos_u16) = u16::try_from(pos) else {
            break;
        };
        if bb.ca[0] < inst_min[0] - margin
            || bb.ca[0] > inst_max[0] + margin
            || bb.ca[1] < inst_min[1] - margin
            || bb.ca[1] > inst_max[1] + margin
            || bb.ca[2] < inst_min[2] - margin
            || bb.ca[2] > inst_max[2] + margin
        {
            continue;
        }
        let acc = &accumulators[acc_idx];
        let m = eval_residue_against_instance(
            acc,
            inst_atoms,
            code,
            shell_dist_sq,
            direct_metal_dist_sq,
            has_metal_center,
        );
        if !m.flags.has(ResidueContactFlags::CONTACT_45A) {
            continue;
        }
        contact_positions.push(pos_u16);
        if m.flags.has(ResidueContactFlags::DIRECT_METAL) {
            direct_metal_contact_positions.push(pos_u16);
        }
        min_dist_sq = min_dist_sq.min(m.min_dist_sq);
        donor_atom_count = donor_atom_count.saturating_add(m.donor_atoms_hit);
        has_backbone_donor |= m.flags.has(ResidueContactFlags::BACKBONE_DONOR);
        // Strict mutually exclusive per-residue donor attribution (`INV-PDB-MODIFIED-DONOR-1`):
        // (1) Cys or direct-metal selenocysteine (`SEC`/`Residue::U`) -> `cys_donors`,
        // (2) canonical `{H, D, E}` (including `CGU`/`IAS`/`PCA` once) -> `his_asp_glu_donors`,
        // (3) monoatomic-metal acidic oxygen PTM on `{K, S, T, Y}` (`KCX`, `SEP`, `TPO`, `PTR`)
        //     -> `his_asp_glu_donors` (1-to-1 bijection with `holo_propagate` pigeonhole gate).
        if (m.flags.has(ResidueContactFlags::SIDECHAIN_DONOR) && acc.residue == Residue::C)
            || (acc.residue == Residue::U
                && m.flags.has(ResidueContactFlags::MODIFIED_SELENOLATE_DONOR))
        {
            cys_donors = cys_donors.saturating_add(1);
        } else if (m.flags.has(ResidueContactFlags::SIDECHAIN_DONOR)
            && matches!(acc.residue, Residue::H | Residue::D | Residue::E))
            || (matches!(
                acc.residue,
                Residue::K | Residue::S | Residue::T | Residue::Y
            ) && m.flags.has(ResidueContactFlags::MODIFIED_ACIDIC_DONOR))
        {
            his_asp_glu_donors = his_asp_glu_donors.saturating_add(1);
        }
    }

    if contact_positions.is_empty() {
        return None;
    }

    let flags = build_ligand_chemistry_flags(
        is_metal_or_cluster,
        has_backbone_donor,
        donor_atom_count,
        cys_donors,
        his_asp_glu_donors,
        min_dist_sq,
    );

    Some(InstanceChainEval {
        key: LigandInstanceKey {
            code,
            instance_key: first.instance_key,
        },
        chemistry: RawLigandChemistryDesc {
            donor_atom_count,
            cys_donors,
            his_asp_glu_donors,
            min_dist_tenth_a: quantize_min_dist_tenth_a(min_dist_sq),
            flags,
            reserved: 0,
        },
        contact_positions,
        direct_metal_contact_positions,
    })
}

fn compute_chain_raw_ligand_evals(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    atoms: &[BackboneResidueAtoms],
    hetatm_atoms: &[HetatmHeavyAtom],
) -> Vec<InstanceChainEval> {
    if hetatm_atoms.is_empty() || valid_indices.is_empty() {
        return Vec::new();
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
    let mut nearby_het: Vec<HetatmHeavyAtom> = hetatm_atoms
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
        return Vec::new();
    }

    // Group nearby HETATM atoms into contiguous per-instance slices without jagged Vec<Vec<_>>.
    nearby_het.sort_unstable_by_key(|h| (h.code, h.instance_key));
    let mut evals = Vec::new();
    let mut run_start = 0usize;
    while run_start < nearby_het.len() {
        let code = nearby_het[run_start].code;
        let inst_key = nearby_het[run_start].instance_key;
        let mut run_end = run_start + 1;
        while run_end < nearby_het.len()
            && nearby_het[run_end].code == code
            && nearby_het[run_end].instance_key == inst_key
        {
            run_end += 1;
        }
        if let Some(ev) = evaluate_single_ligand_instance(
            accumulators,
            valid_indices,
            atoms,
            &nearby_het[run_start..run_end],
        ) {
            evals.push(ev);
        }
        run_start = run_end;
    }
    evals
}

/// Elects the single highest-valence winning instance for `RawLigandChemistryDesc` and constructs
/// the monotone tier-filtered biological contact union across qualifying instances sharing `code`
/// (`INV-COF2-PERMUTATION-INVARIANCE-4`).
fn aggregate_code_instances(group: &[InstanceChainEval]) -> Option<P3dLigandContactInput> {
    let winner = group.iter().max_by_key(|ev| {
        LigandSiteRankKey::for_entry(
            ev.key.code,
            ev.chemistry,
            ev.contact_positions.len(),
            ev.key.instance_key,
        )
    })?;
    let code = winner.key.code;
    let (mut contact_positions, mut direct_metal_contact_positions) =
        if code.is_non_porphyrin_metal_or_cluster() {
            if winner.chemistry.is_qualifying_biological_metal() {
                let mut merged = Vec::new();
                let mut merged_dm = Vec::new();
                for ev in group {
                    if ev.chemistry.is_qualifying_biological_metal() {
                        merged.extend_from_slice(&ev.contact_positions);
                        merged_dm.extend_from_slice(&ev.direct_metal_contact_positions);
                    }
                }
                (merged, merged_dm)
            } else {
                (
                    winner.contact_positions.clone(),
                    winner.direct_metal_contact_positions.clone(),
                )
            }
        } else if !winner.chemistry.is_interchain_bridge() {
            let mut merged = Vec::new();
            let mut merged_dm = Vec::new();
            for ev in group {
                if !ev.chemistry.is_interchain_bridge() {
                    merged.extend_from_slice(&ev.contact_positions);
                    merged_dm.extend_from_slice(&ev.direct_metal_contact_positions);
                }
            }
            (merged, merged_dm)
        } else {
            (
                winner.contact_positions.clone(),
                winner.direct_metal_contact_positions.clone(),
            )
        };
    contact_positions.sort_unstable();
    contact_positions.dedup();
    direct_metal_contact_positions.sort_unstable();
    direct_metal_contact_positions.dedup();
    Some(P3dLigandContactInput {
        code,
        chemistry: winner.chemistry,
        contact_positions,
        direct_metal_contact_positions,
    })
}

fn finalize_chain_ligand_contacts(
    mut raw_evals: Vec<InstanceChainEval>,
    instance_chain_counts: &HashMap<LigandInstanceKey, u32>,
) -> (Vec<P3dLigandContactInput>, Vec<CofactorCode>, Vec<u16>) {
    if raw_evals.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    for ev in &mut raw_evals {
        if instance_chain_counts.get(&ev.key).copied().unwrap_or(0) >= 2 {
            ev.chemistry.flags |= LIGAND_FLAG_INTERCHAIN_BRIDGE;
        }
    }
    raw_evals.sort_unstable_by_key(|ev| ev.key);

    let mut ligand_contacts: Vec<P3dLigandContactInput> = Vec::new();
    let mut start = 0usize;
    while start < raw_evals.len() {
        let code = raw_evals[start].key.code;
        let mut end = start + 1;
        while end < raw_evals.len() && raw_evals[end].key.code == code {
            end += 1;
        }
        if let Some(agg) = aggregate_code_instances(&raw_evals[start..end]) {
            ligand_contacts.push(agg);
        }
        start = end;
    }

    if ligand_contacts.len() > MAX_COFACTORS_PER_CHAIN {
        ligand_contacts.sort_unstable_by(|a, b| {
            let key = |l: &P3dLigandContactInput| {
                let bio = !l.code.is_non_biological_hetatm();
                let qual = if l.code.is_non_porphyrin_metal_or_cluster() {
                    l.chemistry.is_qualifying_biological_metal()
                } else {
                    !l.chemistry.is_interchain_bridge()
                };
                (
                    core::cmp::Reverse(bio),
                    core::cmp::Reverse(qual),
                    core::cmp::Reverse(l.contact_positions.len()),
                    core::cmp::Reverse(l.chemistry.donor_atom_count),
                    l.code,
                )
            };
            key(a).cmp(&key(b))
        });
        ligand_contacts.truncate(MAX_COFACTORS_PER_CHAIN);
        ligand_contacts.sort_unstable_by_key(|l| l.code);
    }

    let bound_cofactors: Vec<CofactorCode> = ligand_contacts.iter().map(|l| l.code).collect();
    let mut union_positions: Vec<u16> = Vec::new();
    for l in &ligand_contacts {
        union_positions.extend_from_slice(&l.contact_positions);
    }
    union_positions.sort_unstable();
    union_positions.dedup();
    (ligand_contacts, bound_cofactors, union_positions)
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
        hdr: ResidueAtomHeader,
    ) -> &mut ResidueAtomAccumulator {
        let key = hdr.key;
        if self
            .accumulators
            .last()
            .is_some_and(|last| last.key() == key)
        {
            let last_idx = self.accumulators.len() - 1;
            let acc = &mut self.accumulators[last_idx];
            acc.record_auth_seq_coord(hdr.auth_res_seq, hdr.auth_ins_code);
            return acc;
        }
        if let Some(&existing_idx) = self.index_by_key.get(&key) {
            let acc = &mut self.accumulators[existing_idx];
            acc.record_auth_seq_coord(hdr.auth_res_seq, hdr.auth_ins_code);
            return acc;
        }
        let new_idx = self.accumulators.len();
        let mut acc = ResidueAtomAccumulator::new_with_origin(
            key.seq_origin,
            key.res_seq,
            key.ins_code,
            hdr.residue,
        );
        acc.record_auth_seq_coord(hdr.auth_res_seq, hdr.auth_ins_code);
        self.accumulators.push(acc);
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
        self.resolve_or_insert_accumulator_mut(hdr)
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
        self.resolve_or_insert_accumulator_mut(hdr)
            .record_chi_atom_with_alt_occ_res(hdr.alt_loc, hdr.occ_q, Some(hdr.residue), slot, xyz);
    }

    #[inline]
    pub(super) fn push_sidechain_atom_with_flags(
        &mut self,
        hdr: ResidueAtomHeader,
        xyz: [f32; 3],
        donor_flags: SidechainDonorFlags,
    ) {
        self.resolve_or_insert_accumulator_mut(hdr)
            .record_sidechain_atom_with_flags(
                hdr.alt_loc,
                hdr.occ_q,
                Some(hdr.residue),
                xyz,
                donor_flags,
            );
    }

    pub(super) fn finalize_model(
        self,
        global_plddt_override: Option<f32>,
        ref_mapping: &ChainRefSequenceMapping,
        hetatm_atoms: &[HetatmHeavyAtom],
        build_disulfide_lookup: bool,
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

        let raw_ligand_evals = if self.model_num == 1 {
            compute_chain_raw_ligand_evals(&self.accumulators, &valid_indices, &atoms, hetatm_atoms)
        } else {
            Vec::new()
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

        let disulfide_lookup = if self.model_num == 1 && build_disulfide_lookup {
            let mut by_label_seq = HashMap::new();
            let mut by_auth_seq = HashMap::new();
            for (pos, &acc_idx) in valid_indices.iter().enumerate() {
                let Ok(pos_u16) = u16::try_from(pos) else {
                    break;
                };
                let acc = &self.accumulators[acc_idx];
                if acc.seq_origin == SeqIdOrigin::LabelPolySeq {
                    by_label_seq
                        .entry(acc.res_seq)
                        .or_insert((pos_u16, acc.residue));
                }
                if let Some(auth_seq) = acc.auth_res_seq {
                    by_auth_seq
                        .entry((auth_seq, acc.auth_ins_code))
                        .or_insert((pos_u16, acc.residue));
                }
            }
            Some(ChainDisulfideLookup {
                chain_label: self.chain_label.clone(),
                label_asym_ids: self.label_asym_ids.clone(),
                by_label_seq,
                by_auth_seq,
            })
        } else {
            None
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
            raw_ligand_evals,
            ref_segments,
            disulfide_lookup,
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
    raw_ligand_evals: Vec<InstanceChainEval>,
    ref_segments: Vec<RawRefSeqSegment>,
    disulfide_lookup: Option<ChainDisulfideLookup>,
}

#[inline]
fn normalize_disulfide_symmetry(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == "?"
        || trimmed == "1_555"
        || trimmed == "1555"
    {
        "1_555"
    } else {
        trimmed
    }
}

fn resolve_disulfide_partner(
    ptnr: &RawDisulfidePartnerRef,
    lookups: &[Option<&ChainDisulfideLookup>],
) -> Option<(usize, u16)> {
    // 1. Primary mmCIF lookup: (label_asym_id, label_seq_id)
    if !ptnr.label_asym_id.is_empty()
        && let Some(lseq) = ptnr.label_seq_id
    {
        for (c_idx, lu_opt) in lookups.iter().enumerate() {
            let Some(lu) = lu_opt else { continue };
            if lu.label_asym_ids.iter().any(|la| la == &ptnr.label_asym_id)
                && let Some(&(pos, res)) = lu.by_label_seq.get(&lseq)
            {
                return (res == Residue::C).then_some((c_idx, pos));
            }
        }
    }
    // 2. Fallback: (auth_asym_id, auth_seq_id, ins_code) or label_asym_id matching chain_label
    if let Some(aseq) = ptnr.auth_seq_id {
        let target_chain = if ptnr.auth_asym_id.is_empty() {
            ptnr.label_asym_id.as_str()
        } else {
            ptnr.auth_asym_id.as_str()
        };
        if !target_chain.is_empty() {
            for (c_idx, lu_opt) in lookups.iter().enumerate() {
                let Some(lu) = lu_opt else { continue };
                if (lu.chain_label == target_chain
                    || lu.label_asym_ids.iter().any(|la| la == target_chain))
                    && let Some(&(pos, res)) = lu.by_auth_seq.get(&(aseq, ptnr.ins_code))
                {
                    return (res == Residue::C).then_some((c_idx, pos));
                }
            }
        }
    }
    // 3. Final fallback: auth_asym_id with label_seq_id if label_asym_id was omitted
    if !ptnr.auth_asym_id.is_empty()
        && let Some(lseq) = ptnr.label_seq_id
    {
        for (c_idx, lu_opt) in lookups.iter().enumerate() {
            let Some(lu) = lu_opt else { continue };
            if lu.chain_label == ptnr.auth_asym_id
                && let Some(&(pos, res)) = lu.by_label_seq.get(&lseq)
            {
                return (res == Residue::C).then_some((c_idx, pos));
            }
        }
    }
    None
}

fn partners_share_canonical_chain(
    p1: &RawDisulfidePartnerRef,
    p2: &RawDisulfidePartnerRef,
    resolved_lookup: Option<&ChainDisulfideLookup>,
    unresolved: &RawDisulfidePartnerRef,
) -> bool {
    if !p1.label_asym_id.is_empty() && !p2.label_asym_id.is_empty() {
        return p1.label_asym_id == p2.label_asym_id;
    }
    if !p1.auth_asym_id.is_empty() && !p2.auth_asym_id.is_empty() {
        return p1.auth_asym_id == p2.auth_asym_id;
    }
    if let Some(lu) = resolved_lookup {
        if !unresolved.label_asym_id.is_empty() {
            return lu
                .label_asym_ids
                .iter()
                .any(|la| la == &unresolved.label_asym_id)
                || lu.chain_label == unresolved.label_asym_id;
        }
        if !unresolved.auth_asym_id.is_empty() {
            return lu.chain_label == unresolved.auth_asym_id
                || lu
                    .label_asym_ids
                    .iter()
                    .any(|la| la == &unresolved.auth_asym_id);
        }
    }
    false
}

fn resolve_entry_disulfides(
    raw_disulfides: &[RawDisulfideBondRecord],
    models_by_chain: &[ChainModelsAccum],
) -> Vec<(Vec<RawDisulfidePair>, Vec<u16>)> {
    let n_chains = models_by_chain.len();
    let mut per_chain: Vec<(Vec<RawDisulfidePair>, Vec<u16>)> =
        (0..n_chains).map(|_| (Vec::new(), Vec::new())).collect();
    if raw_disulfides.is_empty() || n_chains == 0 {
        return per_chain;
    }
    let lookups: Vec<Option<&ChainDisulfideLookup>> = models_by_chain
        .iter()
        .map(|m| m.disulfide_lookup.as_ref())
        .collect();
    for bond in raw_disulfides {
        let same_sym = normalize_disulfide_symmetry(&bond.ptnr1.symmetry)
            == normalize_disulfide_symmetry(&bond.ptnr2.symmetry);
        let r1 = resolve_disulfide_partner(&bond.ptnr1, &lookups);
        let r2 = resolve_disulfide_partner(&bond.ptnr2, &lookups);
        match (r1, r2) {
            (Some((c1, pos1)), Some((c2, pos2))) => {
                if c1 == c2 && same_sym {
                    if let Some(pair) = RawDisulfidePair::try_new(pos1, pos2) {
                        per_chain[c1].0.push(pair);
                    }
                } else {
                    per_chain[c1].1.push(pos1);
                    per_chain[c2].1.push(pos2);
                }
            }
            (Some((c, pos)), None) => {
                let same_chain = partners_share_canonical_chain(
                    &bond.ptnr1,
                    &bond.ptnr2,
                    lookups[c],
                    &bond.ptnr2,
                );
                if !(same_chain && same_sym) {
                    per_chain[c].1.push(pos);
                }
            }
            (None, Some((c, pos))) => {
                let same_chain = partners_share_canonical_chain(
                    &bond.ptnr1,
                    &bond.ptnr2,
                    lookups[c],
                    &bond.ptnr1,
                );
                if !(same_chain && same_sym) {
                    per_chain[c].1.push(pos);
                }
            }
            (None, None) => {}
        }
    }
    for (intra, inter) in &mut per_chain {
        intra.sort_unstable();
        intra.dedup();
        inter.sort_unstable();
        inter.dedup();
    }
    per_chain
}

fn finalize_parsed_structure_chain(
    entry: ChainModelsAccum,
    assembly1: super::assembly::ParsedChainAssembly1Info,
    (disulfide_pairs, interchain_disulfide_positions): (Vec<RawDisulfidePair>, Vec<u16>),
    instance_chain_counts: &HashMap<LigandInstanceKey, u32>,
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
    let (ligand_contacts, bound_cofactors, cofactor_contact_positions) =
        finalize_chain_ligand_contacts(entry.raw_ligand_evals, instance_chain_counts);
    ParsedStructureChain {
        primary_accession,
        secondary_entry_code,
        fragment_id,
        chain_label: entry.chain_label,
        description,
        tax_id: chain_meta.tax_id,
        source,
        resolution: chain_meta.resolution,
        release_date: meta.effective_release_date(),
        models: entry.models,
        bound_cofactors,
        cofactor_contact_positions,
        ligand_contacts,
        full_chain_len: chain_meta.full_chain_len,
        seqres_full_len,
        seqres_n_lead,
        assembly1,
        ref_segments: entry.ref_segments,
        disulfide_pairs,
        interchain_disulfide_positions,
    }
}

pub(super) fn group_builders_into_chains(
    builders: Vec<ChainModelBuilder>,
    meta: &ExtractedStructureMeta,
    file_name_hint: Option<&str>,
    hetatm_atoms: &[HetatmHeavyAtom],
) -> Vec<ParsedStructureChain> {
    let validated_hetatm = filter_validated_hetatm_atoms(&builders, hetatm_atoms);
    let build_disulfide_lookup = !meta.raw_disulfides.is_empty();
    let mut models_by_chain: Vec<ChainModelsAccum> = Vec::new();
    for builder in builders {
        let chain_ref_mapping = meta.resolve_chain_ref_mapping(&builder.chain_label);
        let Some(fin) = builder.finalize_model(
            meta.global_plddt,
            &chain_ref_mapping,
            &validated_hetatm,
            build_disulfide_lookup,
        ) else {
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
            if entry.raw_ligand_evals.is_empty() && !fin.raw_ligand_evals.is_empty() {
                entry.raw_ligand_evals = fin.raw_ligand_evals;
            }
            if entry.disulfide_lookup.is_none() && fin.disulfide_lookup.is_some() {
                entry.disulfide_lookup = fin.disulfide_lookup;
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
                raw_ligand_evals: fin.raw_ligand_evals,
                ref_segments: fin.ref_segments,
                disulfide_lookup: fin.disulfide_lookup,
            });
        }
    }

    let resolved_disulfides = resolve_entry_disulfides(&meta.raw_disulfides, &models_by_chain);

    let mut instance_chain_counts: HashMap<LigandInstanceKey, u32> = HashMap::new();
    for entry in &models_by_chain {
        for ev in &entry.raw_ligand_evals {
            *instance_chain_counts.entry(ev.key).or_insert(0) += 1;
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
        .zip(resolved_disulfides)
        .map(|((entry, assembly1), disulfides)| {
            finalize_parsed_structure_chain(
                entry,
                assembly1,
                disulfides,
                &instance_chain_counts,
                meta,
                file_name_hint,
                num_chains,
            )
        })
        .collect()
}
