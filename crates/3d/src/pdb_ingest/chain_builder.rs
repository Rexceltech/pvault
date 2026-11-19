//! Per-Chain/Model Accumulation, Metal/Cofactor Contact Detection, Gap Extraction &
//! `MODEL 1..M` Chain Grouping (`pvault_3d::pdb_ingest::chain_builder`).

use super::accumulator::{
    BackboneAtomSlot, ChiAtomSlot, HetatmHeavyAtom, ResidueAccumulatorKey, ResidueAtomAccumulator,
    ResidueAtomHeader, SeqIdOrigin,
};
use super::assembly::{ChainAssemblyInputSnapshot, resolve_entry_assembly1_info};
use super::entity_meta::{ChainRefAlignment, ExtractedStructureMeta};
use super::{ParsedConformationModel, ParsedStructureChain};
use crate::math::dist_sq;
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, PolymerGapRun};
use pvault_core::types::{
    COFACTOR_CONTACT_DIST_SQ_ANGSTROM, CofactorCode, MAX_COFACTORS_PER_CHAIN, Residue,
};
use std::collections::HashMap;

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

    // Compute chain 3D bounding box expanded by 4.5 Å + 3.0 Å sidechain reach (= 7.5 Å around CA).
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
    let margin = 8.5_f32;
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
            // Fast 9.5 Å CA coarse rejection before testing up to 9 residue heavy atoms
            if dist_sq(bb.ca, het.xyz) > 90.25_f32 {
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
            let zero_skipping_author_tag = curr.seq_origin == SeqIdOrigin::AuthorResSeq
                && prev.res_seq == -1
                && curr.res_seq == 1
                && !physical_break;
            if raw_delta > 1 && !zero_skipping_author_tag {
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

    /// Returns `true` iff `record_atom_with_alt` will actually consume `b_factor` for `(hdr, slot)`.
    #[inline]
    pub(super) fn needs_b_factor(&self, hdr: ResidueAtomHeader, slot: BackboneAtomSlot) -> bool {
        if slot != BackboneAtomSlot::Ca {
            return false;
        }
        if let Some(last) = self.accumulators.last()
            && last.key() == hdr.key
        {
            return last.will_accept_backbone_slot(hdr.alt_loc, slot);
        }
        if let Some(&idx) = self.index_by_key.get(&hdr.key) {
            return self.accumulators[idx].will_accept_backbone_slot(hdr.alt_loc, slot);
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
            .record_atom_with_alt(hdr.alt_loc, slot, xyz, b_factor);
    }

    #[inline]
    pub(super) fn push_chi_atom(
        &mut self,
        hdr: ResidueAtomHeader,
        slot: ChiAtomSlot,
        xyz: [f32; 3],
    ) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_chi_atom_with_alt(hdr.alt_loc, slot, xyz);
    }

    #[inline]
    pub(super) fn push_sidechain_atom(&mut self, hdr: ResidueAtomHeader, xyz: [f32; 3]) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_sidechain_atom_with_alt(hdr.alt_loc, xyz);
    }

    pub(super) fn finalize_model(
        self,
        global_plddt_override: Option<f32>,
        ref_align: ChainRefAlignment,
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
            ref_align.resolve_span_start_1based(first_res_seq, seq_origin);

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

pub(super) fn group_builders_into_chains(
    builders: Vec<ChainModelBuilder>,
    meta: &ExtractedStructureMeta,
    file_name_hint: Option<&str>,
    hetatm_atoms: &[HetatmHeavyAtom],
) -> Vec<ParsedStructureChain> {
    struct ChainModelsAccum {
        chain_label: String,
        sifts_accession: String,
        label_asym_ids: Vec<String>,
        entity_id: String,
        models: Vec<ParsedConformationModel>,
        bound_cofactors: Vec<CofactorCode>,
        cofactor_contact_positions: Vec<u16>,
    }

    let mut models_by_chain: Vec<ChainModelsAccum> = Vec::new();
    for builder in builders {
        let chain_ref_align = meta.resolve_chain_ref_align(&builder.chain_label);
        let Some(fin) = builder.finalize_model(meta.global_plddt, chain_ref_align, hetatm_atoms)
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
    let mut out = Vec::with_capacity(num_chains);
    for (entry, assembly1) in models_by_chain.into_iter().zip(assembly_infos) {
        let chain_meta_owned = meta.resolve_for_chain(&entry.chain_label, &entry.sifts_accession);
        let chain_meta = chain_meta_owned.as_ref().unwrap_or(meta);
        let description = chain_meta.format_description();
        let (primary_accession, secondary_entry_code, fragment_id, source) = chain_meta
            .resolve_identifiers(
                file_name_hint,
                &entry.chain_label,
                num_chains,
                Some(&chain_meta.db_accession),
            );
        out.push(ParsedStructureChain {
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
            assembly1,
        });
    }
    out
}
