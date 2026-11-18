//! Coordinate Reconstruction, Sequence Threading, and Active Slice Preparation
//! (`pvault_3d::export::reconstruct`).

use super::{
    ExportAtomScope, ExportBFactorMode, ExportSequenceMode, MmcifChainSliceSpec,
    StructureExportSpec,
};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq};
use crate::pdb_residues::residue_to_three_letter;
use crate::sidechain::{
    PlacedHeavyAtom, ca_placed_heavy_atom, reconstruct_residue_heavy_atoms,
    reconstruct_residue_heavy_backbone,
};
use pvault_core::types::Residue;

/// Maximum contiguous peptide $C - N$ bond squared distance (`6.25 Å²` = `2.50 Å`, well above
/// canonical Engh & Huber `1.329 Å` while catching deleted-gap or missing-density breaks).
const MAX_CLOSED_PEPTIDE_C_N_DIST_SQ: f32 = 6.25;

pub(super) struct PreparedExportResidue {
    pub(super) label_seq_id: usize,
    pub(super) auth_seq_id: i32,
    pub(super) comp_id: &'static str,
    pub(super) b_factor: f32,
    pub(super) backbone_n: [f32; 3],
    pub(super) backbone_c: [f32; 3],
    pub(super) atoms: Vec<PlacedHeavyAtom>,
}

pub(super) struct PreparedExportPayload {
    pub(super) poly_seq_entries: Vec<(usize, &'static str)>,
    pub(super) records: Vec<PreparedExportResidue>,
    pub(super) breaks: Vec<UnclosedBackboneBreak>,
}

pub(super) struct UnclosedBackboneBreak {
    pub(super) prev_auth_seq_id: i32,
    pub(super) prev_comp_id: &'static str,
    pub(super) next_auth_seq_id: i32,
    pub(super) next_comp_id: &'static str,
    pub(super) c_n_dist_ang: f32,
}

struct ExportPolymerTable {
    poly_seq_entries: Vec<(usize, &'static str)>,
    per_idx0_active: Vec<Option<(usize, Residue)>>,
}

#[inline]
fn build_export_polymer_table(
    spec: &StructureExportSpec<'_>,
    valid_chi: Option<&AnchoredTorsionFrame>,
    total_residues: usize,
) -> ExportPolymerTable {
    let threaded_target = (spec.sequence_mode == ExportSequenceMode::ThreadedConstruct)
        .then_some(spec.target_aligned_ascii)
        .flatten();

    let mut poly_seq_entries = Vec::with_capacity(total_residues);
    let mut per_idx0_active = Vec::with_capacity(total_residues);
    if let Some(target) = threaded_target {
        for idx0 in 0..total_residues {
            let Some(&t_byte) = target.get(idx0) else {
                // Skip trailing template overhang (`idx0 >= target.len()`) cleanly without native fallback.
                per_idx0_active.push(None);
                continue;
            };
            if matches!(t_byte, b'-' | b'.' | b' ') {
                per_idx0_active.push(None);
                continue;
            }
            let res = Residue::from_ascii(t_byte).unwrap_or(Residue::X);
            let label_num = poly_seq_entries.len() + 1;
            poly_seq_entries.push((label_num, residue_to_three_letter(res)));
            per_idx0_active.push(Some((label_num, res)));
        }
    } else {
        for (idx0, &res) in spec.native_residues.iter().take(total_residues).enumerate() {
            let poly_off = valid_chi.map_or(idx0, |f| f.polymer_offset_0based(idx0));
            let label_num = poly_off.saturating_add(1);
            poly_seq_entries.push((label_num, residue_to_three_letter(res)));
            per_idx0_active.push(Some((label_num, res)));
        }
    }
    ExportPolymerTable {
        poly_seq_entries,
        per_idx0_active,
    }
}

#[inline]
pub(super) fn collect_export_residues(
    spec: &StructureExportSpec<'_>,
    start_1based: usize,
    end_1based: usize,
    total_residues: usize,
) -> PreparedExportPayload {
    let base_auth_seq = i32::from(spec.domain_start_1based.max(1));
    let valid_chi = spec
        .chi_frame
        .filter(|f| f.torsions.len() >= total_residues);
    let poly_table = build_export_polymer_table(spec, valid_chi, total_residues);

    let mut records = Vec::with_capacity(end_1based - start_1based + 1);
    let mut chi_buf = [0.0_f32; 4];

    for (idx0, active_slot) in poly_table
        .per_idx0_active
        .iter()
        .enumerate()
        .take(end_1based)
        .skip(start_1based - 1)
    {
        let Some((label_seq_id, active_res)) = *active_slot else {
            continue;
        };
        let b_factor = resolve_export_bfactor(spec, idx0);
        let col_u16 = u16::try_from(idx0).unwrap_or(u16::MAX);
        let bb = &spec.backbone_atoms[idx0];
        let scoped_atoms: Vec<PlacedHeavyAtom> = match spec.atom_scope {
            ExportAtomScope::CaTrace => vec![ca_placed_heavy_atom(col_u16, bb.ca)],
            ExportAtomScope::HeavyBackbone => {
                reconstruct_residue_heavy_backbone(active_res, col_u16, bb)
                    .atom_slice()
                    .to_vec()
            }
            ExportAtomScope::AllAtom => {
                let native_res = spec.native_residues[idx0];
                let chis_opt = if active_res == native_res {
                    valid_chi.and_then(|frame| {
                        let q_slice = frame.chi_angles(idx0);
                        if q_slice.is_empty() {
                            None
                        } else {
                            let cnt = q_slice.len().min(4);
                            for (dst, q) in chi_buf.iter_mut().zip(q_slice.iter().take(cnt)) {
                                *dst = q.to_radians();
                            }
                            Some(&chi_buf[..cnt])
                        }
                    })
                } else {
                    None
                };
                reconstruct_residue_heavy_atoms(active_res, col_u16, bb, chis_opt)
                    .atom_slice()
                    .to_vec()
            }
        };

        let poly_off = i32::try_from(valid_chi.map_or(idx0, |f| f.polymer_offset_0based(idx0)))
            .unwrap_or(i32::MAX);
        let auth_seq_id = base_auth_seq.saturating_add(poly_off);
        records.push(PreparedExportResidue {
            label_seq_id,
            auth_seq_id,
            comp_id: residue_to_three_letter(active_res),
            b_factor,
            backbone_n: bb.n,
            backbone_c: bb.c,
            atoms: scoped_atoms,
        });
    }

    let breaks = records
        .windows(2)
        .filter_map(|pair| {
            let d2 = dist_sq(pair[0].backbone_c, pair[1].backbone_n);
            (d2 > MAX_CLOSED_PEPTIDE_C_N_DIST_SQ).then(|| UnclosedBackboneBreak {
                prev_auth_seq_id: pair[0].auth_seq_id,
                prev_comp_id: pair[0].comp_id,
                next_auth_seq_id: pair[1].auth_seq_id,
                next_comp_id: pair[1].comp_id,
                c_n_dist_ang: d2.sqrt(),
            })
        })
        .collect();

    PreparedExportPayload {
        poly_seq_entries: poly_table.poly_seq_entries,
        records,
        breaks,
    }
}

#[inline]
fn resolve_export_bfactor(spec: &StructureExportSpec<'_>, idx0: usize) -> f32 {
    match spec.b_factor_mode {
        ExportBFactorMode::ShannonEntropy => spec
            .shannon_entropies
            .and_then(|s| s.get(idx0).copied())
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| v.clamp(0.0, 4.322)),
        ExportBFactorMode::Lddt => {
            let global_unit_scale = spec.global_lddt.is_none_or(|g| g <= 1.0);
            if let Some(raw) = spec
                .per_residue_lddt
                .and_then(|s| s.get(idx0).copied())
                .filter(|v| v.is_finite())
            {
                let scaled = if (0.0..=1.0).contains(&raw) && global_unit_scale {
                    raw * 100.0
                } else {
                    raw
                };
                return scaled.clamp(0.0, 100.0);
            }
            if let Some(g) = spec.global_lddt.filter(|v| v.is_finite()) {
                let scaled = if g <= 1.0 { g * 100.0 } else { g };
                return scaled.clamp(0.0, 100.0);
            }
            100.0
        }
        ExportBFactorMode::PlddtOrBFactor => spec.temp_factors.value_at(idx0),
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ActiveResidueSpan {
    start: usize,
    end: usize,
}

fn normalize_active_mmcif_ranges(
    active_ranges: &[core::ops::Range<usize>],
    full_len: usize,
) -> Vec<ActiveResidueSpan> {
    if full_len == 0 {
        return Vec::new();
    }
    if active_ranges.is_empty() {
        return vec![ActiveResidueSpan {
            start: 0,
            end: full_len,
        }];
    }

    let mut clamped: Vec<ActiveResidueSpan> = active_ranges
        .iter()
        .filter_map(|r| {
            let start = r.start.min(full_len);
            let end = r.end.min(full_len);
            (start < end).then_some(ActiveResidueSpan { start, end })
        })
        .collect();
    clamped.sort_unstable();

    let mut coalesced: Vec<ActiveResidueSpan> = Vec::with_capacity(clamped.len());
    for span in clamped {
        if let Some(last) = coalesced.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
        } else {
            coalesced.push(span);
        }
    }
    coalesced
}

pub(super) struct ReconstructedMmcifSegment {
    pub(super) start_idx0: usize,
    pub(super) atoms: Vec<BackboneResidueAtoms>,
}

pub(super) fn reconstruct_chain_active_segments(
    chain: &MmcifChainSliceSpec<'_>,
) -> anyhow::Result<(Vec<ReconstructedMmcifSegment>, usize)> {
    let full_len = chain.residues.len();
    if full_len == 0 {
        anyhow::bail!(
            "Cannot format mmCIF template chain '{}' with empty residue sequence",
            chain.chain_id
        );
    }
    if full_len != chain.frame.len() {
        anyhow::bail!("Sequence len {full_len} != frame len {}", chain.frame.len());
    }
    let ranges = normalize_active_mmcif_ranges(chain.active_ranges, full_len);
    if ranges.is_empty() {
        anyhow::bail!(
            "Cannot format mmCIF template chain '{}': active_ranges {:?} produced zero modeled residues within 0..{full_len}",
            chain.chain_id,
            chain.active_ranges
        );
    }
    let mut segments = Vec::with_capacity(ranges.len());
    let mut residue_count = 0usize;
    for seg in ranges {
        let start_idx0 = seg.start;
        let atoms = chain
            .frame
            .reconstruct_segment(chain.residues, seg.start..seg.end)?;
        residue_count = residue_count.saturating_add(atoms.len());
        segments.push(ReconstructedMmcifSegment { start_idx0, atoms });
    }
    Ok((segments, residue_count))
}
