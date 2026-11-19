//! `SAP-8Å` Spatial Aggregation Propensity (Chennamsetty et al., 2009), Debye-Hückel Screened
//! Electrostatic Patches, Wave 4 `DOMAK` Domain-Packing Dipole Merging (`RM-116`,
//! `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`), and Quaternary 3D Interface Masking.

use super::dto::{
    CysRedoxState, ELECTROSTATIC_PATCH_PHI_THRESHOLD, ElectrostaticPatchDto,
    ElectrostaticPatchPolarity, HseCoordinateMode, HseSapInput, MAX_REPORTED_HOTSPOTS,
    PerResidue3dQuality, SURFACE_LIABILITY_HSE_UP_MAX, compute_experimental_bfactor_z_scores,
};
use super::exposure::ResidueHseFrame;
use super::is_mask_set;
use super::propka_pi::{Propka3dTitration, compute_propka_lite_3d_titration};
use crate::nerf::{BackboneResidueAtoms, PolymerGapRun, dot, sub};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb, resolve_residue_cb};
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;
use pvault_core::types::{ModelAtom, Residue, polymer_sep_slice};

pub(super) struct SapAndElectrostaticsOutcome {
    pub(super) sap_scores: Vec<f32>,
    pub(super) folded_surface_residues_count: u16,
    pub(super) electrostatic_patches: Vec<ElectrostaticPatchDto<ModelAtom>>,
    pub(super) electrostatic_patch_total_count: u16,
    pub(super) dipole_moment_debye: f32,
    pub(super) dipole_per_100aa: f32,
    pub(super) high_viscosity_dipole_risk: bool,
    pub(super) propka_3d: Option<Propka3dTitration>,
    pub(super) cropped_propka_3d: Option<Propka3dTitration>,
    pub(super) protected_interface_residues_count: u16,
}

const DIPOLE_IDR_BREAK_MIN_LEN: usize = 30;
const DIPOLE_TM_BREAK_MIN_LEN: usize = 18;
const DIPOLE_MIN_DOMAIN_ACTIVE_RESIDUES: usize = 20;
const DOMAK_MIN_CONTACT_PAIRS: usize = 5;
const DOMAK_MIN_SEQ_SEP: usize = 5;
const DOMAK_CONTACT_DIST_SQ_MAX: f32 = 100.0;

#[inline]
const fn formal_charge_ph74(res: Residue) -> f32 {
    match res {
        Residue::K | Residue::R => 1.0,
        Residue::H => 0.10,
        Residue::D | Residue::E => -1.0,
        _ => 0.0,
    }
}

#[inline]
pub(super) fn exposed_hydro_for_residue(aa_idx: usize, hse_up: u8) -> f32 {
    if aa_idx >= 20 {
        return 0.0;
    }
    let exposure = (1.0 - f32::from(hse_up) / 14.0).max(0.0);
    exposure * BLACK_MOULD_SHIFTED_HYDROPHOBICITY[aa_idx]
}

fn clear_masked_sap_scores(
    sap: &mut [f32],
    frames: &[ResidueHseFrame],
    sap_globular_flags: &[bool],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) {
    for (i, s) in sap.iter_mut().enumerate() {
        if !sap_globular_flags.get(i).copied().unwrap_or(false)
            || frames[i].up >= 14
            || (has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated))
        {
            *s = 0.0;
        }
    }
}

struct PerResidueSapState {
    sap: Vec<f32>,
    exposed_hydro: Vec<f32>,
    charges: Vec<f32>,
    phi: Vec<f32>,
    salt_bridges: Vec<u8>,
    structured_flags: Vec<bool>,
    sap_globular_flags: Vec<bool>,
    resolved_cbs: Vec<[f32; 3]>,
    folded_surface_residues_count: u16,
}

fn init_per_residue_sap_state(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
    n: usize,
) -> PerResidueSapState {
    let len = n.min(seq.len());
    let mut sap = vec![0.0f32; n];
    let mut exposed_hydro = vec![0.0f32; len];
    let mut charges = vec![0.0f32; len];
    let mut phi = vec![0.0f32; len];
    let mut structured_flags = vec![false; len];
    let mut sap_globular_flags = vec![false; len];
    let mut resolved_cbs = Vec::with_capacity(len);
    let mut folded_surface_residues_count = 0u16;
    let exp_z_scores = match input.quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, len))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    for i in 0..len {
        let is_topo_excluded = is_mask_set(input.topology_exclude_mask, i);
        let is_interface = is_mask_set(input.quaternary_interface_mask, i);
        let is_metal_cys = has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated);
        let is_dipole_excluded = is_topo_excluded || is_mask_set(input.dipole_exclude_mask, i);
        structured_flags[i] = !is_dipole_excluded
            && input
                .quality_track
                .is_structured_at(exp_z_scores.as_deref(), i);
        let sap_globular = !is_dipole_excluded
            && !is_interface
            && frames[i].up.saturating_add(frames[i].down) >= 10
            && input
                .quality_track
                .is_globular_structured_at(exp_z_scores.as_deref(), i);
        sap_globular_flags[i] = sap_globular;
        if sap_globular {
            if frames[i].up <= SURFACE_LIABILITY_HSE_UP_MAX {
                folded_surface_residues_count = folded_surface_residues_count.saturating_add(1);
            }
            if !is_metal_cys {
                exposed_hydro[i] = exposed_hydro_for_residue(seq[i].as_usize(), frames[i].up);
            }
        }
        sap[i] = exposed_hydro[i];
        if !is_topo_excluded {
            let q = formal_charge_ph74(seq[i]);
            charges[i] = q;
            phi[i] = 0.60 * q;
        }
        resolved_cbs.push(resolve_residue_cb(&input.atoms[i]));
    }
    PerResidueSapState {
        sap,
        exposed_hydro,
        charges,
        phi,
        salt_bridges: vec![0u8; len],
        structured_flags,
        sap_globular_flags,
        resolved_cbs,
        folded_surface_residues_count,
    }
}

pub(super) struct SapPhiProfileOutcome {
    pub(super) sap_scores: Vec<f32>,
    pub(super) phi_15a: Vec<f32>,
    pub(super) charges: Vec<f32>,
    pub(super) salt_bridges: Vec<u8>,
    pub(super) structured_flags: Vec<bool>,
    pub(super) sap_globular_flags: Vec<bool>,
    pub(super) resolved_cbs: Vec<[f32; 3]>,
    pub(super) folded_surface_residues_count: u16,
}

pub(super) fn compute_sap_and_phi_profile(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) -> SapPhiProfileOutcome {
    let n = frames.len();
    let len = n.min(seq.len());
    let mut st = init_per_residue_sap_state(input, seq, frames, cys_states, has_metal_cys, n);
    accumulate_sap_and_debye_pairs(&mut SapDebyePairBuffers {
        frames: &frames[..len],
        resolved_cbs: &st.resolved_cbs,
        structured_flags: &st.structured_flags,
        exposed_hydro: &st.exposed_hydro,
        charges: &st.charges,
        sap: &mut st.sap,
        phi: &mut st.phi,
        salt_bridges: &mut st.salt_bridges,
    });
    clear_masked_sap_scores(
        &mut st.sap[..len],
        &frames[..len],
        &st.sap_globular_flags,
        cys_states,
        has_metal_cys,
    );
    SapPhiProfileOutcome {
        sap_scores: st.sap,
        phi_15a: st.phi,
        charges: st.charges,
        salt_bridges: st.salt_bridges,
        structured_flags: st.structured_flags,
        sap_globular_flags: st.sap_globular_flags,
        resolved_cbs: st.resolved_cbs,
        folded_surface_residues_count: st.folded_surface_residues_count,
    }
}

pub(super) fn compute_sap_and_electrostatics(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) -> SapAndElectrostaticsOutcome {
    let n = frames.len();
    let protected_interface_residues_count = input.quaternary_interface_mask.map_or(0u16, |m| {
        u16::try_from(m.iter().take(n).filter(|&&b| b).count()).unwrap_or(u16::MAX)
    });
    let Some(seq) = input.residues.filter(|s| !s.is_empty() && n > 0) else {
        return SapAndElectrostaticsOutcome {
            sap_scores: vec![0.0f32; n],
            folded_surface_residues_count: 0,
            electrostatic_patches: Vec::new(),
            electrostatic_patch_total_count: 0,
            dipole_moment_debye: 0.0,
            dipole_per_100aa: 0.0,
            high_viscosity_dipole_risk: false,
            propka_3d: None,
            cropped_propka_3d: None,
            protected_interface_residues_count,
        };
    };
    let len = n.min(seq.len());
    let sap_phi = compute_sap_and_phi_profile(input, seq, frames, cys_states, has_metal_cys);

    let dipole_outcome = collect_electrostatic_patches_and_dipole(&ElectrostaticPatchDipoleInput {
        resolved_cbs: &sap_phi.resolved_cbs,
        frames: &frames[..len],
        seq: &seq[..len],
        charges: &sap_phi.charges,
        phi: &sap_phi.phi_15a,
        structured_flags: &sap_phi.structured_flags,
        globular_flags: &sap_phi.sap_globular_flags,
        quaternary_interface_mask: input.quaternary_interface_mask,
        topology_exclude_mask: input.topology_exclude_mask,
        polymer_gap_runs: input.polymer_gap_runs,
        coord_mode: input.coord_mode,
    });
    let propka_3d = compute_propka_lite_3d_titration(
        input,
        input.propka_domain,
        &frames[..len],
        &sap_phi.structured_flags,
        &sap_phi.salt_bridges,
        cys_states,
    );
    let cropped_propka_3d = compute_propka_lite_3d_titration(
        input,
        input.cropped_propka_domain,
        &frames[..len],
        &sap_phi.structured_flags,
        &sap_phi.salt_bridges,
        cys_states,
    );

    SapAndElectrostaticsOutcome {
        sap_scores: sap_phi.sap_scores,
        folded_surface_residues_count: sap_phi.folded_surface_residues_count,
        electrostatic_patches: dipole_outcome.patches,
        electrostatic_patch_total_count: dipole_outcome.total_count,
        dipole_moment_debye: dipole_outcome.dipole_moment_debye,
        dipole_per_100aa: dipole_outcome.dipole_per_100aa,
        high_viscosity_dipole_risk: dipole_outcome.high_viscosity_dipole_risk,
        propka_3d,
        cropped_propka_3d,
        protected_interface_residues_count,
    }
}

struct ElectrostaticPatchDipoleInput<'a> {
    resolved_cbs: &'a [[f32; 3]],
    frames: &'a [ResidueHseFrame],
    seq: &'a [Residue],
    charges: &'a [f32],
    phi: &'a [f32],
    structured_flags: &'a [bool],
    globular_flags: &'a [bool],
    quaternary_interface_mask: Option<&'a [bool]>,
    topology_exclude_mask: Option<&'a [bool]>,
    polymer_gap_runs: &'a [PolymerGapRun],
    coord_mode: HseCoordinateMode,
}

struct ElectrostaticDipoleOutcome {
    patches: Vec<ElectrostaticPatchDto<ModelAtom>>,
    total_count: u16,
    dipole_moment_debye: f32,
    dipole_per_100aa: f32,
    high_viscosity_dipole_risk: bool,
}

#[derive(Copy, Clone, Default)]
struct DomainDipoleAccumulator {
    domain_id: u16,
    start_idx: usize,
    active_count: usize,
    sum_ca: [f64; 3],
    sum_q_cb: [f64; 3],
    sum_q: f64,
    has_pos_patch: bool,
    has_neg_patch: bool,
}

#[derive(Copy, Clone)]
struct DipoleStructuredSegment {
    compartment_id: u16,
    start_idx: usize,
    end_idx: usize,
    acc: DomainDipoleAccumulator,
}

#[derive(Copy, Clone)]
struct FinalizedDomainDipole {
    domain_id: u16,
    start_idx: usize,
    dipole_moment_debye: f32,
    dipole_per_100aa: f32,
    high_viscosity_dipole_risk: bool,
}

impl DomainDipoleAccumulator {
    #[inline]
    const fn new(domain_id: u16) -> Self {
        Self {
            domain_id,
            start_idx: 0,
            active_count: 0,
            sum_ca: [0.0; 3],
            sum_q_cb: [0.0; 3],
            sum_q: 0.0,
            has_pos_patch: false,
            has_neg_patch: false,
        }
    }

    #[inline]
    fn record_residue(&mut self, idx: usize, ca: [f32; 3], cb: [f32; 3], q: f32) {
        if self.active_count == 0 {
            self.start_idx = idx;
        }
        self.active_count += 1;
        self.sum_ca[0] += f64::from(ca[0]);
        self.sum_ca[1] += f64::from(ca[1]);
        self.sum_ca[2] += f64::from(ca[2]);
        if q != 0.0 {
            let q64 = f64::from(q);
            self.sum_q += q64;
            self.sum_q_cb[0] += q64 * f64::from(cb[0]);
            self.sum_q_cb[1] += q64 * f64::from(cb[1]);
            self.sum_q_cb[2] += q64 * f64::from(cb[2]);
        }
    }

    #[inline]
    fn merge_from(&mut self, other: &Self) {
        if other.active_count > 0 {
            if self.active_count == 0 || other.start_idx < self.start_idx {
                self.start_idx = other.start_idx;
            }
            self.active_count += other.active_count;
            self.sum_ca[0] += other.sum_ca[0];
            self.sum_ca[1] += other.sum_ca[1];
            self.sum_ca[2] += other.sum_ca[2];
            self.sum_q_cb[0] += other.sum_q_cb[0];
            self.sum_q_cb[1] += other.sum_q_cb[1];
            self.sum_q_cb[2] += other.sum_q_cb[2];
            self.sum_q += other.sum_q;
        }
        self.has_pos_patch |= other.has_pos_patch;
        self.has_neg_patch |= other.has_neg_patch;
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "active_count <= 65535 < 2^53 is exact in IEEE-754 f64 and bounded Debye outputs fit cleanly in finite f32"
    )]
    fn finalize(self) -> Option<FinalizedDomainDipole> {
        if self.active_count < DIPOLE_MIN_DOMAIN_ACTIVE_RESIDUES {
            return None;
        }
        let inv_n = 1.0 / (self.active_count as f64);
        let com = [
            self.sum_ca[0] * inv_n,
            self.sum_ca[1] * inv_n,
            self.sum_ca[2] * inv_n,
        ];
        let dx = self.sum_q_cb[0] - self.sum_q * com[0];
        let dy = self.sum_q_cb[1] - self.sum_q * com[1];
        let dz = self.sum_q_cb[2] - self.sum_q * com[2];
        let raw_debye = 4.803 * (dx * dx + dy * dy + dz * dz).sqrt();
        let dipole_moment_debye = ((raw_debye * 10.0).round() / 10.0) as f32;
        let dipole_per_100aa =
            (((f64::from(dipole_moment_debye) * 100.0 * inv_n) * 10.0).round() / 10.0) as f32;
        let high_viscosity_dipole_risk = (dipole_moment_debye >= 450.0
            || dipole_per_100aa >= 150.0)
            && self.has_pos_patch
            && self.has_neg_patch;
        Some(FinalizedDomainDipole {
            domain_id: self.domain_id,
            start_idx: self.start_idx,
            dipole_moment_debye,
            dipole_per_100aa,
            high_viscosity_dipole_risk,
        })
    }
}

#[derive(Copy, Clone, Default)]
struct DistinctCap3 {
    ids: [usize; 3],
    len: u8,
}

impl DistinctCap3 {
    #[inline]
    fn insert(&mut self, id: usize) {
        let n = usize::from(self.len);
        if n < 3 && !self.ids[..n].contains(&id) {
            self.ids[n] = id;
            self.len += 1;
        }
    }

    #[inline]
    const fn has_at_least_3(&self) -> bool {
        self.len >= 3
    }
}

#[inline]
fn aabb_min_dist_sq(a: &CaBlockAabb, b: &CaBlockAabb) -> f32 {
    let dx = (a.min_x - b.max_x).max(b.min_x - a.max_x).max(0.0);
    let dy = (a.min_y - b.max_y).max(b.min_y - a.max_y).max(0.0);
    let dz = (a.min_z - b.max_z).max(b.min_z - a.max_z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn find_uf_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn segments_share_domak_packing(
    seg_a: &DipoleStructuredSegment,
    seg_b: &DipoleStructuredSegment,
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    blocks: &[CaBlockAabb],
    polymer_gap_runs: &[PolymerGapRun],
) -> bool {
    let n = frames.len();
    let ba_start = seg_a.start_idx / CA_BLOCK_LEN;
    let ba_end = seg_a.end_idx / CA_BLOCK_LEN;
    let bb_start = seg_b.start_idx / CA_BLOCK_LEN;
    let bb_end = seg_b.end_idx / CA_BLOCK_LEN;

    let mut contact_pairs = 0usize;
    let mut dist_a = DistinctCap3::default();
    let mut dist_b = DistinctCap3::default();

    for (ba, blk_a) in blocks.iter().enumerate().take(ba_end + 1).skip(ba_start) {
        let ia_lo = (ba * CA_BLOCK_LEN).max(seg_a.start_idx);
        let ia_hi = ((ba + 1) * CA_BLOCK_LEN - 1)
            .min(seg_a.end_idx)
            .min(n.saturating_sub(1));
        for (bb, blk_b) in blocks.iter().enumerate().take(bb_end + 1).skip(bb_start) {
            if aabb_min_dist_sq(blk_a, blk_b) > DOMAK_CONTACT_DIST_SQ_MAX {
                continue;
            }
            let ib_lo = (bb * CA_BLOCK_LEN).max(seg_b.start_idx);
            let ib_hi = ((bb + 1) * CA_BLOCK_LEN - 1)
                .min(seg_b.end_idx)
                .min(n.saturating_sub(1));
            for i in ia_lo..=ia_hi {
                if !structured_flags[i] {
                    continue;
                }
                let ca_i = frames[i].ca;
                for j in ib_lo..=ib_hi {
                    if !structured_flags[j]
                        || polymer_sep_slice(polymer_gap_runs, i.min(j), i.max(j))
                            < DOMAK_MIN_SEQ_SEP
                    {
                        continue;
                    }
                    let d = sub(frames[j].ca, ca_i);
                    if dot(d, d) <= DOMAK_CONTACT_DIST_SQ_MAX {
                        contact_pairs += 1;
                        dist_a.insert(i);
                        dist_b.insert(j);
                        if contact_pairs >= DOMAK_MIN_CONTACT_PAIRS
                            && dist_a.has_at_least_3()
                            && dist_b.has_at_least_3()
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn merge_domak_packed_dipole_segments(
    segments: &mut [DipoleStructuredSegment],
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    polymer_gap_runs: &[PolymerGapRun],
    tagged_patches: &mut [(u16, ElectrostaticPatchDto<ModelAtom>)],
) {
    let k = segments.len();
    let has_same_compartment_pair = segments
        .windows(2)
        .any(|w| w[0].compartment_id == w[1].compartment_id);
    if !has_same_compartment_pair {
        return;
    }

    let blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
    let mut stack_parent = [0usize; 16];
    let mut heap_parent: Vec<usize> = Vec::new();
    let parent: &mut [usize] = if k <= stack_parent.len() {
        for (idx, slot) in stack_parent[..k].iter_mut().enumerate() {
            *slot = idx;
        }
        &mut stack_parent[..k]
    } else {
        heap_parent.extend(0..k);
        &mut heap_parent
    };

    for a in 0..k {
        for b in (a + 1)..k {
            if segments[a].compartment_id != segments[b].compartment_id {
                continue;
            }
            let ra = find_uf_root(parent, a);
            let rb = find_uf_root(parent, b);
            if ra == rb {
                continue;
            }
            if segments_share_domak_packing(
                &segments[a],
                &segments[b],
                frames,
                structured_flags,
                &blocks,
                polymer_gap_runs,
            ) {
                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent[hi] = lo;
            }
        }
    }

    for s in 0..k {
        let r = find_uf_root(parent, s);
        if r != s {
            let child_acc = segments[s].acc;
            segments[r].acc.merge_from(&child_acc);
            segments[s].acc.active_count = 0;
        }
    }

    for (dom_id, _) in tagged_patches.iter_mut() {
        let idx = usize::from(*dom_id);
        if idx < k {
            *dom_id = u16::try_from(find_uf_root(parent, idx)).unwrap_or(u16::MAX);
        }
    }
}

fn update_best_domain_dipole(
    best: &mut Option<FinalizedDomainDipole>,
    cand: FinalizedDomainDipole,
) {
    let replace = best.is_none_or(|cur| {
        cand.high_viscosity_dipole_risk
            .cmp(&cur.high_viscosity_dipole_risk)
            .then_with(|| cand.dipole_per_100aa.total_cmp(&cur.dipole_per_100aa))
            .then_with(|| cand.dipole_moment_debye.total_cmp(&cur.dipole_moment_debye))
            .then_with(|| cur.start_idx.cmp(&cand.start_idx))
            .is_gt()
    });
    if replace {
        *best = Some(cand);
    }
}

fn partition_structured_dipole_segments(
    input: &ElectrostaticPatchDipoleInput<'_>,
    tagged_patches: &mut Vec<(u16, ElectrostaticPatchDto<ModelAtom>)>,
) -> Vec<DipoleStructuredSegment> {
    let n = input.frames.len();
    let mut segments: Vec<DipoleStructuredSegment> = Vec::with_capacity(2);
    let mut cur_seg: Option<DipoleStructuredSegment> = None;
    let mut compartment_id = 0u16;
    let mut unstructured_run = 0usize;
    let mut topo_excluded_run = 0usize;
    let mut in_tm_barrier = false;

    for i in 0..n {
        if is_mask_set(input.topology_exclude_mask, i) {
            topo_excluded_run += 1;
            if topo_excluded_run >= DIPOLE_TM_BREAK_MIN_LEN && !in_tm_barrier {
                in_tm_barrier = true;
                if let Some(seg) = cur_seg.take() {
                    segments.push(seg);
                }
                compartment_id = compartment_id.saturating_add(1);
            }
        } else {
            topo_excluded_run = 0;
            in_tm_barrier = false;
        }

        if !input.structured_flags[i] {
            unstructured_run += 1;
            if unstructured_run >= DIPOLE_IDR_BREAK_MIN_LEN
                && let Some(seg) = cur_seg.take()
            {
                segments.push(seg);
            }
            continue;
        }

        unstructured_run = 0;
        let seg_id = u16::try_from(segments.len()).unwrap_or(u16::MAX);
        let seg = cur_seg.get_or_insert_with(|| DipoleStructuredSegment {
            compartment_id,
            start_idx: i,
            end_idx: i,
            acc: DomainDipoleAccumulator::new(seg_id),
        });
        seg.end_idx = i;

        if is_mask_set(input.quaternary_interface_mask, i) {
            continue;
        }

        seg.acc.record_residue(
            i,
            input.frames[i].ca,
            input.resolved_cbs[i],
            input.charges[i],
        );
        let up = input.frames[i].up;
        let phi_val = (input.phi[i] * 100.0).round() / 100.0;
        if input.globular_flags[i]
            && input.charges[i] != 0.0
            && up <= SURFACE_LIABILITY_HSE_UP_MAX
            && phi_val.abs() >= ELECTROSTATIC_PATCH_PHI_THRESHOLD
        {
            let polarity = if phi_val > 0.0 {
                seg.acc.has_pos_patch = true;
                ElectrostaticPatchPolarity::Positive
            } else {
                seg.acc.has_neg_patch = true;
                ElectrostaticPatchPolarity::Negative
            };
            tagged_patches.push((
                seg_id,
                ElectrostaticPatchDto {
                    residue_1based: input.coord_mode.atom_to_pos1(input.polymer_gap_runs, i),
                    residue: input.seq[i].to_char(),
                    potential_phi: phi_val,
                    polarity,
                    hse_up: up,
                },
            ));
        }
    }

    if let Some(seg) = cur_seg.take() {
        segments.push(seg);
    }

    segments
}

fn collect_electrostatic_patches_and_dipole(
    input: &ElectrostaticPatchDipoleInput<'_>,
) -> ElectrostaticDipoleOutcome {
    let mut tagged_patches: Vec<(u16, ElectrostaticPatchDto<ModelAtom>)> = Vec::new();
    let mut segments = partition_structured_dipole_segments(input, &mut tagged_patches);

    merge_domak_packed_dipole_segments(
        &mut segments,
        input.frames,
        input.structured_flags,
        input.polymer_gap_runs,
        &mut tagged_patches,
    );

    let mut best_dom: Option<FinalizedDomainDipole> = None;
    for seg in &segments {
        if let Some(fin) = seg.acc.finalize() {
            update_best_domain_dipole(&mut best_dom, fin);
        }
    }

    let prioritized_dom = best_dom
        .filter(|d| d.high_viscosity_dipole_risk)
        .map(|d| d.domain_id);
    tagged_patches.sort_by(|a, b| {
        let a_prio = prioritized_dom.is_some_and(|id| a.0 == id);
        let b_prio = prioritized_dom.is_some_and(|id| b.0 == id);
        b_prio
            .cmp(&a_prio)
            .then_with(|| {
                a.1.potential_phi
                    .abs()
                    .total_cmp(&b.1.potential_phi.abs())
                    .reverse()
            })
            .then_with(|| a.1.residue_1based.cmp(&b.1.residue_1based))
    });
    let total_count = u16::try_from(tagged_patches.len()).unwrap_or(u16::MAX);
    tagged_patches.truncate(MAX_REPORTED_HOTSPOTS);
    let patches = tagged_patches.into_iter().map(|(_, p)| p).collect();

    if let Some(win) = best_dom {
        ElectrostaticDipoleOutcome {
            patches,
            total_count,
            dipole_moment_debye: win.dipole_moment_debye,
            dipole_per_100aa: win.dipole_per_100aa,
            high_viscosity_dipole_risk: win.high_viscosity_dipole_risk,
        }
    } else {
        ElectrostaticDipoleOutcome {
            patches,
            total_count,
            dipole_moment_debye: 0.0,
            dipole_per_100aa: 0.0,
            high_viscosity_dipole_risk: false,
        }
    }
}

struct SapDebyePairBuffers<'a> {
    frames: &'a [ResidueHseFrame],
    resolved_cbs: &'a [[f32; 3]],
    structured_flags: &'a [bool],
    exposed_hydro: &'a [f32],
    charges: &'a [f32],
    sap: &'a mut [f32],
    phi: &'a mut [f32],
    salt_bridges: &'a mut [u8],
}

#[inline]
fn eval_sap_debye_span(
    i: usize,
    j_range: core::ops::Range<usize>,
    check_sap: bool,
    bufs: &mut SapDebyePairBuffers<'_>,
) {
    let ca_i = bufs.frames[i].ca;
    let cb_i = bufs.resolved_cbs[i];
    let eh_i = bufs.exposed_hydro[i];
    let q_i = bufs.charges[i];
    let struct_i = bufs.structured_flags[i];

    for j in j_range {
        if check_sap {
            let eh_j = bufs.exposed_hydro[j];
            if eh_i != 0.0 || eh_j != 0.0 {
                let d_ca = sub(bufs.frames[j].ca, ca_i);
                let d_ca_sq = dot(d_ca, d_ca);
                if d_ca_sq <= 64.0 {
                    bufs.sap[i] += eh_j;
                    bufs.sap[j] += eh_i;
                }
            }
        }
        let q_j = bufs.charges[j];
        if q_i != 0.0 || q_j != 0.0 {
            let d_cb = sub(bufs.resolved_cbs[j], cb_i);
            let d_cb_sq = dot(d_cb, d_cb);
            if d_cb_sq <= 225.0 {
                let dist = d_cb_sq.sqrt();
                let screened = 4.50 * (-dist / 7.80).exp() / dist.max(2.50);
                bufs.phi[i] += q_j * screened;
                bufs.phi[j] += q_i * screened;
                if d_cb_sq <= 36.0 && q_i * q_j < 0.0 && struct_i && bufs.structured_flags[j] {
                    bufs.salt_bridges[i] = bufs.salt_bridges[i].saturating_add(1);
                    bufs.salt_bridges[j] = bufs.salt_bridges[j].saturating_add(1);
                }
            }
        }
    }
}

#[inline]
fn accumulate_sap_and_debye_pairs(bufs: &mut SapDebyePairBuffers<'_>) {
    let len = bufs.exposed_hydro.len();
    if len < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..len {
            eval_sap_debye_span(i, (i + 1)..len, true, bufs);
        }
    } else {
        let ca_blocks = CaBlockAabb::from_points_with(bufs.frames, |f| f.ca);
        let cb_blocks = CaBlockAabb::from_points_with(bufs.resolved_cbs, |&cb| cb);
        for i in 0..len {
            let ca_i = bufs.frames[i].ca;
            let cb_i = bufs.resolved_cbs[i];
            let q_i = bufs.charges[i];
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for b in start_blk..ca_blocks.len() {
                let sap_close = ca_blocks[b].min_dist_sq_to_point(ca_i) <= 64.0;
                let debye_close = cb_blocks[b].min_dist_sq_to_point(cb_i) <= 225.0;
                if !sap_close && !debye_close {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(len);
                if !sap_close
                    && q_i == 0.0
                    && bufs.charges[j_start..j_end].iter().all(|&q| q == 0.0)
                {
                    continue;
                }
                eval_sap_debye_span(i, j_start..j_end, sap_close, bufs);
            }
        }
    }
}

/// Marks inter-chain 3D quaternary contact residues (`d_Ca <= 10.0 Å` or `d_Cb <= 8.0 Å`)
/// between two chains `atoms_a` and `atoms_b` that share a co-crystallized complex coordinate frame (`RM-116`).
pub fn mark_interchain_3d_interface_pair(
    atoms_a: &[BackboneResidueAtoms],
    mask_a: &mut [bool],
    atoms_b: &[BackboneResidueAtoms],
    mask_b: &mut [bool],
) {
    let len_a = atoms_a.len().min(mask_a.len());
    let len_b = atoms_b.len().min(mask_b.len());
    if len_a == 0 || len_b == 0 {
        return;
    }

    let mut min_a = [f32::INFINITY; 3];
    let mut max_a = [f32::NEG_INFINITY; 3];
    for a in &atoms_a[..len_a] {
        for k in 0..3 {
            min_a[k] = min_a[k].min(a.ca[k]);
            max_a[k] = max_a[k].max(a.ca[k]);
        }
    }
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    for b in &atoms_b[..len_b] {
        for k in 0..3 {
            min_b[k] = min_b[k].min(b.ca[k]);
            max_b[k] = max_b[k].max(b.ca[k]);
        }
    }
    for k in 0..3 {
        if max_a[k] + 10.0 < min_b[k] || max_b[k] + 10.0 < min_a[k] {
            return;
        }
    }

    for i in 0..len_a {
        let ca_i = atoms_a[i].ca;
        let cb_i = atoms_a[i].cb;
        for j in 0..len_b {
            let d_ca = sub(atoms_b[j].ca, ca_i);
            let ca_sq = dot(d_ca, d_ca);
            if ca_sq <= 100.0 {
                mask_a[i] = true;
                mask_b[j] = true;
                continue;
            }
            let d_cb = sub(atoms_b[j].cb, cb_i);
            if dot(d_cb, d_cb) <= 64.0 {
                mask_a[i] = true;
                mask_b[j] = true;
            }
        }
    }
}
