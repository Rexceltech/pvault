//! Runtime Kabsch–Sander Electrostatic Hydrogen-Bond Secondary Structure Assignment (`DSSP`).
//!
//! Implements the canonical backbone H-bond energy and secondary-structure pattern recognition
//! algorithm of Kabsch & Sander (1983) *Biopolymers* 22:2577–2637 over `BackboneResidueAtoms`
//! reconstructed from `.p3d` closed-loop `NeRF` v2 torsion frames (`ANCHOR_STRIDE = 25`), accelerated
//! via `CaBlockAabb` (`9.0 Å` $C_\alpha$ prefilter) for $O(N)$-expected runtime with zero `Vec<Vec<T>>`
//! heap fragmentation.

use crate::math::{dist, dist_sq, dot, normalize, sub};
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_core::types::{
    PolymerGapRun, Residue, SecondaryStructure, canonicalize_polymer_gap_runs, has_gap_run_at_slice,
};

/// Kabsch & Sander (1983) electrostatic prefactor (`q1 * q2 * f = 0.084 * 332 kcal*Å/mol`).
const KS_ELECTROSTATIC_CONST: f32 = 27.888;
/// Kabsch & Sander (1983) amide `N-H` bond length (`1.01 Å`).
const AMIDE_NH_BOND_LEN_A: f32 = 1.01;
/// Kabsch & Sander (1983) H-bond acceptance threshold (`E < -0.5 kcal/mol`).
const HBOND_ENERGY_CUTOFF_KCAL: f32 = -0.5;
/// Kabsch & Sander (1983) minimum physical H-bond energy clamp (`-9.9 kcal/mol`) for near-coincident atoms.
const MIN_HBOND_ENERGY_KCAL: f32 = -9.9;
/// Minimum atomic separation (`0.5 Å`) before clamping electrostatic energy to `MIN_HBOND_ENERGY_KCAL`.
const MIN_HBOND_ATOM_DIST_A: f32 = 0.5;
/// Maximum $C_\alpha - C_\alpha$ separation (`9.0 Å`, `81.0 Å²`) for backbone H-bond candidates.
const MAX_HBOND_CA_DIST_SQ_A2: f32 = 9.0 * 9.0;

/// Per-residue Kabsch–Sander backbone H-bond donor and acceptor counts (`0..=2` each).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DsspHBondCounts {
    /// Number of accepted Kabsch–Sander H-bonds (`E < -0.5 kcal/mol`, top-2 slots) donated by this residue's amide `N-H`.
    pub donor: u8,
    /// Number of accepted Kabsch–Sander H-bonds (`E < -0.5 kcal/mol`, top-2 slots) accepted by this residue's carbonyl `C=O`.
    pub acceptor: u8,
}

/// Combined single-pass Kabsch–Sander DSSP assignment and per-residue backbone H-bond counts.
#[derive(Clone, Debug, PartialEq)]
pub struct DsspHBondAssignment {
    pub dssp: DsspAssignment,
    pub hbond_counts: Vec<DsspHBondCounts>,
}

/// Complete per-chain Kabsch–Sander DSSP secondary-structure assignment (`Q3`-aligned).
#[derive(Clone, Debug, PartialEq)]
pub struct DsspAssignment {
    /// Per-residue 4-state `SecondaryStructure` (`Helix`, `Sheet`, `Turn`, `Loop`).
    /// Under CASP/NetSurfP-2.0 Q3 reduction: `H/G/I -> Helix`, `E/B -> Sheet`, `T -> Turn`, `S/C -> Loop`.
    pub states: Vec<SecondaryStructure>,
    /// Percentage of chain residues assigned `Helix` (`[0.0, 100.0]`).
    pub helix_pct: f32,
    /// Percentage of chain residues assigned `Sheet` (`[0.0, 100.0]`).
    pub sheet_pct: f32,
    /// Percentage of chain residues assigned coil (`Turn | Loop`, `[0.0, 100.0]`).
    pub coil_pct: f32,
}

impl DsspAssignment {
    /// Returns `true` if 0-based atom index `idx` belongs to a DSSP α/3₁₀/π helix or β-sheet/bridge core.
    #[inline]
    #[must_use]
    pub fn is_core(&self, idx: usize) -> bool {
        matches!(
            self.states.get(idx),
            Some(SecondaryStructure::Helix | SecondaryStructure::Sheet)
        )
    }

    /// Returns `(helix_pct, sheet_pct, coil_pct)` matching `AnchoredTorsionFrame::secondary_structure_pcts`.
    #[inline]
    #[must_use]
    pub const fn secondary_structure_pcts(&self) -> (f32, f32, f32) {
        (self.helix_pct, self.sheet_pct, self.coil_pct)
    }

    /// Computes contiguous Kabsch–Sander DSSP coil (`Turn | Loop`) run lengths (`len == self.states.len().min(atoms.len())`),
    /// assigning `0` to `Helix | Sheet` core residues and splitting coil segments strictly at
    /// canonicalized `PolymerGapRun` voids and physical peptide breaks (`d^2(C_{r-1}, N_r) > 6.25 Å^2`)
    /// (`ESCOTT`, Tekpinar et al. 2024; `INV-3D-ESCOTT-PATCH-CV-1`).
    #[must_use]
    pub fn coil_run_lengths(
        &self,
        atoms: &[BackboneResidueAtoms],
        gap_runs: &[PolymerGapRun],
    ) -> Vec<u16> {
        let n = self.states.len().min(atoms.len());
        if n == 0 {
            return Vec::new();
        }
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
        compute_coil_run_lengths_from_states(&self.states[..n], &atoms[..n], canon_gaps.as_ref())
    }
}

#[inline]
fn is_dssp_coil_state(state: SecondaryStructure) -> bool {
    !matches!(state, SecondaryStructure::Helix | SecondaryStructure::Sheet)
}

fn compute_coil_run_lengths_from_states(
    states: &[SecondaryStructure],
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
) -> Vec<u16> {
    let n = states.len().min(atoms.len());
    let mut run_lens = vec![0u16; n];
    let mut i = 0usize;
    while i < n {
        if !is_dssp_coil_state(states[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i + 1;
        while end < n && is_dssp_coil_state(states[end]) {
            let prev = &atoms[end - 1];
            let curr = &atoms[end];
            let broken = has_gap_run_at_slice(canon_gaps, end)
                || !is_finite_xyz(prev.c)
                || !is_finite_xyz(curr.n)
                || dist_sq(prev.c, curr.n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX;
            if broken {
                break;
            }
            end += 1;
        }
        let len_u16 = u16::try_from(end - start).unwrap_or(u16::MAX);
        run_lens[start..end].fill(len_u16);
        i = end;
    }
    run_lens
}

#[derive(Copy, Clone, Debug)]
struct HBondSlot {
    partner: u32,
    energy: f32,
}

impl HBondSlot {
    const EMPTY: Self = Self {
        partner: u32::MAX,
        energy: 0.0,
    };
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BetaBridgeKind {
    Parallel = 1,
    Antiparallel = 2,
}

const _: () = assert!(core::mem::size_of::<Option<BetaBridgeKind>>() == 1);

#[derive(Copy, Clone, Debug)]
struct BetaBridge {
    i: u32,
    j: u32,
    kind: BetaBridgeKind,
}

/// Exact Kabsch & Sander (1983) internal 8-state hierarchy ordered by assignment priority.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DsspRawState {
    Loop = 0,
    Turn = 1,
    PiHelix = 2,
    Helix310 = 3,
    BetaBridge = 4,
    ExtendedSheet = 5,
    AlphaHelix = 6,
}

impl DsspRawState {
    #[inline]
    const fn into_secondary_structure(self) -> SecondaryStructure {
        match self {
            Self::AlphaHelix | Self::Helix310 | Self::PiHelix => SecondaryStructure::Helix,
            Self::ExtendedSheet | Self::BetaBridge => SecondaryStructure::Sheet,
            Self::Turn => SecondaryStructure::Turn,
            Self::Loop => SecondaryStructure::Loop,
        }
    }
}

struct BackboneHBondPrep {
    chain_break: Vec<bool>,
    has_donor: Vec<bool>,
    has_acceptor: Vec<bool>,
    amide_h: Vec<[f32; 3]>,
}

use crate::math::is_finite_xyz;

fn prepare_backbone_donors_and_acceptors(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    canon_gaps: &[PolymerGapRun],
) -> BackboneHBondPrep {
    let n = atoms.len();
    let mut chain_break = vec![false; n];
    let mut has_donor = vec![false; n];
    let mut has_acceptor = vec![false; n];
    let mut amide_h = vec![[0.0f32; 3]; n];

    for (i, atom) in atoms.iter().enumerate() {
        let ca_ok = is_finite_xyz(atom.ca);
        let c_ok = is_finite_xyz(atom.c);
        let o_ok = is_finite_xyz(atom.o);
        if ca_ok && c_ok && o_ok {
            let co = sub(atom.o, atom.c);
            if dot(co, co) > 1e-6 {
                has_acceptor[i] = true;
            }
        }
        if i == 0 {
            chain_break[0] = true;
            continue;
        }
        let prev = &atoms[i - 1];
        let prev_ok = is_finite_xyz(prev.c) && is_finite_xyz(prev.o) && is_finite_xyz(prev.ca);
        let curr_ok = ca_ok && is_finite_xyz(atom.n);
        let is_gap = has_gap_run_at_slice(canon_gaps, i);
        let is_broken = is_gap
            || !prev_ok
            || !curr_ok
            || dist_sq(prev.c, atom.n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX;
        chain_break[i] = is_broken;
        if is_broken {
            continue;
        }
        if residues.is_some_and(|res| res.get(i).copied() == Some(Residue::P)) {
            continue;
        }
        // Amide H_i lies 1.01 A from N_i antiparallel to C_{i-1}->O_{i-1} (parallel to C_{i-1} - O_{i-1}).
        let oc_prev = sub(prev.c, prev.o);
        if dot(oc_prev, oc_prev) > 1e-6 {
            let dir = normalize(oc_prev);
            amide_h[i] = [
                AMIDE_NH_BOND_LEN_A.mul_add(dir[0], atom.n[0]),
                AMIDE_NH_BOND_LEN_A.mul_add(dir[1], atom.n[1]),
                AMIDE_NH_BOND_LEN_A.mul_add(dir[2], atom.n[2]),
            ];
            has_donor[i] = true;
        }
    }

    BackboneHBondPrep {
        chain_break,
        has_donor,
        has_acceptor,
        amide_h,
    }
}

#[inline]
fn record_top2_hbond(slots: &mut [HBondSlot; 2], partner: u32, energy: f32) {
    if energy < slots[0].energy {
        slots[1] = slots[0];
        slots[0] = HBondSlot { partner, energy };
    } else if energy < slots[1].energy {
        slots[1] = HBondSlot { partner, energy };
    }
}

#[inline]
fn eval_kabsch_sander_energy(
    acc_atom: &BackboneResidueAtoms,
    don_n: [f32; 3],
    don_h: [f32; 3],
) -> f32 {
    let r_on = dist(acc_atom.o, don_n);
    let r_ch = dist(acc_atom.c, don_h);
    let r_oh = dist(acc_atom.o, don_h);
    let r_cn = dist(acc_atom.c, don_n);
    if r_on < MIN_HBOND_ATOM_DIST_A
        || r_ch < MIN_HBOND_ATOM_DIST_A
        || r_oh < MIN_HBOND_ATOM_DIST_A
        || r_cn < MIN_HBOND_ATOM_DIST_A
    {
        return MIN_HBOND_ENERGY_KCAL;
    }
    let e = KS_ELECTROSTATIC_CONST * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn);
    if e.is_finite() {
        e.max(MIN_HBOND_ENERGY_KCAL)
    } else {
        0.0
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Protein chain residue indices <= MAX_AUDIT_RESIDUES / u16::MAX fit losslessly in u32"
)]
#[inline]
fn evaluate_pair_hbonds(
    i: usize,
    j: usize,
    atoms: &[BackboneResidueAtoms],
    prep: &BackboneHBondPrep,
    donor_best: &mut [[HBondSlot; 2]],
    acceptor_best: &mut [[HBondSlot; 2]],
) {
    if dist_sq(atoms[i].ca, atoms[j].ca) > MAX_HBOND_CA_DIST_SQ_A2 {
        return;
    }
    // Direction 1: acceptor i (C=O) <- donor j (N-H)
    if prep.has_acceptor[i] && prep.has_donor[j] {
        let e = eval_kabsch_sander_energy(&atoms[i], atoms[j].n, prep.amide_h[j]);
        if e < HBOND_ENERGY_CUTOFF_KCAL {
            record_top2_hbond(&mut donor_best[j], i as u32, e);
            record_top2_hbond(&mut acceptor_best[i], j as u32, e);
        }
    }
    // Direction 2: acceptor j (C=O) <- donor i (N-H)
    if prep.has_acceptor[j] && prep.has_donor[i] {
        let e = eval_kabsch_sander_energy(&atoms[j], atoms[i].n, prep.amide_h[i]);
        if e < HBOND_ENERGY_CUTOFF_KCAL {
            record_top2_hbond(&mut donor_best[i], j as u32, e);
            record_top2_hbond(&mut acceptor_best[j], i as u32, e);
        }
    }
}

fn build_hbond_network(
    atoms: &[BackboneResidueAtoms],
    prep: &BackboneHBondPrep,
) -> (Vec<[HBondSlot; 2]>, Vec<[HBondSlot; 2]>) {
    let n = atoms.len();
    let mut donor_best = vec![[HBondSlot::EMPTY; 2]; n];
    let mut acceptor_best = vec![[HBondSlot::EMPTY; 2]; n];

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            if !prep.has_acceptor[i] && !prep.has_donor[i] {
                continue;
            }
            for j in (i + 1)..n {
                if j == i + 1 && !prep.chain_break[j] {
                    continue;
                }
                if !prep.has_acceptor[j] && !prep.has_donor[j] {
                    continue;
                }
                evaluate_pair_hbonds(i, j, atoms, prep, &mut donor_best, &mut acceptor_best);
            }
        }
        return (donor_best, acceptor_best);
    }

    let ca_blocks = CaBlockAabb::from_points_with(atoms, |a| a.ca);
    for i in 0..n {
        if !prep.has_acceptor[i] && !prep.has_donor[i] {
            continue;
        }
        let ca_i = atoms[i].ca;
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(ca_i) > MAX_HBOND_CA_DIST_SQ_A2 {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            for j in j_start..j_end {
                if j == i + 1 && !prep.chain_break[j] {
                    continue;
                }
                if !prep.has_acceptor[j] && !prep.has_donor[j] {
                    continue;
                }
                evaluate_pair_hbonds(i, j, atoms, prep, &mut donor_best, &mut acceptor_best);
            }
        }
    }
    (donor_best, acceptor_best)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue index acc < n <= u32::MAX"
)]
#[inline]
fn has_hbond(acc: usize, don: usize, donor_best: &[[HBondSlot; 2]]) -> bool {
    let acc_u32 = acc as u32;
    let d_slots = &donor_best[don];
    (d_slots[0].partner == acc_u32 && d_slots[0].energy < HBOND_ENERGY_CUTOFF_KCAL)
        || (d_slots[1].partner == acc_u32 && d_slots[1].energy < HBOND_ENERGY_CUTOFF_KCAL)
}

#[inline]
fn no_chain_break_in(chain_break: &[bool], start_excl: usize, end_incl: usize) -> bool {
    !chain_break[(start_excl + 1)..=end_incl].iter().any(|&b| b)
}

#[inline]
fn promote_state(dst: &mut [DsspRawState], idx: usize, cand: DsspRawState) {
    if cand > dst[idx] {
        dst[idx] = cand;
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HelixSpanPolicy {
    Unconditional,
    RequireUnassignedOrSame,
}

fn assign_helix_pass(
    stride: usize,
    helix_state: DsspRawState,
    policy: HelixSpanPolicy,
    chain_break: &[bool],
    donor_best: &[[HBondSlot; 2]],
    raw_states: &mut [DsspRawState],
) {
    let n = raw_states.len();
    if n <= stride {
        return;
    }
    let mut is_turn = vec![false; n - stride];
    for (i, turn_slot) in is_turn.iter_mut().enumerate() {
        if no_chain_break_in(chain_break, i, i + stride) && has_hbond(i, i + stride, donor_best) {
            *turn_slot = true;
            for slot_idx in (i + 1)..(i + stride) {
                promote_state(raw_states, slot_idx, DsspRawState::Turn);
            }
        }
    }
    // Kabsch & Sander (1983): two consecutive n-turns at i and i+1 define an n-helix over (i+1)..=(i+stride).
    // For 3_10 (G) and pi (I) helices, enforce the all-or-nothing unassigned/same-helix span check
    // so 1-2 residue G stubs or 1-4 residue I stubs are never created on alpha-helix/sheet caps (`INV-S1B-5`).
    for i in 0..is_turn.len().saturating_sub(1) {
        if !(is_turn[i] && is_turn[i + 1]) {
            continue;
        }
        let span = (i + 1)..=(i + stride);
        if policy == HelixSpanPolicy::RequireUnassignedOrSame
            && !raw_states[span.clone()]
                .iter()
                .all(|&s| s <= DsspRawState::Turn || s == helix_state)
        {
            continue;
        }
        for slot_idx in span {
            promote_state(raw_states, slot_idx, helix_state);
        }
    }
}

#[inline]
fn is_beta_bridge_pair(
    i: usize,
    j: usize,
    n: usize,
    chain_break: &[bool],
    donor_best: &[[HBondSlot; 2]],
) -> Option<BetaBridgeKind> {
    // Antiparallel bridge pattern 1: HB(i, j) && HB(j, i) (uses only residues i and j).
    if has_hbond(i, j, donor_best) && has_hbond(j, i, donor_best) {
        return Some(BetaBridgeKind::Antiparallel);
    }
    let i_cont = i > 0 && i + 1 < n && !chain_break[i] && !chain_break[i + 1];
    let j_cont = j > 0 && j + 1 < n && !chain_break[j] && !chain_break[j + 1];
    // Antiparallel bridge pattern 2: HB(i-1, j+1) && HB(j-1, i+1).
    if i_cont
        && j_cont
        && has_hbond(i - 1, j + 1, donor_best)
        && has_hbond(j - 1, i + 1, donor_best)
    {
        return Some(BetaBridgeKind::Antiparallel);
    }
    // Parallel bridge: (HB(i-1, j) && HB(j, i+1)) || (HB(j-1, i) && HB(i, j+1)).
    let para_i = i_cont && has_hbond(i - 1, j, donor_best) && has_hbond(j, i + 1, donor_best);
    let para_j = j_cont && has_hbond(j - 1, i, donor_best) && has_hbond(i, j + 1, donor_best);
    (para_i || para_j).then_some(BetaBridgeKind::Parallel)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue indices i, j < n <= u32::MAX"
)]
fn collect_beta_bridges(
    n: usize,
    chain_break: &[bool],
    donor_best: &[[HBondSlot; 2]],
    acceptor_best: &[[HBondSlot; 2]],
) -> Vec<BetaBridge> {
    let mut bridges = Vec::new();
    if n < 4 {
        return bridges;
    }
    // A bridge (i, j) requires at least one H-bond among {i-1, i, i+1} <-> {j-1, j, j+1};
    // gather unique candidate j >= i + 3 directly from the O(1) top-2 H-bond slots of i-1, i, i+1.
    // Exact pigeonhole upper bound: 3 anchors * 4 slots (2 donor + 2 acceptor) * 3 deltas = 36 (`INV-S1B-5`).
    let mut cand_js = [0usize; 36];
    for i in 0..n {
        let mut cand_len = 0usize;
        let a_lo = i.saturating_sub(1);
        let a_hi = (i + 1).min(n - 1);
        for anchor in a_lo..=a_hi {
            for slot in donor_best[anchor]
                .iter()
                .chain(acceptor_best[anchor].iter())
            {
                if slot.partner == u32::MAX {
                    continue;
                }
                let p = slot.partner as usize;
                for delta in [-1isize, 0, 1] {
                    let Some(j) = p.checked_add_signed(delta) else {
                        continue;
                    };
                    let valid_sep =
                        j >= i + 3 || (j > i && j < n && !no_chain_break_in(chain_break, i, j));
                    if valid_sep
                        && j < n
                        && cand_len < cand_js.len()
                        && !cand_js[..cand_len].contains(&j)
                    {
                        cand_js[cand_len] = j;
                        cand_len += 1;
                    }
                }
            }
        }
        cand_js[..cand_len].sort_unstable();
        for &j in &cand_js[..cand_len] {
            if let Some(kind) = is_beta_bridge_pair(i, j, n, chain_break, donor_best) {
                bridges.push(BetaBridge {
                    i: i as u32,
                    j: j as u32,
                    kind,
                });
            }
        }
    }
    bridges
}

fn assign_beta_sheets_and_bridges(
    n: usize,
    chain_break: &[bool],
    donor_best: &[[HBondSlot; 2]],
    acceptor_best: &[[HBondSlot; 2]],
    raw_states: &mut [DsspRawState],
) {
    let bridges = collect_beta_bridges(n, chain_break, donor_best, acceptor_best);
    if bridges.is_empty() {
        return;
    }
    // Every bridge residue is at least an isolated BetaBridge (B).
    for b in &bridges {
        promote_state(raw_states, b.i as usize, DsspRawState::BetaBridge);
        promote_state(raw_states, b.j as usize, DsspRawState::BetaBridge);
    }
    // Kabsch & Sander (1983) ladder + beta-bulge linking:
    // two same-direction bridges (i1, j1) and (i2, j2) with i2 > i1 link into a ladder (E) iff:
    //   parallel:     j2 > j1 and ((di <= 2 && dj <= 5) || (di <= 5 && dj <= 2))
    //   antiparallel: j2 < j1 and ((di <= 2 && dj <= 5) || (di <= 5 && dj <= 2))
    // with zero chain breaks spanning i1..=i2 and min(j1,j2)..=max(j1,j2).
    for idx_a in 0..bridges.len() {
        let a = bridges[idx_a];
        let i1 = a.i as usize;
        let j1 = a.j as usize;
        for b in &bridges[(idx_a + 1)..] {
            let i2 = b.i as usize;
            let di = i2 - i1;
            if di > 5 {
                break;
            }
            if di == 0 || b.kind != a.kind {
                continue;
            }
            let j2 = b.j as usize;
            let (j_lo, j_hi, dj) = match a.kind {
                BetaBridgeKind::Parallel => {
                    if j2 <= j1 {
                        continue;
                    }
                    (j1, j2, j2 - j1)
                }
                BetaBridgeKind::Antiparallel => {
                    if j2 >= j1 {
                        continue;
                    }
                    (j2, j1, j1 - j2)
                }
            };
            let valid_bulge = (di <= 2 && dj <= 5) || (di <= 5 && dj <= 2);
            if valid_bulge
                && no_chain_break_in(chain_break, i1, i2)
                && no_chain_break_in(chain_break, j_lo, j_hi)
            {
                for r in i1..=i2 {
                    promote_state(raw_states, r, DsspRawState::ExtendedSheet);
                }
                for r in j_lo..=j_hi {
                    promote_state(raw_states, r, DsspRawState::ExtendedSheet);
                }
            }
        }
    }
}

#[inline]
fn count_occupied_hbond_slots(slots: &[HBondSlot; 2]) -> u8 {
    let s0 = u8::from(slots[0].partner != u32::MAX && slots[0].energy < HBOND_ENERGY_CUTOFF_KCAL);
    let s1 = u8::from(slots[1].partner != u32::MAX && slots[1].energy < HBOND_ENERGY_CUTOFF_KCAL);
    s0 + s1
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length n <= 65535 < 2^24 is exact in IEEE-754 f32 mantissa"
)]
fn run_dssp_core(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    gap_runs: &[PolymerGapRun],
) -> (DsspAssignment, Vec<[HBondSlot; 2]>, Vec<[HBondSlot; 2]>) {
    let n = atoms.len();
    if n == 0 {
        return (
            DsspAssignment {
                states: Vec::new(),
                helix_pct: 0.0,
                sheet_pct: 0.0,
                coil_pct: 0.0,
            },
            Vec::new(),
            Vec::new(),
        );
    }
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let prep = prepare_backbone_donors_and_acceptors(atoms, residues, canon_gaps.as_ref());
    let (donor_best, acceptor_best) = build_hbond_network(atoms, &prep);

    let mut raw_states = vec![DsspRawState::Loop; n];
    // Canonical Kabsch & Sander (1983) priority: H (4-helix) -> B/E (sheets) -> G (3_10) -> I (pi).
    assign_helix_pass(
        4,
        DsspRawState::AlphaHelix,
        HelixSpanPolicy::Unconditional,
        &prep.chain_break,
        &donor_best,
        &mut raw_states,
    );
    assign_beta_sheets_and_bridges(
        n,
        &prep.chain_break,
        &donor_best,
        &acceptor_best,
        &mut raw_states,
    );
    assign_helix_pass(
        3,
        DsspRawState::Helix310,
        HelixSpanPolicy::RequireUnassignedOrSame,
        &prep.chain_break,
        &donor_best,
        &mut raw_states,
    );
    assign_helix_pass(
        5,
        DsspRawState::PiHelix,
        HelixSpanPolicy::RequireUnassignedOrSame,
        &prep.chain_break,
        &donor_best,
        &mut raw_states,
    );

    let mut states = Vec::with_capacity(n);
    let mut helix_cnt = 0usize;
    let mut sheet_cnt = 0usize;
    let mut coil_cnt = 0usize;
    for raw in raw_states {
        let ss = raw.into_secondary_structure();
        match ss {
            SecondaryStructure::Helix => helix_cnt += 1,
            SecondaryStructure::Sheet => sheet_cnt += 1,
            SecondaryStructure::Turn | SecondaryStructure::Loop => coil_cnt += 1,
        }
        states.push(ss);
    }
    let inv_n = 100.0 / (n as f32);
    let dssp = DsspAssignment {
        states,
        helix_pct: (helix_cnt as f32) * inv_n,
        sheet_pct: (sheet_cnt as f32) * inv_n,
        coil_pct: (coil_cnt as f32) * inv_n,
    };
    (dssp, donor_best, acceptor_best)
}

/// Computes exact runtime Kabsch–Sander (1983) electrostatic H-bond secondary structure across
/// `atoms` with optional sequence `residues` (for exact Proline amide-H exclusion) and polymer
/// `gap_runs` (`CaBlockAabb` $9.0\text{ \AA}$ $O(N)$-expected network).
#[must_use]
pub fn compute_dssp_secondary_structure_with_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    gap_runs: &[PolymerGapRun],
) -> DsspAssignment {
    run_dssp_core(atoms, residues, gap_runs).0
}

/// Computes both Kabsch–Sander DSSP secondary structure and per-residue backbone donor/acceptor
/// H-bond counts (`0..=2` each) in a single electrostatic pass.
///
/// Passing `residues = None` runs strictly sequence-free backbone-only Kabsch–Sander assignment
/// (invariant to wild-type Proline identity).
#[must_use]
pub fn compute_dssp_with_hbonds_and_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    gap_runs: &[PolymerGapRun],
) -> DsspHBondAssignment {
    let (dssp, donor_best, acceptor_best) = run_dssp_core(atoms, residues, gap_runs);
    let hbond_counts = donor_best
        .iter()
        .zip(acceptor_best.iter())
        .map(|(don, acc)| DsspHBondCounts {
            donor: count_occupied_hbond_slots(don),
            acceptor: count_occupied_hbond_slots(acc),
        })
        .collect();
    DsspHBondAssignment { dssp, hbond_counts }
}

/// Convenience wrapper over [`compute_dssp_with_hbonds_and_gaps`] for gap-free chains.
#[inline]
#[must_use]
pub fn compute_dssp_with_hbonds(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
) -> DsspHBondAssignment {
    compute_dssp_with_hbonds_and_gaps(atoms, residues, &[])
}

/// Convenience wrapper over [`compute_dssp_secondary_structure_with_gaps`] for gap-free chains.
#[inline]
#[must_use]
pub fn compute_dssp_secondary_structure(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
) -> DsspAssignment {
    compute_dssp_secondary_structure_with_gaps(atoms, residues, &[])
}

/// Computes per-residue contiguous Kabsch–Sander DSSP coil (`Turn | Loop`) run lengths across
/// `atoms` with native-template Proline exclusion (`residues`) and `PolymerGapRun` / physical
/// peptide-break splitting (`ESCOTT` long-coil fallback, Tekpinar et al. 2024;
/// `INV-3D-ESCOTT-PATCH-CV-1`).
#[must_use]
pub fn compute_dssp_coil_run_lengths_with_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    gap_runs: &[PolymerGapRun],
) -> Vec<u16> {
    if atoms.is_empty() {
        return Vec::new();
    }
    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, residues, gap_runs);
    dssp.coil_run_lengths(atoms, gap_runs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::synthesize_ideal_backbone;
    use core::f32::consts::PI;

    #[test]
    fn test_dssp_ideal_alpha_helix_and_proline_break() {
        let deg = PI / 180.0;
        let seq = vec![Residue::A; 14];
        let angles = vec![(-57.0 * deg, -47.0 * deg, PI); 14];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let dssp = compute_dssp_secondary_structure(&atoms, Some(&seq));
        assert_eq!(dssp.states.len(), 14);
        // Interior 1..=12 are canonical H; termini 0 and 13 are Turn/Loop.
        for idx in 1..=12 {
            assert_eq!(
                dssp.states[idx],
                SecondaryStructure::Helix,
                "ideal alpha-helix residue {idx} must be Helix"
            );
            assert!(dssp.is_core(idx));
        }
        assert!(dssp.helix_pct > 80.0);
        assert!((dssp.helix_pct + dssp.sheet_pct + dssp.coil_pct - 100.0).abs() < 1e-3);

        // Inserting three consecutive Prolines at 6, 7, 8 removes donor H_6, H_7, H_8, breaking
        // consecutive 4-turns (2->6, 3->7, 4->8) and opening a non-helical break at index 5.
        let mut pro_seq = seq;
        pro_seq[6] = Residue::P;
        pro_seq[7] = Residue::P;
        pro_seq[8] = Residue::P;
        let dssp_pro = compute_dssp_secondary_structure(&atoms, Some(&pro_seq));
        assert!(
            dssp_pro.helix_pct < dssp.helix_pct,
            "Proline triplet must reduce DSSP helix assignment: {} vs {}",
            dssp_pro.helix_pct,
            dssp.helix_pct
        );
        assert_ne!(dssp_pro.states[5], SecondaryStructure::Helix);
    }

    #[test]
    fn test_dssp_paired_antiparallel_beta_sheet_vs_isolated_strand() {
        use crate::math::cross;

        let deg = PI / 180.0;
        let strand_seq = vec![Residue::V; 7];
        let angles = vec![(-135.0 * deg, 135.0 * deg, PI); 7];
        let strand1 = synthesize_ideal_backbone(&strand_seq, &angles);
        let dssp_single = compute_dssp_secondary_structure(&strand1, Some(&strand_seq));
        assert!(
            dssp_single
                .states
                .iter()
                .all(|&s| s == SecondaryStructure::Loop),
            "isolated single strand must have zero Sheet assignments: {:?}",
            dssp_single.states
        );

        // Build a rigid-body antiparallel partner strand via a 180-deg rotation about the sheet
        // normal w = u x v (preserving L-chirality while reversing strand axis u and flipping
        // carbonyl/amide dipole axis v face-to-face across a 4.8 A inter-strand Ca spacing).
        let u = normalize(sub(strand1[6].ca, strand1[0].ca));
        let co = sub(strand1[2].o, strand1[2].c);
        let proj = dot(co, u);
        let v = normalize([
            co[0] - proj * u[0],
            co[1] - proj * u[1],
            co[2] - proj * u[2],
        ]);
        let w = normalize(cross(u, v));
        let mid_ca = [
            f32::midpoint(strand1[0].ca[0], strand1[6].ca[0]),
            f32::midpoint(strand1[0].ca[1], strand1[6].ca[1]),
            f32::midpoint(strand1[0].ca[2], strand1[6].ca[2]),
        ];
        let origin = [
            2.4_f32.mul_add(v[0], mid_ca[0]),
            2.4_f32.mul_add(v[1], mid_ca[1]),
            2.4_f32.mul_add(v[2], mid_ca[2]),
        ];
        let mut paired = strand1.clone();
        for mut at in strand1 {
            for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
                let d = sub(*pt, origin);
                let dw2 = 2.0 * dot(d, w);
                *pt = [
                    origin[0] + dw2 * w[0] - d[0],
                    origin[1] + dw2 * w[1] - d[1],
                    origin[2] + dw2 * w[2] - d[2],
                ];
            }
            paired.push(at);
        }
        let paired_seq = vec![Residue::V; 14];
        let gap = [PolymerGapRun::new(7, 4)];
        let dssp_sheet =
            compute_dssp_secondary_structure_with_gaps(&paired, Some(&paired_seq), &gap);
        let sheet_count = dssp_sheet
            .states
            .iter()
            .filter(|&&s| s == SecondaryStructure::Sheet)
            .count();
        assert!(
            sheet_count >= 8,
            "paired antiparallel beta-sheet must assign >= 8 Sheet residues, got {sheet_count}: {:?}",
            dssp_sheet.states
        );
    }

    #[test]
    fn test_dssp_block_aabb_parity_and_degenerate_inputs() {
        assert!(
            compute_dssp_secondary_structure(&[], None)
                .states
                .is_empty()
        );
        let deg = PI / 180.0;
        let n = 64usize; // >= CA_BLOCK_MIN_CHAIN_LEN (48)
        let seq = vec![Residue::A; n];
        let angles = vec![(-57.0 * deg, -47.0 * deg, PI); n];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let dssp = compute_dssp_secondary_structure(&atoms, Some(&seq));
        assert_eq!(dssp.states.len(), n);
        for &state in &dssp.states[1..(n - 1)] {
            assert_eq!(state, SecondaryStructure::Helix);
        }

        // Degenerate coincident/NaN coordinates must never panic or yield NaN.
        let bad = [BackboneResidueAtoms {
            n: [f32::NAN, 0.0, 0.0],
            ca: [0.0, 0.0, 0.0],
            c: [0.0, 0.0, 0.0],
            o: [0.0, 0.0, 0.0],
            cb: [0.0, 0.0, 0.0],
        }; 6];
        let bad_dssp = compute_dssp_secondary_structure(&bad, None);
        assert!(bad_dssp.helix_pct.is_finite());
        assert!(bad_dssp.sheet_pct.is_finite());
        assert!(bad_dssp.coil_pct.is_finite());
        assert!(
            bad_dssp
                .states
                .iter()
                .all(|&s| s == SecondaryStructure::Loop)
        );
    }

    #[test]
    fn test_dssp_kabsch_sander_bifurcated_hbond_helix_cap_and_36_bridge_bound() {
        // 1. Donor-only `has_hbond`: carbonyl acceptor 2 receives 3 valid H-bonds (donors 5, 6, 7),
        //    so donor 7 is outside acceptor_best[2]'s top-2 slots, yet `has_hbond(2, 7)` must be true!
        let n = 12;
        let mut donor_best = vec![[HBondSlot::EMPTY; 2]; n];
        record_top2_hbond(&mut donor_best[5], 2, -2.8);
        record_top2_hbond(&mut donor_best[6], 2, -2.5);
        record_top2_hbond(&mut donor_best[7], 2, -1.6);
        assert!(has_hbond(2, 5, &donor_best));
        assert!(has_hbond(2, 6, &donor_best));
        assert!(
            has_hbond(2, 7, &donor_best),
            "3rd donor to bifurcated carbonyl must not be vetoed by acceptor_best top-2"
        );

        // 2. All-or-nothing unassigned/same check for 3_10 (G) and pi (I) helices:
        //    Alpha-helix covers 2..=6 (consecutive 4-turns at 1 and 2).
        //    Overlapping consecutive 3-turns at 5 and 6 target span 6..=8 (overlapping H at 6),
        //    which must NOT create a 2-residue G stub at 7..=8 (they stay Turn/Loop).
        //    Meanwhile a standalone 4-residue 3_10 helix (3-turns at 10, 11, 12) assigns 11..=14 cleanly.
        let n2 = 18;
        let chain_break = vec![false; n2];
        let mut d2 = vec![[HBondSlot::EMPTY; 2]; n2];
        // Alpha-helix: 4-turns at 1->5, 2->6, 3->7 -> H over 2..=6
        record_top2_hbond(&mut d2[5], 1, -2.2);
        record_top2_hbond(&mut d2[6], 2, -2.2);
        record_top2_hbond(&mut d2[7], 3, -2.2);
        // Overlapping C-cap 3-turns at 5->8 and 6->9 -> candidate G span 6..=8 overlaps H[6]
        record_top2_hbond(&mut d2[8], 5, -1.8);
        record_top2_hbond(&mut d2[9], 6, -1.8);
        // Standalone extended 3_10 helix: 3-turns at 10->13, 11->14, 12->15 -> G over 11..=14
        record_top2_hbond(&mut d2[13], 10, -1.8);
        record_top2_hbond(&mut d2[14], 11, -1.8);
        record_top2_hbond(&mut d2[15], 12, -1.8);

        let mut raw = vec![DsspRawState::Loop; n2];
        assign_helix_pass(
            4,
            DsspRawState::AlphaHelix,
            HelixSpanPolicy::Unconditional,
            &chain_break,
            &d2,
            &mut raw,
        );
        assign_helix_pass(
            3,
            DsspRawState::Helix310,
            HelixSpanPolicy::RequireUnassignedOrSame,
            &chain_break,
            &d2,
            &mut raw,
        );
        for &st in &raw[2..=6] {
            assert_eq!(st, DsspRawState::AlphaHelix);
        }
        assert_eq!(raw[7], DsspRawState::Turn, "must not create G stub at 7");
        assert_eq!(raw[8], DsspRawState::Turn, "must not create G stub at 8");
        for (offset, &st) in raw[11..=14].iter().enumerate() {
            let r = 11 + offset;
            assert_eq!(
                st,
                DsspRawState::Helix310,
                "extended 4-res 3_10 helix must include residue {r}"
            );
        }

        // 3. `collect_beta_bridges` 36-candidate pigeonhole bound:
        //    Fill all 12 H-bond slots of anchors {i-1=4, i=5, i+1=6} with 12 distinct well-separated
        //    partners (yielding 36 unique candidate j values across delta in {-1, 0, +1}), placing
        //    the true antiparallel bridge partner (j = 90) in the LAST slot (candidates #34..36).
        let n3 = 100;
        let cb3 = vec![false; n3];
        let mut don3 = vec![[HBondSlot::EMPTY; 2]; n3];
        let mut acc3 = vec![[HBondSlot::EMPTY; 2]; n3];
        // Anchor 4: 4 partners (20, 25, 30, 35) -> 12 unique j candidates
        record_top2_hbond(&mut don3[4], 20, -1.0);
        record_top2_hbond(&mut don3[4], 25, -1.0);
        record_top2_hbond(&mut acc3[4], 30, -1.0);
        record_top2_hbond(&mut acc3[4], 35, -1.0);
        // Anchor 5: 4 partners (40, 45, 50, 55) -> 12 more unique j candidates (total 24!)
        record_top2_hbond(&mut don3[5], 40, -1.0);
        record_top2_hbond(&mut don3[5], 45, -1.0);
        record_top2_hbond(&mut acc3[5], 50, -1.0);
        record_top2_hbond(&mut acc3[5], 55, -1.0);
        // Anchor 6: 3 decoys (60, 65, 70) + true antiparallel pattern-2 bridge via donor 6 -> acc 89
        // and donor 91 -> acc 4 (Wait: AP2 is HB(i-1=4, j+1=91) && HB(j-1=89, i+1=6) -> don3[6] has 89,
        // don3[91] has 4!). Put 89 in the very last slot of anchor 6!
        record_top2_hbond(&mut don3[6], 60, -1.5);
        record_top2_hbond(&mut don3[6], 89, -1.0);
        record_top2_hbond(&mut acc3[6], 65, -1.0);
        record_top2_hbond(&mut acc3[6], 70, -1.0);
        record_top2_hbond(&mut don3[91], 4, -1.5);

        let bridges = collect_beta_bridges(n3, &cb3, &don3, &acc3);
        assert!(
            bridges
                .iter()
                .any(|b| b.i == 5 && b.j == 90 && b.kind == BetaBridgeKind::Antiparallel),
            "36-slot candidate buffer must capture bridge (5, 90) past old 24-slot cap: {bridges:?}"
        );
    }

    #[test]
    fn test_dssp_coil_run_lengths_helix_coil_gap_and_peptide_break_splitting() {
        let deg = PI / 180.0;
        // 1. Ideal alpha-helix: interior helix residues must report coil run length 0.
        let helix_seq = vec![Residue::A; 14];
        let helix_angles = vec![(-57.0 * deg, -47.0 * deg, PI); 14];
        let helix_atoms = synthesize_ideal_backbone(&helix_seq, &helix_angles);
        let helix_runs =
            compute_dssp_coil_run_lengths_with_gaps(&helix_atoms, Some(&helix_seq), &[]);
        assert_eq!(helix_runs.len(), 14);
        assert!(helix_runs[1..=12].iter().all(|&len| len == 0));

        // 2. Contiguous 8-aa extended coil reports 8 on every residue.
        let coil_seq = vec![Residue::A; 8];
        let coil_angles = vec![(-120.0 * deg, 120.0 * deg, PI); 8];
        let coil_atoms = synthesize_ideal_backbone(&coil_seq, &coil_angles);
        let full_runs = compute_dssp_coil_run_lengths_with_gaps(&coil_atoms, Some(&coil_seq), &[]);
        assert_eq!(full_runs, vec![8u16; 8]);

        // 3. PolymerGapRun at idx 4 splits the 8-aa coil cleanly into two 4-aa segments.
        let gap = [PolymerGapRun::new(4, 5)];
        let gap_runs = compute_dssp_coil_run_lengths_with_gaps(&coil_atoms, Some(&coil_seq), &gap);
        assert_eq!(gap_runs, vec![4u16; 8]);

        // 4. Physical peptide break (> 2.5 A C-N jump) at idx 4 also splits into two 4-aa segments.
        let mut broken_atoms = coil_atoms;
        for atom in &mut broken_atoms[4..] {
            for pt in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                pt[0] += 10.0;
            }
        }
        let break_runs =
            compute_dssp_coil_run_lengths_with_gaps(&broken_atoms, Some(&coil_seq), &[]);
        assert_eq!(break_runs, vec![4u16; 8]);
        assert!(compute_dssp_coil_run_lengths_with_gaps(&[], None, &[]).is_empty());
    }

    #[test]
    fn test_dssp_with_hbonds_single_pass_counts_and_backbone_only_proline_invariance() {
        let deg = PI / 180.0;
        let seq = vec![Residue::A; 14];
        let angles = vec![(-57.0 * deg, -47.0 * deg, PI); 14];
        let atoms = synthesize_ideal_backbone(&seq, &angles);

        let with_hb = compute_dssp_with_hbonds(&atoms, None);
        let legacy = compute_dssp_secondary_structure(&atoms, None);
        assert_eq!(with_hb.dssp, legacy);
        assert_eq!(with_hb.hbond_counts.len(), 14);
        assert!(
            with_hb
                .hbond_counts
                .iter()
                .all(|c| c.donor <= 2 && c.acceptor <= 2)
        );
        // Interior helix residues donate (i -> i-4) and accept (i -> i+4) at least 1 H-bond each.
        for (offset, counts) in with_hb.hbond_counts[4..=9].iter().enumerate() {
            let idx = 4 + offset;
            assert!(
                counts.donor >= 1 && counts.acceptor >= 1,
                "interior alpha-helix residue {idx} must have donor & acceptor H-bonds: {counts:?}"
            );
        }

        // Passing `residues = None` is strictly invariant to WT Proline identity (contrast with `Some(&pro_seq)`).
        let mut pro_seq = seq;
        pro_seq[6] = Residue::P;
        let with_pro = compute_dssp_with_hbonds(&atoms, Some(&pro_seq));
        assert_eq!(with_pro.hbond_counts[6].donor, 0);
        assert!(with_hb.hbond_counts[6].donor >= 1);
    }
}
