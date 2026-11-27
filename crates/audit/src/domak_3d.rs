//! Contiguous-Plateau Modality-Aware DOMAK 3D Multi-Globule Segmentation
//! (`Siddiqui & Barton, Protein Sci. 1995`, `RM-116` Wave 6).
//!
//! Segments unannotated multi-domain constructs (`.pdom < 2` domains) into non-overlapping
//! 1-based construct domain spans (`Pos1<Construct>`) using `CaBlockAabb`-accelerated $8.0\text{ \AA}$
//! $C_\alpha$ contact prefix sums over `PerResidue3dQuality::is_globular_structured_at` atoms
//! mapped via [`AtomConstructProjection`].

use super::chain_eval::DomainCompleteness;
use super::projection::AtomConstructProjection;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::{BackboneResidueAtoms, dist_sq};
use pvault_3d::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_3d::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};
use pvault_core::types::{
    ConstructPos0, ConstructPos1, PolymerGapRun, Residue, SecondaryStructure,
    canonicalize_polymer_gap_runs, has_gap_run_at_slice,
};
use pvault_query::service::discovery::PrecomputedCluster3d;

/// Cohesive zero-copy input bundle for [`segment_domains_domak_3d`].
#[derive(Copy, Clone)]
pub struct Domak3dInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub residues: Option<&'a [Residue]>,
    pub quality: PerResidue3dQuality<'a>,
    pub gap_runs: &'a [PolymerGapRun],
    pub atom_to_construct: &'a [Option<ConstructPos0>],
    pub construct_len: usize,
    pub construct_residues: Option<&'a [Residue]>,
}

const MIN_DOMAK_MAPPED_ATOMS: usize = 100;
const MIN_DOMAK_GLOBULE_ATOMS: usize = 40;
const DOMAK_CA_CUTOFF_A: f32 = 8.0;
const DOMAK_MIN_SEQ_SEP: usize = 5;
const DOMAK_MIN_SPLIT_SCORE: f64 = 50.0;
const DOMAK_NEAR_PEAK_FRAC: f64 = 0.98;
const DOMAK_CORE_MIN_COORD_8A: u16 = 6;
const MIN_LINKER_CONNECTOR_AA: u16 = 4;
const MAX_LINKER_CONNECTOR_AA: u16 = 60;

// Siddiqui & Barton (1995) DOMAK broken-core-contact domain-bisection thresholds (`INV-W4A-5`, `INV-W4A-6`).
const MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS: usize = 35;
const MIN_COMPLETENESS_RETAINED_ATOMS: usize = 20;
const MIN_COMPLETENESS_MISSING_ATOMS: usize = 15;
const MIN_DOMAIN_RETAINED_ATOMS: usize = 15;
const MAX_TRUNCATED_DOMAIN_COV_PCT: u8 = 85;
const MIN_DOMAIN_NATIVE_INTRA_CONTACTS: u32 = 25;
const MIN_BROKEN_NATIVE_CONTACTS: u32 = 15;
const MIN_BROKEN_RETAINED_CONTACT_FRAC: f64 = 0.20;
const MIN_BROKEN_INTRA_CONTACT_FRAC: f64 = 0.12;
// Secondary-structure core-element severance gate (`P0-3b`): catches deep single-globule chops
// (e.g., T4L 1..125 excising two C-terminal alpha-helices, SV = 3.94 << 50.0, 34 broken contacts)
// strictly when SV < 15.0 (well inside a single autonomous domain) and >= 20 excised DSSP
// Helix/Sheet residues span >= 2 contiguous SS elements (>= 4 aa each).
const SS_CORE_SEVERANCE_MAX_SPLIT_SCORE: f64 = 15.0;
const SS_CORE_SEVERANCE_MIN_BROKEN_CONTACTS: u32 = 20;
const SS_CORE_SEVERANCE_MIN_BROKEN_RET_FRAC: f64 = 0.14;
const SS_CORE_SEVERANCE_MIN_MISSING_SS_RESIDUES: usize = 20;
const SS_CORE_SEVERANCE_MIN_ELEMENT_LEN: usize = 4;
const SS_CORE_SEVERANCE_MIN_ELEMENTS: usize = 2;
// Internal buried SS-core deletion gate (e.g. GFP 12-aa buried beta-strand deletion against an
// experimental 3D template on a singleton MSA clade): strictly requires a contiguous excised
// interior run (>= 8 aa) containing >= 6 DSSP Helix/Sheet residues (with >= 1 element >= 4 aa),
// flanked by >= 15 retained globular atoms on BOTH sides inside the same DOMAK domain, severing
// >= 18 native Cα <= 8 Å contacts at >= 1.5 contacts/aa.
const INTERNAL_CORE_DEL_MIN_MISSING_ATOMS: usize = 8;
const INTERNAL_CORE_DEL_MIN_SS_RESIDUES: usize = 6;
const INTERNAL_CORE_DEL_MIN_FLANK_RETAINED: usize = 15;
const INTERNAL_CORE_DEL_MIN_BROKEN_CONTACTS: u32 = 18;
const INTERNAL_CORE_DEL_MIN_TEMPLATE_ID_PCT: usize = 85;

#[derive(Copy, Clone)]
struct MappedGlobularAtom {
    ca: [f32; 3],
    construct_pos1: ConstructPos1,
    polymer_pos1: u32,
    ss: SecondaryStructure,
    preceded_by_gap: bool,
}

impl MappedGlobularAtom {
    #[inline]
    const fn is_ss_core(self) -> bool {
        matches!(
            self.ss,
            SecondaryStructure::Helix | SecondaryStructure::Sheet
        )
    }
}

#[derive(Copy, Clone)]
struct CandidateDomakCut {
    cut_idx: usize,
    peak_score: f64,
}

/// Segments a construct into $\ge 2$ ordered 1-based domain spans (`[start_1based, end_1based]`)
/// via contiguous-plateau DOMAK $C_\alpha$ contact profiling (`Siddiqui & Barton, 1995`) with
/// Kabsch–Sander DSSP secondary-structure element non-splitting.
/// Returns `Vec::new()` (abstaining cleanly) whenever `< 2` domains qualify.
#[must_use]
pub fn segment_domains_domak_3d(input: &Domak3dInput<'_>) -> Vec<[u16; 2]> {
    let mapped = collect_mapped_globular_atoms(input);
    let n = mapped.len();
    if n < MIN_DOMAK_MAPPED_ATOMS {
        return Vec::new();
    }
    let (coord_8a, contact_pairs) = compute_domak_contact_pairs_and_coord(&mapped);
    if contact_pairs.is_empty() {
        return Vec::new();
    }
    let cuts = select_recursive_domak_cuts(&mapped, &contact_pairs);
    if cuts.is_empty() {
        return Vec::new();
    }
    project_domak_cuts_to_construct_domains(&mapped, &coord_8a, &cuts, input.construct_len)
}

/// Segments a construct into $\ge 2$ ordered 1-based domain spans (`[start_1based, end_1based]`)
/// via contiguous-plateau DOMAK $C_\alpha$ contact profiling when `.pdom` annotations are absent.
/// Returns `Vec::new()` (abstaining cleanly) whenever `< 2` domains qualify.
#[must_use]
pub(super) fn segment_construct_domains_domak_3d(
    p3d_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_len: usize,
) -> Vec<[u16; 2]> {
    let active_res = p3d_ctx.active_3d_residues();
    let residues = (active_res.len() == p3d_ctx.atoms0.len()).then_some(active_res);
    segment_domains_domak_3d(&Domak3dInput {
        atoms: &p3d_ctx.atoms0,
        residues,
        quality: p3d_ctx.quality_track(),
        gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
        atom_to_construct: &proj.atom_to_construct,
        construct_len,
        construct_residues: None,
    })
}

#[derive(Copy, Clone)]
struct TemplateGlobularAtom {
    ca: [f32; 3],
    template_pos1: ConstructPos1,
    polymer_pos1: u32,
    ss: SecondaryStructure,
    construct_pos0: Option<ConstructPos0>,
    preceded_by_gap: bool,
}

impl TemplateGlobularAtom {
    #[inline]
    const fn is_retained(self) -> bool {
        self.construct_pos0.is_some()
    }

    #[inline]
    const fn to_mapped(self) -> MappedGlobularAtom {
        MappedGlobularAtom {
            ca: self.ca,
            construct_pos1: self.template_pos1,
            polymer_pos1: self.polymer_pos1,
            ss: self.ss,
            preceded_by_gap: self.preceded_by_gap,
        }
    }
}

/// Advances a monotonic cursor over canonicalized `gaps` to `a_idx`, accumulating cumulative
/// `gap_len` into `cum_gap` (in `u32` so extreme gap sums never saturate at `u16::MAX`) and
/// returning `(polymer_pos1, preceded_by_gap)`.
#[inline]
fn advance_polymer_pos1(
    gaps: &[PolymerGapRun],
    gap_cursor: &mut usize,
    cum_gap: &mut u32,
    a_idx: usize,
) -> (u32, bool) {
    while *gap_cursor < gaps.len() && usize::from(gaps[*gap_cursor].atom_idx) < a_idx {
        *cum_gap = cum_gap.saturating_add(u32::from(gaps[*gap_cursor].missing_residues));
        *gap_cursor += 1;
    }
    let mut preceded_by_gap = false;
    while *gap_cursor < gaps.len() && usize::from(gaps[*gap_cursor].atom_idx) == a_idx {
        *cum_gap = cum_gap.saturating_add(u32::from(gaps[*gap_cursor].missing_residues));
        preceded_by_gap = true;
        *gap_cursor += 1;
    }
    let polymer_pos1 = u32::try_from(a_idx.saturating_add(1))
        .unwrap_or(u32::MAX)
        .saturating_add(*cum_gap);
    (polymer_pos1, preceded_by_gap)
}

struct CollectedTemplateGlobularAtoms {
    atoms: Vec<TemplateGlobularAtom>,
    retained_count: usize,
    missing_count: usize,
    is_high_identity_template: bool,
}

struct GlobularPrescanSummary {
    retained_count: usize,
    missing_count: usize,
    is_high_identity_template: bool,
    has_candidate_internal_core_del: bool,
}

fn prescan_template_globular_atoms(
    input: &Domak3dInput<'_>,
    exp_z: Option<&[f32]>,
    gaps: &[PolymerGapRun],
) -> GlobularPrescanSummary {
    let mut retained_count = 0usize;
    let mut missing_count = 0usize;
    let mut mapped_id_total = 0usize;
    let mut mapped_id_exact = 0usize;
    let mut cur_missing_run = 0usize;
    let mut retained_before_run = 0usize;
    let mut best_internal_missing_run = 0usize;
    let mut pending_internal_run = 0usize;
    let mut retained_after_pending = 0usize;
    for (a_idx, atom) in input.atoms.iter().enumerate() {
        let gap_here = has_gap_run_at_slice(gaps, a_idx);
        if !atom.ca.iter().all(|c| c.is_finite())
            || !input.quality.is_globular_structured_at(exp_z, a_idx)
        {
            cur_missing_run = 0;
            continue;
        }
        let mapped_c0 = input
            .atom_to_construct
            .get(a_idx)
            .copied()
            .flatten()
            .filter(|c0| c0.as_usize() < input.construct_len);
        if let Some(c0) = mapped_c0 {
            if let (Some(t_res), Some(q_res)) = (input.residues, input.construct_residues)
                && let (Some(&ta), Some(&qa)) = (t_res.get(a_idx), q_res.get(c0.as_usize()))
            {
                mapped_id_total += 1;
                if ta == qa {
                    mapped_id_exact += 1;
                }
            }
            // Allow a flanking crystal gap immediately after the excised run (at this retained
            // closing anchor), while internal gaps inside the missing run are still broken below.
            if cur_missing_run >= INTERNAL_CORE_DEL_MIN_MISSING_ATOMS
                && retained_before_run >= INTERNAL_CORE_DEL_MIN_FLANK_RETAINED
            {
                pending_internal_run = pending_internal_run.max(cur_missing_run);
                retained_after_pending = 0;
            }
            cur_missing_run = 0;
            retained_count += 1;
            if pending_internal_run > 0 {
                retained_after_pending += 1;
                if retained_after_pending >= INTERNAL_CORE_DEL_MIN_FLANK_RETAINED {
                    best_internal_missing_run = best_internal_missing_run.max(pending_internal_run);
                }
            }
        } else {
            if gap_here {
                cur_missing_run = 0;
            }
            if cur_missing_run == 0 {
                retained_before_run = retained_count;
            }
            cur_missing_run += 1;
            missing_count += 1;
        }
    }
    let is_high_identity_template = mapped_id_total > 0
        && mapped_id_exact.saturating_mul(100)
            >= mapped_id_total.saturating_mul(INTERNAL_CORE_DEL_MIN_TEMPLATE_ID_PCT);
    GlobularPrescanSummary {
        retained_count,
        missing_count,
        is_high_identity_template,
        has_candidate_internal_core_del: is_high_identity_template
            && best_internal_missing_run >= INTERNAL_CORE_DEL_MIN_MISSING_ATOMS,
    }
}

fn collect_template_globular_atoms(input: &Domak3dInput<'_>) -> CollectedTemplateGlobularAtoms {
    let empty = |retained_count, missing_count| CollectedTemplateGlobularAtoms {
        atoms: Vec::new(),
        retained_count,
        missing_count,
        is_high_identity_template: false,
    };
    let atoms = input.atoms;
    let n_atoms = atoms.len();
    if n_atoms < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS || input.construct_len == 0 {
        return empty(0, 0);
    }
    let quality = input.quality;
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n_atoms))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let canon_gaps = canonicalize_polymer_gap_runs(input.gap_runs, n_atoms);
    let gaps = canon_gaps.as_ref();

    // Zero-contact O(N_atoms) fast pre-scan (`INV-W4A-5`).
    let scan = prescan_template_globular_atoms(input, exp_z.as_deref(), gaps);
    let total_glob = scan.retained_count + scan.missing_count;
    if total_glob < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS
        || scan.retained_count < MIN_COMPLETENESS_RETAINED_ATOMS
        || (scan.missing_count < MIN_COMPLETENESS_MISSING_ATOMS
            && !scan.has_candidate_internal_core_del)
    {
        return empty(scan.retained_count, scan.missing_count);
    }

    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, input.residues, gaps);
    let mut out = Vec::with_capacity(total_glob);
    let mut gap_cursor = 0usize;
    let mut cum_gap = 0u32;
    for (a_idx, atom) in atoms.iter().enumerate() {
        let (polymer_pos1, preceded_by_gap) =
            advance_polymer_pos1(gaps, &mut gap_cursor, &mut cum_gap, a_idx);
        if !atom.ca.iter().all(|c| c.is_finite())
            || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
        {
            continue;
        }
        let Some(tpos1) = ConstructPos1::try_from_usize(a_idx + 1) else {
            continue;
        };
        let construct_pos0 = input
            .atom_to_construct
            .get(a_idx)
            .copied()
            .flatten()
            .filter(|c0| c0.as_usize() < input.construct_len);
        let ss = dssp
            .states
            .get(a_idx)
            .copied()
            .unwrap_or(SecondaryStructure::Loop);
        out.push(TemplateGlobularAtom {
            ca: atom.ca,
            template_pos1: tpos1,
            polymer_pos1,
            ss,
            construct_pos0,
            preceded_by_gap,
        });
    }
    CollectedTemplateGlobularAtoms {
        atoms: out,
        retained_count: scan.retained_count,
        missing_count: scan.missing_count,
        is_high_identity_template: scan.is_high_identity_template,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "aligned_domain_cov_pct is clamped to 0..=100; contact counts are clamped via u16::try_from"
)]
fn evaluate_single_template_domain_truncation(
    dom_atoms: &[TemplateGlobularAtom],
    dom_lo: usize,
    dom_hi: usize,
    contact_pairs: &[(usize, usize)],
    is_high_identity_template: bool,
) -> Option<DomainCompleteness> {
    let dom_len = dom_hi.saturating_sub(dom_lo);
    if dom_len < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS {
        return None;
    }
    let retained_n = dom_atoms[dom_lo..dom_hi]
        .iter()
        .filter(|a| a.is_retained())
        .count();
    let missing_n = dom_len.saturating_sub(retained_n);
    if retained_n < MIN_DOMAIN_RETAINED_ATOMS || missing_n < INTERNAL_CORE_DEL_MIN_MISSING_ATOMS {
        return None;
    }
    let cov_pct = ((retained_n.saturating_mul(100)) / dom_len.max(1)).min(100) as u8;

    let mut intra_rr = 0u32;
    let mut intra_mm = 0u32;
    let mut broken_rm = 0u32;
    for &(i, j) in contact_pairs {
        if i < dom_lo || j >= dom_hi {
            continue;
        }
        match (dom_atoms[i].is_retained(), dom_atoms[j].is_retained()) {
            (true, true) => intra_rr = intra_rr.saturating_add(1),
            (false, false) => intra_mm = intra_mm.saturating_add(1),
            _ => broken_rm = broken_rm.saturating_add(1),
        }
    }
    let native_intra = intra_rr.saturating_add(intra_mm).saturating_add(broken_rm);
    if native_intra < MIN_DOMAIN_NATIVE_INTRA_CONTACTS || broken_rm < MIN_BROKEN_NATIVE_CONTACTS {
        return None;
    }
    let eff_rm = f64::from(broken_rm.max(1));
    let split_value = (f64::from(intra_rr) * f64::from(intra_mm)) / (eff_rm * eff_rm);
    if split_value >= DOMAK_MIN_SPLIT_SCORE {
        return None;
    }
    if missing_n >= MIN_COMPLETENESS_MISSING_ATOMS && cov_pct <= MAX_TRUNCATED_DOMAIN_COV_PCT {
        let retained_denom = f64::from(intra_rr.saturating_add(broken_rm).max(1));
        let broken_ret_frac = f64::from(broken_rm) / retained_denom;
        let broken_intra_frac = f64::from(broken_rm) / f64::from(native_intra.max(1));
        let passes_primary_contact_gate = broken_ret_frac >= MIN_BROKEN_RETAINED_CONTACT_FRAC
            && broken_intra_frac >= MIN_BROKEN_INTRA_CONTACT_FRAC;
        let passes_ss_core_severance = split_value < SS_CORE_SEVERANCE_MAX_SPLIT_SCORE
            && broken_rm >= SS_CORE_SEVERANCE_MIN_BROKEN_CONTACTS
            && broken_ret_frac >= SS_CORE_SEVERANCE_MIN_BROKEN_RET_FRAC
            && broken_intra_frac >= MIN_BROKEN_INTRA_CONTACT_FRAC
            && excised_domain_severs_multiple_ss_elements(&dom_atoms[dom_lo..dom_hi]);
        if passes_primary_contact_gate || passes_ss_core_severance {
            return Some(DomainCompleteness::TruncatedFold {
                broken_native_contacts: u16::try_from(broken_rm).unwrap_or(u16::MAX),
                native_intra_contacts: u16::try_from(native_intra).unwrap_or(u16::MAX),
                aligned_domain_cov_pct: cov_pct,
            });
        }
    }
    if is_high_identity_template
        && let Some(broken_run) =
            excised_domain_severs_internal_buried_ss_core(dom_atoms, dom_lo, dom_hi, contact_pairs)
    {
        return Some(DomainCompleteness::TruncatedFold {
            broken_native_contacts: u16::try_from(broken_run).unwrap_or(u16::MAX),
            native_intra_contacts: u16::try_from(native_intra).unwrap_or(u16::MAX),
            aligned_domain_cov_pct: cov_pct,
        });
    }
    None
}

fn internal_core_del_run_has_ss_support(run_atoms: &[TemplateGlobularAtom]) -> bool {
    let mut total_ss = 0usize;
    let mut max_ss_run = 0usize;
    let mut cur_ss: Option<SecondaryStructure> = None;
    let mut cur_len = 0usize;
    for atom in run_atoms {
        let ss_opt = matches!(
            atom.ss,
            SecondaryStructure::Helix | SecondaryStructure::Sheet
        )
        .then_some(atom.ss);
        if ss_opt.is_some() {
            total_ss += 1;
        }
        if ss_opt.is_some() && ss_opt == cur_ss {
            cur_len += 1;
        } else {
            cur_ss = ss_opt;
            cur_len = usize::from(ss_opt.is_some());
        }
        max_ss_run = max_ss_run.max(cur_len);
    }
    total_ss >= INTERNAL_CORE_DEL_MIN_SS_RESIDUES && max_ss_run >= SS_CORE_SEVERANCE_MIN_ELEMENT_LEN
}

fn count_broken_run_contacts(
    dom_atoms: &[TemplateGlobularAtom],
    dom_lo: usize,
    dom_hi: usize,
    run_lo: usize,
    run_hi: usize,
    contact_pairs: &[(usize, usize)],
) -> u32 {
    let mut broken_run = 0u32;
    for &(i, j) in contact_pairs {
        if i < dom_lo || j >= dom_hi {
            continue;
        }
        let i_in_run = i >= run_lo && i < run_hi;
        let j_in_run = j >= run_lo && j < run_hi;
        if (i_in_run && dom_atoms[j].is_retained()) || (j_in_run && dom_atoms[i].is_retained()) {
            broken_run = broken_run.saturating_add(1);
        }
    }
    broken_run
}

/// Detects a strictly interior buried secondary-structure core deletion (e.g., an internal 12-aa
/// β-strand excision in GFP on a singleton MSA clade) against a high-identity (`>= 85%`) template
/// inside a single DOMAK domain (`SV < 50.0`): requires a contiguous, gap-free excised (`!is_retained`)
/// run (`>= 8 aa`) with an actual net construct deletion (`t_span - q_span >= 8`), containing `>= 6`
/// DSSP `Helix`/`Sheet` residues (with at least one `>= 4 aa` element), flanked inside the same
/// domain by `>= 15` retained globular atoms on BOTH N- and C-sides, and severing `>= 18` native
/// intra-domain $C_\alpha \le 8.0\text{ \AA}$ contacts (`>= 1.5` broken contacts per excised atom).
fn excised_domain_severs_internal_buried_ss_core(
    dom_atoms: &[TemplateGlobularAtom],
    dom_lo: usize,
    dom_hi: usize,
    contact_pairs: &[(usize, usize)],
) -> Option<u32> {
    let mut best_broken = 0u32;
    let mut idx = dom_lo;
    while idx < dom_hi {
        if dom_atoms[idx].is_retained() {
            idx += 1;
            continue;
        }
        let run_lo = idx;
        idx += 1;
        while idx < dom_hi
            && !dom_atoms[idx].is_retained()
            && !dom_atoms[idx].preceded_by_gap
            && dom_atoms[idx].template_pos1.get() == dom_atoms[idx - 1].template_pos1.get() + 1
        {
            idx += 1;
        }
        let run_hi = idx;
        let run_len = run_hi - run_lo;
        if run_len < INTERNAL_CORE_DEL_MIN_MISSING_ATOMS || run_lo == dom_lo || run_hi >= dom_hi {
            continue;
        }
        let (Some(q_prev), Some(q_next)) = (
            dom_atoms[run_lo - 1].construct_pos0,
            dom_atoms[run_hi].construct_pos0,
        ) else {
            continue;
        };
        if dom_atoms[run_lo].template_pos1.get() != dom_atoms[run_lo - 1].template_pos1.get() + 1
            || dom_atoms[run_hi].template_pos1.get()
                != dom_atoms[run_hi - 1].template_pos1.get() + 1
            || q_next.as_usize() <= q_prev.as_usize()
        {
            continue;
        }
        let t_atom_span = usize::from(
            dom_atoms[run_hi]
                .template_pos1
                .get()
                .saturating_sub(dom_atoms[run_lo - 1].template_pos1.get()),
        );
        let t_polymer_span = usize::try_from(
            dom_atoms[run_hi]
                .polymer_pos1
                .saturating_sub(dom_atoms[run_lo - 1].polymer_pos1),
        )
        .unwrap_or(usize::MAX);
        let flanking_gap_len = t_polymer_span.saturating_sub(t_atom_span);
        let q_span = q_next.as_usize() - q_prev.as_usize();
        // Two-regime dimensionally homogeneous net-deletion bound:
        // - Small flanking crystal gap (< 8 aa): polymer span detects genuine core deletions even
        //   when the construct retains the flanking loop, while never false-positiving on a deleted
        //   small gap next to a same-length divergent strand (t_polymer_span - q_span == G < 8).
        // - Large flanking crystal gap (>= 8 aa): conservative atom-span bound prevents false
        //   positives on deleted large crystal gaps while still catching joint gap + core excisions.
        let effective_t_span = if flanking_gap_len < INTERNAL_CORE_DEL_MIN_MISSING_ATOMS {
            t_polymer_span
        } else {
            t_atom_span
        };
        if effective_t_span < q_span.saturating_add(INTERNAL_CORE_DEL_MIN_MISSING_ATOMS) {
            continue;
        }
        let ret_before = dom_atoms[dom_lo..run_lo]
            .iter()
            .filter(|a| a.is_retained())
            .count();
        let ret_after = dom_atoms[run_hi..dom_hi]
            .iter()
            .filter(|a| a.is_retained())
            .count();
        if ret_before < INTERNAL_CORE_DEL_MIN_FLANK_RETAINED
            || ret_after < INTERNAL_CORE_DEL_MIN_FLANK_RETAINED
            || !internal_core_del_run_has_ss_support(&dom_atoms[run_lo..run_hi])
        {
            continue;
        }
        let broken_run =
            count_broken_run_contacts(dom_atoms, dom_lo, dom_hi, run_lo, run_hi, contact_pairs);
        if broken_run >= INTERNAL_CORE_DEL_MIN_BROKEN_CONTACTS
            && usize::try_from(broken_run)
                .unwrap_or(usize::MAX)
                .saturating_mul(2)
                >= run_len.saturating_mul(3)
        {
            best_broken = best_broken.max(broken_run);
        }
    }
    (best_broken >= INTERNAL_CORE_DEL_MIN_BROKEN_CONTACTS).then_some(best_broken)
}

/// Returns `true` iff the excised (`!is_retained`) portion of a single DOMAK domain removes at least
/// `SS_CORE_SEVERANCE_MIN_MISSING_SS_RESIDUES` (`20 aa`) of DSSP Helix/Sheet residues spanning at
/// least `SS_CORE_SEVERANCE_MIN_ELEMENTS` (`2`) distinct contiguous secondary-structure elements
/// (`>= 4 aa` each, `P0-3b`).
fn excised_domain_severs_multiple_ss_elements(domain_atoms: &[TemplateGlobularAtom]) -> bool {
    let mut missing_ss_residues = 0usize;
    let mut missing_ss_elements = 0usize;
    let mut run_ss: Option<SecondaryStructure> = None;
    let mut run_len = 0usize;
    let mut prev_tpos1: Option<u16> = None;
    for atom in domain_atoms {
        let contiguous_from_prev = !atom.preceded_by_gap
            && prev_tpos1.is_some_and(|p| atom.template_pos1.get() == p.saturating_add(1));
        let is_ss = matches!(
            atom.ss,
            SecondaryStructure::Helix | SecondaryStructure::Sheet
        );
        let cur_ss = (!atom.is_retained() && is_ss).then_some(atom.ss);
        if cur_ss.is_some() {
            missing_ss_residues += 1;
        }
        match (run_ss, cur_ss) {
            (Some(prev), Some(cur)) if prev == cur && contiguous_from_prev => {
                run_len += 1;
            }
            (_, cur) => {
                if run_len >= SS_CORE_SEVERANCE_MIN_ELEMENT_LEN {
                    missing_ss_elements += 1;
                }
                run_ss = cur;
                run_len = usize::from(cur.is_some());
            }
        }
        prev_tpos1 = Some(atom.template_pos1.get());
    }
    if run_len >= SS_CORE_SEVERANCE_MIN_ELEMENT_LEN {
        missing_ss_elements += 1;
    }
    missing_ss_residues >= SS_CORE_SEVERANCE_MIN_MISSING_SS_RESIDUES
        && missing_ss_elements >= SS_CORE_SEVERANCE_MIN_ELEMENTS
}

/// Evaluates 3D DOMAK intra-domain $C_\alpha \le 8.0\text{ \AA}$ contact completeness
/// (`Siddiqui & Barton 1995`; `INV-W4A-5`, `INV-W4A-6`), distinguishing a true hydrophobic-core
/// bisection (e.g., half-GFP or half-Ubiquitin) from an intact domain, an autonomous multi-domain
/// crop (`SV >= 50.0`), or a disordered tail trim.
#[must_use]
pub(crate) fn evaluate_domain_completeness_domak_3d(
    input: &Domak3dInput<'_>,
) -> DomainCompleteness {
    let CollectedTemplateGlobularAtoms {
        atoms: dom_atoms,
        retained_count,
        missing_count,
        is_high_identity_template,
    } = collect_template_globular_atoms(input);
    let total_glob = retained_count + missing_count;
    if total_glob < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS
        || retained_count < MIN_COMPLETENESS_RETAINED_ATOMS
    {
        return DomainCompleteness::NotApplicable;
    }
    if missing_count < INTERNAL_CORE_DEL_MIN_MISSING_ATOMS || dom_atoms.is_empty() {
        return DomainCompleteness::Complete;
    }

    let mapped: Vec<MappedGlobularAtom> = dom_atoms
        .iter()
        .copied()
        .map(TemplateGlobularAtom::to_mapped)
        .collect();
    let (_, contact_pairs) = compute_domak_contact_pairs_and_coord(&mapped);
    if contact_pairs.is_empty() {
        return DomainCompleteness::Complete;
    }

    // Segment the full template into autonomous contiguous DOMAK domains before testing each
    // domain's `(R_d, M_d)` bipartition so clean single-domain crops of multi-domain templates
    // never false-positive (`INV-W4A-6`).
    let cuts = if mapped.len() >= MIN_DOMAK_MAPPED_ATOMS {
        select_recursive_domak_cuts(&mapped, &contact_pairs)
    } else {
        Vec::new()
    };

    let mut worst: Option<DomainCompleteness> = None;
    let mut seg_start = 0usize;
    for &cut in cuts.iter().chain(std::iter::once(&dom_atoms.len())) {
        if let Some(trunc) = evaluate_single_template_domain_truncation(
            &dom_atoms,
            seg_start,
            cut,
            &contact_pairs,
            is_high_identity_template,
        ) {
            let replace = match (worst, trunc) {
                (None, _) => true,
                (
                    Some(DomainCompleteness::TruncatedFold {
                        broken_native_contacts: prev_b,
                        aligned_domain_cov_pct: prev_cov,
                        ..
                    }),
                    DomainCompleteness::TruncatedFold {
                        broken_native_contacts: cur_b,
                        aligned_domain_cov_pct: cur_cov,
                        ..
                    },
                ) => cur_b > prev_b || (cur_b == prev_b && cur_cov < prev_cov),
                _ => false,
            };
            if replace {
                worst = Some(trunc);
            }
        }
        seg_start = cut;
    }
    worst.unwrap_or(DomainCompleteness::Complete)
}

/// Evaluates [`DomainCompleteness`] on a resolved [`PrecomputedCluster3d`] template and its
/// [`AtomConstructProjection`] (`INV-W4A-5`, `INV-W4A-6`).
#[must_use]
pub(crate) fn evaluate_construct_domain_completeness_domak_3d(
    p3d_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_residues: &[Residue],
) -> DomainCompleteness {
    let active_res = p3d_ctx.active_3d_residues();
    let residues = (active_res.len() == p3d_ctx.atoms0.len()).then_some(active_res);
    evaluate_domain_completeness_domak_3d(&Domak3dInput {
        atoms: &p3d_ctx.atoms0,
        residues,
        quality: p3d_ctx.quality_track(),
        gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
        atom_to_construct: &proj.atom_to_construct,
        construct_len: construct_residues.len(),
        construct_residues: Some(construct_residues),
    })
}

fn collect_mapped_globular_atoms(input: &Domak3dInput<'_>) -> Vec<MappedGlobularAtom> {
    let atoms: &[BackboneResidueAtoms] = input.atoms;
    let construct_len = input.construct_len;
    let n_atoms = atoms.len();
    if n_atoms < MIN_DOMAK_MAPPED_ATOMS || construct_len < MIN_DOMAK_MAPPED_ATOMS {
        return Vec::new();
    }
    let quality = input.quality;
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n_atoms))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let canon_gaps = canonicalize_polymer_gap_runs(input.gap_runs, n_atoms);
    let gaps = canon_gaps.as_ref();
    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, input.residues, gaps);

    let mut out = Vec::with_capacity(n_atoms);
    let mut prev_c1 = 0u16;
    let mut gap_cursor = 0usize;
    let mut cum_gap = 0u32;
    for (a_idx, atom) in atoms.iter().enumerate() {
        let (polymer_pos1, preceded_by_gap) =
            advance_polymer_pos1(gaps, &mut gap_cursor, &mut cum_gap, a_idx);
        if !atom.ca.iter().all(|c| c.is_finite())
            || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
        {
            continue;
        }
        let Some(c0) = input
            .atom_to_construct
            .get(a_idx)
            .copied()
            .flatten()
            .map(ConstructPos0::as_usize)
        else {
            continue;
        };
        if c0 >= construct_len {
            continue;
        }
        let Some(c1) = u16::try_from(c0 + 1).ok().and_then(ConstructPos1::new) else {
            continue;
        };
        if c1.get() <= prev_c1 {
            continue;
        }
        prev_c1 = c1.get();
        let ss = dssp
            .states
            .get(a_idx)
            .copied()
            .unwrap_or(SecondaryStructure::Loop);
        out.push(MappedGlobularAtom {
            ca: atom.ca,
            construct_pos1: c1,
            polymer_pos1,
            ss,
            preceded_by_gap,
        });
    }
    out
}

#[inline]
fn record_domak_pair(
    mapped: &[MappedGlobularAtom],
    i: usize,
    j: usize,
    cutoff_sq: f32,
    coord_8a: &mut [u16],
    contact_pairs: &mut Vec<(usize, usize)>,
) {
    if dist_sq(mapped[i].ca, mapped[j].ca) <= cutoff_sq {
        coord_8a[i] = coord_8a[i].saturating_add(1);
        coord_8a[j] = coord_8a[j].saturating_add(1);
        let pos_sep = usize::try_from(
            mapped[j]
                .polymer_pos1
                .saturating_sub(mapped[i].polymer_pos1),
        )
        .unwrap_or(usize::MAX);
        if pos_sep >= DOMAK_MIN_SEQ_SEP {
            contact_pairs.push((i, j));
        }
    }
}

fn compute_domak_contact_pairs_and_coord(
    mapped: &[MappedGlobularAtom],
) -> (Vec<u16>, Vec<(usize, usize)>) {
    let n = mapped.len();
    let mut coord_8a = vec![0u16; n];
    let mut contact_pairs = Vec::with_capacity(n.saturating_mul(4));
    let cutoff_sq = DOMAK_CA_CUTOFF_A * DOMAK_CA_CUTOFF_A;

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            for j in (i + 1)..n {
                record_domak_pair(mapped, i, j, cutoff_sq, &mut coord_8a, &mut contact_pairs);
            }
        }
        return (coord_8a, contact_pairs);
    }

    let ca_blocks = CaBlockAabb::from_points_with(mapped, |m| m.ca);
    for i in 0..n {
        let ca_i = mapped[i].ca;
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(ca_i) > cutoff_sq {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            for j in j_start..j_end {
                record_domak_pair(mapped, i, j, cutoff_sq, &mut coord_8a, &mut contact_pairs);
            }
        }
    }
    (coord_8a, contact_pairs)
}

#[inline]
fn cut_slices_contiguous_dssp_sse(mapped: &[MappedGlobularAtom], cut_abs: usize) -> bool {
    if cut_abs == 0 || cut_abs >= mapped.len() {
        return false;
    }
    let left = mapped[cut_abs - 1];
    let right = mapped[cut_abs];
    !right.preceded_by_gap
        && right.polymer_pos1 == left.polymer_pos1.saturating_add(1)
        && right.construct_pos1.get() == left.construct_pos1.get().saturating_add(1)
        && left.is_ss_core()
        && left.ss == right.ss
}

fn find_best_domak_split_in_range(
    lo: usize,
    hi: usize,
    mapped: &[MappedGlobularAtom],
    contact_pairs: &[(usize, usize)],
) -> Option<usize> {
    let sub_len = hi.saturating_sub(lo);
    if sub_len < 2 * MIN_DOMAK_GLOBULE_ATOMS {
        return None;
    }

    let mut end_hist = vec![0u32; sub_len];
    let mut start_hist = vec![0u32; sub_len];
    let mut local_total = 0u32;
    for &(i, j) in contact_pairs {
        if i >= lo && j < hi {
            start_hist[i - lo] += 1;
            end_hist[j - lo] += 1;
            local_total += 1;
        }
    }
    if local_total == 0 {
        return None;
    }

    let mut prefix_aa = vec![0u32; sub_len + 1];
    for idx in 0..sub_len {
        prefix_aa[idx + 1] = prefix_aa[idx] + end_hist[idx];
    }
    let mut suffix_bb = vec![0u32; sub_len + 1];
    for idx in (0..sub_len).rev() {
        suffix_bb[idx] = suffix_bb[idx + 1] + start_hist[idx];
    }

    let k_lo = MIN_DOMAK_GLOBULE_ATOMS;
    let k_hi = sub_len - MIN_DOMAK_GLOBULE_ATOMS;
    let mut scores = vec![0.0f64; sub_len];
    let mut n_ab_vec = vec![u32::MAX; sub_len];
    let mut valid = vec![false; sub_len];
    for k in k_lo..=k_hi {
        let n_aa = prefix_aa[k];
        let n_bb = suffix_bb[k];
        let n_ab = local_total.saturating_sub(n_aa + n_bb);
        let eff_ab = f64::from(n_ab.max(1));
        let s_k = (f64::from(n_aa) * f64::from(n_bb)) / (eff_ab * eff_ab);
        scores[k] = s_k;
        n_ab_vec[k] = n_ab;
        valid[k] = !cut_slices_contiguous_dssp_sse(mapped, lo + k) && s_k >= DOMAK_MIN_SPLIT_SCORE;
    }

    let mut best_cand: Option<CandidateDomakCut> = None;
    let mut cursor = k_lo;
    while cursor <= k_hi {
        if !valid[cursor] {
            cursor += 1;
            continue;
        }
        let run_start = cursor;
        while cursor <= k_hi && valid[cursor] {
            cursor += 1;
        }
        let run_end = cursor - 1;
        if let Some(cand) = select_contiguous_run_cut(run_start, run_end, &scores, &n_ab_vec) {
            let replace = best_cand.is_none_or(|prev| {
                cand.peak_score
                    .total_cmp(&prev.peak_score)
                    .then_with(|| prev.cut_idx.cmp(&cand.cut_idx))
                    .is_gt()
            });
            if replace {
                best_cand = Some(cand);
            }
        }
    }
    best_cand.map(|c| lo + c.cut_idx)
}

fn select_recursive_domak_cuts(
    mapped: &[MappedGlobularAtom],
    contact_pairs: &[(usize, usize)],
) -> Vec<usize> {
    let n = mapped.len();
    if n < 2 * MIN_DOMAK_GLOBULE_ATOMS {
        return Vec::new();
    }
    let mut cuts = Vec::new();
    let mut stack = vec![(0usize, n)];
    while let Some((lo, hi)) = stack.pop() {
        if let Some(cut_abs) = find_best_domak_split_in_range(lo, hi, mapped, contact_pairs) {
            cuts.push(cut_abs);
            stack.push((lo, cut_abs));
            stack.push((cut_abs, hi));
        }
    }
    cuts.sort_unstable();
    cuts
}

fn select_contiguous_run_cut(
    run_start: usize,
    run_end: usize,
    scores: &[f64],
    n_ab_vec: &[u32],
) -> Option<CandidateDomakCut> {
    let max_s = scores[run_start..=run_end]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_s.is_finite() {
        return None;
    }
    let near_peak_floor = DOMAK_NEAR_PEAK_FRAC * max_s;
    let min_ab = (run_start..=run_end)
        .filter(|&k| scores[k] >= near_peak_floor)
        .map(|k| n_ab_vec[k])
        .min()?;

    let mut best_subrun: Option<(f64, usize, usize, usize)> = None;
    let mut k = run_start;
    while k <= run_end {
        let in_p_min = scores[k] >= near_peak_floor && n_ab_vec[k] == min_ab;
        if !in_p_min {
            k += 1;
            continue;
        }
        let a = k;
        let mut sub_max_s = scores[k];
        while k <= run_end && scores[k] >= near_peak_floor && n_ab_vec[k] == min_ab {
            sub_max_s = sub_max_s.max(scores[k]);
            k += 1;
        }
        let b = k - 1;
        let width = b - a + 1;
        let replace = match best_subrun {
            None => true,
            Some((prev_s, prev_w, prev_a, _)) => sub_max_s
                .total_cmp(&prev_s)
                .then_with(|| width.cmp(&prev_w))
                .then_with(|| prev_a.cmp(&a))
                .is_gt(),
        };
        if replace {
            best_subrun = Some((sub_max_s, width, a, b));
        }
    }
    let (_, _, a_r, b_r) = best_subrun?;
    let cut_idx = usize::midpoint(a_r, b_r);
    Some(CandidateDomakCut {
        cut_idx,
        peak_score: max_s,
    })
}

fn project_domak_cuts_to_construct_domains(
    mapped: &[MappedGlobularAtom],
    coord_8a: &[u16],
    cuts: &[usize],
    construct_len: usize,
) -> Vec<[u16; 2]> {
    let n = mapped.len();
    let Ok(max_c1) = u16::try_from(construct_len) else {
        return Vec::new();
    };
    let is_core_anchor: Vec<bool> = (0..n)
        .map(|idx| mapped[idx].is_ss_core() && coord_8a[idx] >= DOMAK_CORE_MIN_COORD_8A)
        .collect();

    // Resolve valid projected connector boundaries `(left_domain_end_1b, right_domain_start_1b)` per cut.
    let mut valid_boundaries: Vec<(u16, u16)> = Vec::with_capacity(cuts.len());
    for (cut_pos, &k_star) in cuts.iter().enumerate() {
        let seg_lo = if cut_pos == 0 { 0 } else { cuts[cut_pos - 1] };
        let seg_hi = cuts.get(cut_pos + 1).copied().unwrap_or(n);
        if k_star <= seg_lo || k_star >= seg_hi {
            continue;
        }
        let left_m = (seg_lo..k_star)
            .rev()
            .find(|&m| is_core_anchor[m])
            .unwrap_or(k_star - 1);
        let right_m = (k_star..seg_hi)
            .find(|&m| is_core_anchor[m])
            .unwrap_or(k_star);

        let mut left_end_1b = mapped[left_m].construct_pos1.get();
        let mut right_start_1b = mapped[right_m].construct_pos1.get();
        if right_start_1b <= left_end_1b {
            continue;
        }
        let conn_len = right_start_1b - left_end_1b - 1;
        if conn_len > MAX_LINKER_CONNECTOR_AA {
            // Allow > 60 aa non-core coil/IDR inter-domain connectors strictly when both sides
            // possess real DSSP/coordination core anchors and the actual trimmed globules
            // excluding the long connector each meet `MIN_DOMAK_GLOBULE_ATOMS`
            // (`INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`).
            let left_trimmed_atoms = (left_m - seg_lo) + 1;
            let right_trimmed_atoms = seg_hi - right_m;
            if !(is_core_anchor[left_m]
                && is_core_anchor[right_m]
                && left_trimmed_atoms >= MIN_DOMAK_GLOBULE_ATOMS
                && right_trimmed_atoms >= MIN_DOMAK_GLOBULE_ATOMS)
            {
                continue;
            }
        }
        if conn_len < MIN_LINKER_CONNECTOR_AA {
            let deficit = MIN_LINKER_CONNECTOR_AA - conn_len;
            let trim_left = deficit / 2;
            let trim_right = deficit - trim_left;
            left_end_1b = left_end_1b.saturating_sub(trim_left);
            right_start_1b = right_start_1b.saturating_add(trim_right);
        }
        if left_end_1b >= 1 && right_start_1b <= max_c1 && left_end_1b < right_start_1b {
            valid_boundaries.push((left_end_1b, right_start_1b));
        }
    }

    if valid_boundaries.is_empty() {
        return Vec::new();
    }

    let first_c1 = mapped.first().map_or(1, |m| m.construct_pos1.get());
    let last_c1 = mapped.last().map_or(max_c1, |m| m.construct_pos1.get());
    let mut domains: Vec<[u16; 2]> = Vec::with_capacity(valid_boundaries.len() + 1);
    let mut cur_start = first_c1;
    for &(left_end, right_start) in &valid_boundaries {
        if left_end < cur_start {
            return Vec::new();
        }
        domains.push([cur_start, left_end]);
        cur_start = right_start;
    }
    if last_c1 >= cur_start {
        domains.push([cur_start, last_c1]);
    }
    if domains.len() < 2 {
        Vec::new()
    } else {
        domains
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_atom(ca: [f32; 3], pos1: u16, ss: SecondaryStructure) -> MappedGlobularAtom {
        MappedGlobularAtom {
            ca,
            construct_pos1: ConstructPos1::new(pos1).expect("pos1 > 0"),
            polymer_pos1: u32::from(pos1),
            ss,
            preceded_by_gap: false,
        }
    }

    fn mk_loop_chain(n: usize) -> Vec<MappedGlobularAtom> {
        (0..n)
            .map(|i| {
                mk_atom(
                    [0.0, 0.0, 0.0],
                    u16::try_from(i + 1).expect("fits u16"),
                    SecondaryStructure::Loop,
                )
            })
            .collect()
    }

    #[test]
    fn test_domak_binary_recursive_splits_three_globules_with_bridging_contacts() {
        let mut pairs = Vec::new();
        for base in [0usize, 90, 180] {
            for i in base..(base + 90) {
                for j in (i + 5)..(base + 90).min(i + 12) {
                    pairs.push((i, j));
                }
            }
        }
        for k in 0..6 {
            pairs.push((10 + k, 200 + k)); // G1-G3: 6 contacts
            pairs.push((110 + k, 220 + k)); // G2-G3: 6 contacts
        }
        let mapped = mk_loop_chain(270);
        let cuts = select_recursive_domak_cuts(&mapped, &pairs);
        assert_eq!(cuts, vec![90, 180]);
    }

    #[test]
    fn test_domak_touching_two_domain_with_18_inter_contacts_and_shorter_chain() {
        // Two touching 70-aa globules (total 140 aa >= MIN_DOMAK_MAPPED_ATOMS = 100)
        // with 18 inter-domain contacts (E_AB = 18 > legacy cap 8): SV > 50.0 splits cleanly at 70!
        let mut pairs = Vec::new();
        for base in [0usize, 70] {
            for i in base..(base + 70) {
                for j in (i + 5)..(base + 70).min(i + 15) {
                    pairs.push((i, j));
                }
            }
        }
        for k in 0..18 {
            pairs.push((20 + k, 80 + k));
        }
        let mapped = mk_loop_chain(140);
        let cuts = select_recursive_domak_cuts(&mapped, &pairs);
        assert_eq!(cuts, vec![70]);
    }

    #[test]
    fn test_domak_prohibits_cutting_inside_contiguous_dssp_helix() {
        let mut pairs = Vec::new();
        for base in [0usize, 60] {
            for i in base..(base + 60) {
                for j in (i + 5)..(base + 60).min(i + 12) {
                    pairs.push((i, j));
                }
            }
        }
        // Mark the entire chain as one continuous DSSP alpha-helix -> every cut slices Helix-Helix!
        let mapped: Vec<MappedGlobularAtom> = (0..120)
            .map(|i| {
                mk_atom(
                    [0.0, 0.0, 0.0],
                    u16::try_from(i + 1).expect("fits u16"),
                    SecondaryStructure::Helix,
                )
            })
            .collect();
        assert!(
            select_recursive_domak_cuts(&mapped, &pairs).is_empty(),
            "DOMAK must never slice through a contiguous DSSP alpha-helix"
        );
    }

    #[test]
    fn test_domak_contact_seq_sep_uses_construct_pos1_over_filtered_indices() {
        let mapped = [
            mk_atom([0.0, 0.0, 0.0], 10, SecondaryStructure::Helix),
            mk_atom([2.0, 0.0, 0.0], 13, SecondaryStructure::Helix),
            mk_atom([4.0, 0.0, 0.0], 16, SecondaryStructure::Helix),
        ];
        let (coord_8a, pairs) = compute_domak_contact_pairs_and_coord(&mapped);
        assert_eq!(coord_8a, vec![2, 2, 2]);
        assert_eq!(pairs, vec![(0, 2)]);
    }

    #[test]
    fn test_domak_polymer_gap_preserves_long_range_contacts_and_splits_distinct_helices() {
        // Two 60-aa helices separated by a 6-aa crystal polymer gap between idx 59 and idx 60.
        // Without gap-aware polymer_pos1 / preceded_by_gap:
        //   (1) cut at 60 would be blocked as one continuous Helix-Helix SSE,
        //   (2) a contact across the gap (idx 58 -> idx 60, atom sep = 2, polymer sep = 8 >= 5)
        //       would be dropped.
        let mut mapped: Vec<MappedGlobularAtom> = (0..120)
            .map(|i| {
                let is_right = i >= 60;
                let polymer_pos1 =
                    u32::try_from(i + 1).expect("u32") + if is_right { 6 } else { 0 };
                MappedGlobularAtom {
                    ca: [0.0, 0.0, 0.0],
                    construct_pos1: ConstructPos1::new(u16::try_from(i + 1).expect("u16"))
                        .expect("pos1 > 0"),
                    polymer_pos1,
                    ss: SecondaryStructure::Helix,
                    preceded_by_gap: i == 60,
                }
            })
            .collect();
        // Verify cross-gap contact (idx 58 <-> idx 60) is retained because polymer_pos1 sep = 8 >= 5.
        let (_, gap_pairs) = compute_domak_contact_pairs_and_coord(&mapped[58..61]);
        assert!(
            gap_pairs.contains(&(0, 2)),
            "Contact spanning a 6-aa crystal gap (atom sep 2, polymer sep 8) must be retained: {gap_pairs:?}"
        );
        // Verify cut at 60 is NOT falsely blocked as a single contiguous DSSP helix.
        assert!(
            !cut_slices_contiguous_dssp_sse(&mapped, 60),
            "Polymer gap between two distinct helices must allow a DOMAK boundary cut"
        );
        // While an interior cut at 30 inside Helix 1 IS still blocked.
        assert!(cut_slices_contiguous_dssp_sse(&mapped, 30));

        // Build intra-helix contacts for Helix 1 (0..60) and Helix 2 (60..120) -> splits cleanly at 60.
        let mut pairs = Vec::new();
        for base in [0usize, 60] {
            for i in base..(base + 60) {
                for j in (i + 5)..(base + 60).min(i + 12) {
                    pairs.push((i, j));
                }
            }
        }
        assert_eq!(select_recursive_domak_cuts(&mapped, &pairs), vec![60]);

        // Extreme cumulative gap sums > u16::MAX must never saturate polymer_pos1 in u32.
        let big_gaps = [
            PolymerGapRun {
                atom_idx: 1,
                missing_residues: u16::MAX,
            },
            PolymerGapRun {
                atom_idx: 2,
                missing_residues: u16::MAX,
            },
        ];
        let mut cursor = 0usize;
        let mut cum_gap = 0u32;
        let (p0, g0) = advance_polymer_pos1(&big_gaps, &mut cursor, &mut cum_gap, 0);
        let (p1, g1) = advance_polymer_pos1(&big_gaps, &mut cursor, &mut cum_gap, 1);
        let (p2, g2) = advance_polymer_pos1(&big_gaps, &mut cursor, &mut cum_gap, 2);
        assert_eq!((p0, g0), (1, false));
        assert_eq!((p1, g1), (2 + u32::from(u16::MAX), true));
        assert_eq!((p2, g2), (3 + 2 * u32::from(u16::MAX), true));
        assert!(p2 - p1 > 5);

        // Also ensure construct-inserted linker (construct_pos1 jump > 1 on contiguous template
        // polymer_pos1) remains splittable in segment_domains_domak_3d.
        mapped[30].construct_pos1 = ConstructPos1::new(40).expect("pos1 > 0");
        assert!(!cut_slices_contiguous_dssp_sse(&mapped, 30));
    }

    #[test]
    fn test_domak_gap_adjacent_internal_buried_ss_core_two_regime_bounds() {
        // Helper building a 60-atom domain with an interior 10-atom buried Sheet run (atoms 25..35)
        // flanked by 25 retained atoms on each side and 24 broken native contacts.
        let build_case = |gap_at_run_lo: u32, q_span_across_run: usize| -> Option<u32> {
            let mut dom_atoms = Vec::with_capacity(60);
            for i in 0..60usize {
                let cum_gap = if i >= 25 { gap_at_run_lo } else { 0 };
                let construct_pos0 = if i < 25 {
                    ConstructPos0::try_from_usize(i)
                } else if i >= 35 {
                    ConstructPos0::try_from_usize(24 + q_span_across_run + (i - 35))
                } else {
                    None
                };
                dom_atoms.push(TemplateGlobularAtom {
                    ca: [0.0, 0.0, 0.0],
                    template_pos1: ConstructPos1::try_from_usize(i + 1).expect("pos1"),
                    polymer_pos1: u32::try_from(i + 1).expect("u32") + cum_gap,
                    ss: SecondaryStructure::Sheet,
                    construct_pos0,
                    preceded_by_gap: i == 25 && gap_at_run_lo > 0,
                });
            }
            let mut pairs = Vec::new();
            // 24 contacts linking the excised 10-aa core run (25..35) to retained flanks
            for k in 0..10usize {
                pairs.push((10 + k, 25 + k));
                pairs.push((25 + k, 40 + k));
            }
            for k in 0..4usize {
                pairs.push((5 + k, 25 + k));
            }
            excised_domain_severs_internal_buried_ss_core(&dom_atoms, 0, 60, &pairs)
        };

        // 1. Small flanking crystal gap (G = 4 < 8) retained in construct (q_span = G + 1 = 5),
        //    10-aa buried core strand deleted (t_polymer_span = 15 >= 5 + 8 = 13) -> DETECTED!
        assert_eq!(build_case(4, 5), Some(24));

        // 2. Small flanking crystal gap (G = 4 < 8) deleted next to same-length divergent 10-aa
        //    strand (q_span = 11, t_polymer_span = 15 < 11 + 8 = 19) -> REJECTED (zero FP)!
        assert_eq!(build_case(4, 11), None);

        // 3. Large flanking crystal gap (G = 12 >= 8) deleted next to same-length divergent 10-aa
        //    strand (q_span = 11, conservative t_atom_span = 11 < 11 + 8 = 19) -> REJECTED (zero FP)!
        assert_eq!(build_case(12, 11), None);

        // 4. Large flanking crystal gap (G = 12 >= 8) with joint gap + 10-aa buried core excision
        //    (q_span = 1, conservative t_atom_span = 11 >= 1 + 8 = 9) -> DETECTED!
        assert_eq!(build_case(12, 1), Some(24));
    }
}
