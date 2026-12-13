//! Contiguous-Plateau Modality-Aware DOMAK 3D Multi-Globule Segmentation
//! (adapted from Siddiqui & Barton, *Protein Sci.* 1995, 4:872–884; `RM-116` Wave 6).
//!
//! **Contact-Graph Approximation Note**: Canonical Siddiqui & Barton (1995) defines residue–residue
//! contacts over all heavy atoms within `5.0 Å` (`d_heavy <= 5.0 Å`), on which `SV >= 50.0` was
//! originally calibrated. Because `.p3d` torsion frames reconstruct backbone + $C_\beta$ coordinates
//! without full sidechain heavy atoms, this module adapts the contact graph to $d(C_\alpha, C_\alpha)
//! \le 8.0\text{ \AA}$ with polymer sequence separation $|i - j| \ge 5$, retaining `SV >= 50.0`
//! (1-cut) and empirical `SV >= 200.0` (2-cut discontinuous) thresholds on `CaBlockAabb`-accelerated
//! contact prefix sums over `PerResidue3dQuality::is_globular_structured_at` atoms. Also provides
//! single-pass DOMAK-partitioned template completeness, interior DSSP secondary-structure deletion,
//! and crop-induced domain truncation checks.

use crate::dssp::compute_dssp_secondary_structure_with_gaps;
use crate::hse::PerResidue3dQuality;
use crate::nerf::{BackboneResidueAtoms, dist_sq};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_core::types::{
    ConstructPos0, ConstructPos1, ConstructSpan1, PolymerGapRun, Residue, SecondaryStructure,
    canonicalize_polymer_gap_runs, has_gap_run_at_slice,
};

/// Closed 8-byte pure-3D DOMAK template completeness classification (`INV-LANE2-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DomakTemplateCompleteness {
    Complete,
    InteriorSseDeletion {
        deleted_ss_aa: u16,
        deleted_run_aa: u16,
    },
    TruncatedTemplateFallback {
        retained_aa: u16,
        domain_aa: u16,
    },
    #[default]
    NotApplicable,
}

const _: () = assert!(core::mem::size_of::<DomakTemplateCompleteness>() <= 8);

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

impl<'a> Domak3dInput<'a> {
    #[inline]
    #[must_use]
    pub const fn with_quality(mut self, quality: PerResidue3dQuality<'a>) -> Self {
        self.quality = quality;
        self
    }
}

const MIN_DOMAK_MAPPED_ATOMS: usize = 100;
const MIN_DOMAK_GLOBULE_ATOMS: usize = 40;
const MIN_DOMAK_DISCONT_SEG_ATOMS: usize = 25;
const MIN_DOMAK_2CUT_INSERT_ATOMS: usize = 45;
const MIN_DOMAK_DISCONT_STITCH_CONTACTS: u32 = 20;
/// Backbone $C_\alpha\text{–}C_\alpha$ contact cutoff (`8.0 Å`, $|i - j| \ge 5$) adapting Siddiqui
/// & Barton (1995)'s all-heavy-atom `<= 5.0 Å` contact graph to `.p3d` backbone coordinates.
const DOMAK_CA_CUTOFF_A: f32 = 8.0;
const DOMAK_MIN_SEQ_SEP: usize = 5;
/// Split-value threshold (`SV >= 50.0`) retained from Siddiqui & Barton (1995) under the `8.0 Å`
/// $C_\alpha$ contact-graph adaptation.
const DOMAK_MIN_SPLIT_SCORE: f64 = 50.0;
// Stricter autonomy & globular-core criteria for O(L^2) 2-cut discontinuous splits
// (Siddiqui & Barton 1995): compensates for the quadratic cut-pair hypothesis space, prevents
// a large host core `I_A` from subsidizing a small non-autonomous surface loop/cap `B`
// (`min(I_A, I_B) >= 8 * E_AB`, >88% internal autonomy in both domains), and requires genuine
// globular tertiary packing (`2 * I >= 3 * |domain|`, i.e. >= 1.5 undirected edges/res = >= 3.0
// non-local Cα contacts/res, matching the buried-core packing density in line 584) in both A and B.
const DOMAK_MIN_2CUT_SPLIT_SCORE: f64 = 200.0;
const DOMAK_2CUT_MIN_DOMAIN_AUTONOMY: u32 = 8;
const DOMAK_2CUT_MIN_INTRA_CONTACTS_NUM: usize = 3;
const DOMAK_2CUT_MIN_INTRA_CONTACTS_DEN: usize = 2;
const DOMAK_NEAR_PEAK_FRAC: f64 = 0.98;
const DOMAK_CORE_MIN_COORD_8A: u16 = 6;
const MIN_LINKER_CONNECTOR_AA: u16 = 4;
const MAX_LINKER_CONNECTOR_AA: u16 = 60;
/// Maximum internal unmodeled/low-pLDDT construct gap tolerated inside any emitted `domak3d`
/// domain span before splitting/trimming (`INV-W8-2`).
const MAX_DOMAK_INTERNAL_VOID_AA: u16 = 40;

// Domain coverage & interior DSSP SSE-deletion bounds (no stacked DOMAK contact heuristics).
const MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS: usize = 35;
pub const MIN_COMPLETENESS_RETAINED_ATOMS: usize = 20;
/// Lowered retained-atom floor strictly for high-identity (`>= 85%`) single-domain globular
/// templates (`partition.domain_count <= 1`), preserving strict monotonicity down to `12 aa` stubs
/// (`INV-W9-SPAN-DISJOINT-8`).
const MIN_COMPLETENESS_STUB_RETAINED_ATOMS: usize = 12;
const MIN_COMPLETENESS_MISSING_ATOMS: usize = 15;
const FALLBACK_TRUNCATION_COVERAGE_PCT: usize = 75;
// Internal buried DSSP secondary-structure deletion check (e.g., GFP 12-aa buried beta-strand
// deletion against a high-identity >= 85% 3D template): contiguous gap-free excised interior run
// (>= 8 aa net deletion) containing >= 6 DSSP Helix/Sheet residues (>= 1 element >= 4 aa),
// flanked by >= 15 retained globular atoms on BOTH sides inside the same DOMAK domain.
const INTERNAL_CORE_DEL_MIN_MISSING_ATOMS: usize = 8;
const INTERNAL_CORE_DEL_MIN_SS_RESIDUES: usize = 6;
const INTERNAL_CORE_DEL_MIN_ELEMENT_LEN: usize = 4;
const INTERNAL_CORE_DEL_MIN_FLANK_RETAINED: usize = 15;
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

#[derive(Copy, Clone)]
struct Candidate2Cut {
    cut_a: usize,
    cut_b: usize,
    peak_score: f64,
    n_ab: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DomakSplitKind {
    OneCut(usize),
    TwoCut { cut_a: usize, cut_b: usize },
}

struct DomakPartition {
    domain_of: Vec<u16>,
    domain_count: u16,
    cuts: Vec<usize>,
}

impl DomakPartition {
    fn single(n: usize) -> Self {
        Self {
            domain_of: vec![0u16; n],
            domain_count: u16::from(n > 0),
            cuts: Vec::new(),
        }
    }
}

struct DomakSubsetContacts {
    len: usize,
    total: u32,
    end_hist: Vec<u32>,
    prefix_aa: Vec<u32>,
    suffix_bb: Vec<u32>,
    csr_offsets: Vec<u32>,
    csr_targets: Vec<u32>,
    cut_allowed: Vec<bool>,
}

#[derive(Copy, Clone)]
struct DomainMembership<'a> {
    domain_of: &'a [u16],
    dom_id: u16,
}

impl DomainMembership<'_> {
    #[inline]
    fn contains(self, idx: usize) -> bool {
        self.domain_of.get(idx).copied() == Some(self.dom_id)
    }
}

/// Lazy source for Kabsch–Sander DSSP secondary-structure states in DOMAK helpers so
/// `prescan_*` early exits never eagerly trigger DSSP computation on templates that abstain.
#[derive(Copy, Clone)]
pub enum DomakDsspProvider<'a> {
    Compute,
    Explicit(&'a [SecondaryStructure]),
    Lazy(&'a dyn Fn() -> &'a [SecondaryStructure]),
}

impl<'a> DomakDsspProvider<'a> {
    #[inline]
    fn resolve(
        self,
        input: &Domak3dInput<'_>,
        gaps: &[PolymerGapRun],
    ) -> std::borrow::Cow<'a, [SecondaryStructure]> {
        match self {
            Self::Explicit(states) => std::borrow::Cow::Borrowed(states),
            Self::Lazy(provider) => std::borrow::Cow::Borrowed(provider()),
            Self::Compute => std::borrow::Cow::Owned(
                compute_dssp_secondary_structure_with_gaps(input.atoms, input.residues, gaps)
                    .states,
            ),
        }
    }
}

/// Segments a construct into $\ge 2$ ordered 1-based domain spans ([`ConstructSpan1`])
/// via contiguous-plateau DOMAK $C_\alpha$ contact profiling (`Siddiqui & Barton, 1995`) with
/// Kabsch–Sander DSSP secondary-structure element non-splitting.
/// Returns `Vec::new()` (abstaining cleanly) whenever `< 2` domains qualify.
#[must_use]
pub fn segment_domains_domak_3d(input: &Domak3dInput<'_>) -> Vec<ConstructSpan1> {
    segment_domains_domak_3d_with_dssp(input, DomakDsspProvider::Compute)
}

/// Segments a construct into $\ge 2$ ordered 1-based domain spans ([`ConstructSpan1`])
/// using an explicit or lazily cached [`DomakDsspProvider`].
#[must_use]
pub fn segment_domains_domak_3d_with_dssp(
    input: &Domak3dInput<'_>,
    dssp_source: DomakDsspProvider<'_>,
) -> Vec<ConstructSpan1> {
    let mapped = collect_mapped_globular_atoms(input, dssp_source);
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
    let mut has_pending_internal_run = false;
    let mut retained_after_first_pending = 0usize;
    let mut has_qualifying_internal_run = false;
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
            // Latch the *earliest* qualifying internal missing run and never reset
            // `retained_after_first_pending` on subsequent deletions: any later qualifying run R_k
            // satisfies `ret_after(R_k) <= ret_after(R_1)`, so monotonic counting from R_1 is an
            // exact zero-false-negative necessary condition for `find_best_interior_dssp_sse_deletion`.
            if !has_pending_internal_run
                && cur_missing_run >= INTERNAL_CORE_DEL_MIN_MISSING_ATOMS
                && retained_before_run >= INTERNAL_CORE_DEL_MIN_FLANK_RETAINED
            {
                has_pending_internal_run = true;
            }
            cur_missing_run = 0;
            retained_count += 1;
            if has_pending_internal_run {
                retained_after_first_pending += 1;
                if retained_after_first_pending >= INTERNAL_CORE_DEL_MIN_FLANK_RETAINED {
                    has_qualifying_internal_run = true;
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
        has_candidate_internal_core_del: is_high_identity_template && has_qualifying_internal_run,
    }
}

#[derive(Copy, Clone)]
struct GlobularAtomVisit {
    a_idx: usize,
    ca: [f32; 3],
    polymer_pos1: u32,
    preceded_by_gap: bool,
    ss: SecondaryStructure,
}

/// Unified globular-atom visitor shared across template completeness, crop domain-truncation
/// vetting, and DOMAK multi-domain segmentation, lazily resolving [`DomakDsspProvider`] only when called.
fn collect_globular_atoms_core(
    input: &Domak3dInput<'_>,
    exp_z: Option<&[f32]>,
    gaps: &[PolymerGapRun],
    dssp_source: DomakDsspProvider<'_>,
    mut on_atom: impl FnMut(GlobularAtomVisit),
) {
    let dssp_states = dssp_source.resolve(input, gaps);
    let mut gap_cursor = 0usize;
    let mut cum_gap = 0u32;
    for (a_idx, atom) in input.atoms.iter().enumerate() {
        let (polymer_pos1, preceded_by_gap) =
            advance_polymer_pos1(gaps, &mut gap_cursor, &mut cum_gap, a_idx);
        if !atom.ca.iter().all(|c| c.is_finite())
            || !input.quality.is_globular_structured_at(exp_z, a_idx)
        {
            continue;
        }
        let ss = dssp_states
            .get(a_idx)
            .copied()
            .unwrap_or(SecondaryStructure::Loop);
        on_atom(GlobularAtomVisit {
            a_idx,
            ca: atom.ca,
            polymer_pos1,
            preceded_by_gap,
            ss,
        });
    }
}

fn collect_template_globular_atoms(
    input: &Domak3dInput<'_>,
    exp_z: Option<&[f32]>,
    gaps: &[PolymerGapRun],
    total_glob: usize,
    dssp_source: DomakDsspProvider<'_>,
) -> Vec<TemplateGlobularAtom> {
    let mut out = Vec::with_capacity(total_glob);
    collect_globular_atoms_core(input, exp_z, gaps, dssp_source, |v| {
        let Some(tpos1) = ConstructPos1::try_from_usize(v.a_idx + 1) else {
            return;
        };
        let construct_pos0 = input
            .atom_to_construct
            .get(v.a_idx)
            .copied()
            .flatten()
            .filter(|c0| c0.as_usize() < input.construct_len);
        out.push(TemplateGlobularAtom {
            ca: v.ca,
            template_pos1: tpos1,
            polymer_pos1: v.polymer_pos1,
            ss: v.ss,
            construct_pos0,
            preceded_by_gap: v.preceded_by_gap,
        });
    });
    out
}

/// Computes `(total_ss_residues, max_contiguous_ss_run)` across an excised interior run.
fn interior_run_dssp_ss_counts(
    dom_atoms: &[TemplateGlobularAtom],
    run_indices: &[usize],
) -> (usize, usize) {
    let mut total_ss = 0usize;
    let mut max_ss_run = 0usize;
    let mut cur_ss: Option<SecondaryStructure> = None;
    let mut cur_len = 0usize;
    for &idx in run_indices {
        let atom = dom_atoms[idx];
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
    (total_ss, max_ss_run)
}

/// Detects a strictly interior DSSP `Helix`/`Sheet` deletion inside a single DOMAK domain on a
/// high-identity (`>= 85%`) 3D template: contiguous gap-free excised run (`>= 8 aa`) with an
/// actual net construct deletion (`effective_t_span - q_span >= 8`), containing `>= 6` DSSP
/// `Helix`/`Sheet` residues (`>= 1` element `>= 4 aa`), flanked inside the same domain by `>= 15`
/// retained globular atoms on BOTH N- and C-sides.
fn detect_single_domain_interior_dssp_sse_deletion(
    dom_atoms: &[TemplateGlobularAtom],
    dom_indices: &[usize],
) -> Option<(u16, u16)> {
    let dom_len = dom_indices.len();
    let mut best: Option<(u16, u16)> = None;
    let mut idx = 0usize;
    while idx < dom_len {
        if dom_atoms[dom_indices[idx]].is_retained() {
            idx += 1;
            continue;
        }
        let run_lo = idx;
        idx += 1;
        while idx < dom_len
            && !dom_atoms[dom_indices[idx]].is_retained()
            && !dom_atoms[dom_indices[idx]].preceded_by_gap
            && dom_atoms[dom_indices[idx]].template_pos1.get()
                == dom_atoms[dom_indices[idx - 1]].template_pos1.get() + 1
        {
            idx += 1;
        }
        let run_hi = idx;
        let run_len = run_hi - run_lo;
        if run_len < INTERNAL_CORE_DEL_MIN_MISSING_ATOMS || run_lo == 0 || run_hi >= dom_len {
            continue;
        }
        let prev_atom = dom_atoms[dom_indices[run_lo - 1]];
        let first_run_atom = dom_atoms[dom_indices[run_lo]];
        let last_run_atom = dom_atoms[dom_indices[run_hi - 1]];
        let next_atom = dom_atoms[dom_indices[run_hi]];
        let (Some(q_prev), Some(q_next)) = (prev_atom.construct_pos0, next_atom.construct_pos0)
        else {
            continue;
        };
        if first_run_atom.template_pos1.get() != prev_atom.template_pos1.get() + 1
            || next_atom.template_pos1.get() != last_run_atom.template_pos1.get() + 1
            || q_next.as_usize() <= q_prev.as_usize()
        {
            continue;
        }
        let t_atom_span = usize::from(
            next_atom
                .template_pos1
                .get()
                .saturating_sub(prev_atom.template_pos1.get()),
        );
        let t_polymer_span = usize::try_from(
            next_atom
                .polymer_pos1
                .saturating_sub(prev_atom.polymer_pos1),
        )
        .unwrap_or(usize::MAX);
        let flanking_gap_len = t_polymer_span.saturating_sub(t_atom_span);
        let q_span = q_next.as_usize() - q_prev.as_usize();
        let effective_t_span = if flanking_gap_len < INTERNAL_CORE_DEL_MIN_MISSING_ATOMS {
            t_polymer_span
        } else {
            t_atom_span
        };
        if effective_t_span < q_span.saturating_add(INTERNAL_CORE_DEL_MIN_MISSING_ATOMS) {
            continue;
        }
        let ret_before = dom_indices[..run_lo]
            .iter()
            .filter(|&&i| dom_atoms[i].is_retained())
            .count();
        let ret_after = dom_indices[run_hi..]
            .iter()
            .filter(|&&i| dom_atoms[i].is_retained())
            .count();
        if ret_before < INTERNAL_CORE_DEL_MIN_FLANK_RETAINED
            || ret_after < INTERNAL_CORE_DEL_MIN_FLANK_RETAINED
        {
            continue;
        }
        let (total_ss, max_ss_run) =
            interior_run_dssp_ss_counts(dom_atoms, &dom_indices[run_lo..run_hi]);
        if total_ss < INTERNAL_CORE_DEL_MIN_SS_RESIDUES
            || max_ss_run < INTERNAL_CORE_DEL_MIN_ELEMENT_LEN
        {
            continue;
        }
        let cand = (
            u16::try_from(total_ss).unwrap_or(u16::MAX),
            u16::try_from(run_len).unwrap_or(u16::MAX),
        );
        if best.is_none_or(|prev| cand > prev) {
            best = Some(cand);
        }
    }
    best
}

fn partition_template_globular_atoms_with_contacts(
    dom_atoms: &[TemplateGlobularAtom],
) -> (DomakPartition, Vec<(usize, usize)>) {
    if dom_atoms.len() < MIN_DOMAK_MAPPED_ATOMS {
        return (DomakPartition::single(dom_atoms.len()), Vec::new());
    }
    let mapped: Vec<MappedGlobularAtom> = dom_atoms
        .iter()
        .copied()
        .map(TemplateGlobularAtom::to_mapped)
        .collect();
    let (_, contact_pairs) = compute_domak_contact_pairs_and_coord(&mapped);
    let partition = if contact_pairs.is_empty() {
        DomakPartition::single(dom_atoms.len())
    } else {
        select_recursive_domak_domains(&mapped, &contact_pairs)
    };
    (partition, contact_pairs)
}

fn partition_template_globular_atoms(dom_atoms: &[TemplateGlobularAtom]) -> DomakPartition {
    partition_template_globular_atoms_with_contacts(dom_atoms).0
}

/// Evaluates whether a single DOMAK-partitioned domain exhibits monotonic coverage truncation
/// (`dom_len >= 35 && retained >= min_retained && missing >= 15 && retained * 100 < dom_len * 75`).
#[inline]
const fn domain_counts_are_truncated_fallback(
    dom_len: usize,
    retained: usize,
    min_retained: usize,
) -> bool {
    let missing = dom_len.saturating_sub(retained);
    dom_len >= MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS
        && retained >= min_retained
        && missing >= MIN_COMPLETENESS_MISSING_ATOMS
        && retained.saturating_mul(100) < dom_len.saturating_mul(FALLBACK_TRUNCATION_COVERAGE_PCT)
}

fn evaluate_single_domain_coverage_fallback(
    dom_atoms: &[TemplateGlobularAtom],
    membership: DomainMembership<'_>,
    min_retained: usize,
) -> Option<DomakTemplateCompleteness> {
    let mut dom_len = 0usize;
    let mut retained_n = 0usize;
    for (idx, atom) in dom_atoms.iter().enumerate() {
        if membership.contains(idx) {
            dom_len += 1;
            if atom.is_retained() {
                retained_n += 1;
            }
        }
    }
    if !domain_counts_are_truncated_fallback(dom_len, retained_n, min_retained) {
        return None;
    }
    Some(DomakTemplateCompleteness::TruncatedTemplateFallback {
        retained_aa: u16::try_from(retained_n).unwrap_or(u16::MAX),
        domain_aa: u16::try_from(dom_len).unwrap_or(u16::MAX),
    })
}

fn find_best_interior_dssp_sse_deletion(
    dom_atoms: &[TemplateGlobularAtom],
    partition: &DomakPartition,
) -> Option<DomakTemplateCompleteness> {
    let mut best: Option<(u16, u16)> = None;
    let mut dom_indices = Vec::with_capacity(dom_atoms.len());
    for dom_id in 0..partition.domain_count {
        dom_indices.clear();
        for (idx, &assigned_dom) in partition.domain_of.iter().enumerate().take(dom_atoms.len()) {
            if assigned_dom == dom_id {
                dom_indices.push(idx);
            }
        }
        if dom_indices.len() < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS {
            continue;
        }
        if let Some(cand) = detect_single_domain_interior_dssp_sse_deletion(dom_atoms, &dom_indices)
            && best.is_none_or(|prev| cand > prev)
        {
            best = Some(cand);
        }
    }
    best.map(
        |(deleted_ss_aa, deleted_run_aa)| DomakTemplateCompleteness::InteriorSseDeletion {
            deleted_ss_aa,
            deleted_run_aa,
        },
    )
}

fn find_worst_domain_coverage_fallback(
    dom_atoms: &[TemplateGlobularAtom],
    partition: &DomakPartition,
    is_high_identity_template: bool,
) -> DomakTemplateCompleteness {
    let min_retained = if partition.domain_count <= 1 && is_high_identity_template {
        MIN_COMPLETENESS_STUB_RETAINED_ATOMS
    } else {
        MIN_COMPLETENESS_RETAINED_ATOMS
    };
    let mut worst: Option<(u16, u16)> = None;
    for dom_id in 0..partition.domain_count {
        let membership = DomainMembership {
            domain_of: &partition.domain_of,
            dom_id,
        };
        if let Some(DomakTemplateCompleteness::TruncatedTemplateFallback {
            retained_aa,
            domain_aa,
        }) = evaluate_single_domain_coverage_fallback(dom_atoms, membership, min_retained)
        {
            let replace = match worst {
                None => true,
                Some((prev_r, prev_d)) => {
                    let lhs = u32::from(retained_aa) * u32::from(prev_d);
                    let rhs = u32::from(prev_r) * u32::from(domain_aa);
                    lhs < rhs
                        || (lhs == rhs
                            && (domain_aa > prev_d
                                || (domain_aa == prev_d && retained_aa < prev_r)))
                }
            };
            if replace {
                worst = Some((retained_aa, domain_aa));
            }
        }
    }
    match worst {
        Some((retained_aa, domain_aa)) => DomakTemplateCompleteness::TruncatedTemplateFallback {
            retained_aa,
            domain_aa,
        },
        None => DomakTemplateCompleteness::Complete,
    }
}

/// Single-pass DOMAK-partitioned template completeness evaluator (`INV-LANE2-3`): runs prescan,
/// DSSP lookup, $8.0\text{ \AA}$ $C_\alpha$ AABB contacts, and DOMAK (`SV >= 50.0`) partitioning
/// at most **once** per template, evaluating high-identity (`>= 85%`) interior DSSP SSE deletion
/// first and falling through to the monotonic `< 75%` coverage fallback on the same partition
/// when `run_coverage_fallback` is `true`.
#[must_use]
pub fn evaluate_template_completeness(
    input: &Domak3dInput<'_>,
    dssp_source: DomakDsspProvider<'_>,
    run_coverage_fallback: bool,
) -> DomakTemplateCompleteness {
    let n_atoms = input.atoms.len();
    if n_atoms < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS || input.construct_len == 0 {
        return DomakTemplateCompleteness::NotApplicable;
    }
    let exp_z = input.quality.exp_bfactor_z_scores(n_atoms);
    let canon_gaps = canonicalize_polymer_gap_runs(input.gap_runs, n_atoms);
    let gaps = canon_gaps.as_ref();

    // Zero-contact O(N_atoms) fast pre-scan (`INV-W4A-5`).
    let scan = prescan_template_globular_atoms(input, exp_z.as_deref(), gaps);
    let total_glob = scan.retained_count + scan.missing_count;
    let min_prescan_retained = if run_coverage_fallback && scan.is_high_identity_template {
        MIN_COMPLETENESS_STUB_RETAINED_ATOMS
    } else {
        MIN_COMPLETENESS_RETAINED_ATOMS
    };
    if total_glob < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS
        || scan.retained_count < min_prescan_retained
    {
        return DomakTemplateCompleteness::NotApplicable;
    }
    let needs_fallback_partition =
        run_coverage_fallback && scan.missing_count >= MIN_COMPLETENESS_MISSING_ATOMS;
    if !scan.has_candidate_internal_core_del && !needs_fallback_partition {
        return if run_coverage_fallback {
            DomakTemplateCompleteness::Complete
        } else {
            DomakTemplateCompleteness::NotApplicable
        };
    }

    let dom_atoms =
        collect_template_globular_atoms(input, exp_z.as_deref(), gaps, total_glob, dssp_source);
    if dom_atoms.is_empty() {
        return if run_coverage_fallback {
            DomakTemplateCompleteness::Complete
        } else {
            DomakTemplateCompleteness::NotApplicable
        };
    }
    let partition = partition_template_globular_atoms(&dom_atoms);
    if scan.is_high_identity_template
        && scan.missing_count >= INTERNAL_CORE_DEL_MIN_MISSING_ATOMS
        && let Some(sse_del) = find_best_interior_dssp_sse_deletion(&dom_atoms, &partition)
    {
        return sse_del;
    }
    if !run_coverage_fallback {
        return DomakTemplateCompleteness::NotApplicable;
    }
    if scan.missing_count < MIN_COMPLETENESS_MISSING_ATOMS {
        return DomakTemplateCompleteness::Complete;
    }
    find_worst_domain_coverage_fallback(&dom_atoms, &partition, scan.is_high_identity_template)
}

/// Template-level DOMAK globular domain partition mapping each template atom index (`0..atoms.len()`)
/// to its 0-based DOMAK domain ID (`None` for non-globular/unstructured atoms), used for
/// multi-domain active-site / metal-site excision scoping (`INV-W9-SPAN-DISJOINT-8`).
#[derive(Clone, Debug)]
pub struct TemplateDomakAtomDomains {
    pub domain_count: u16,
    pub atom_domain: Vec<Option<u16>>,
}

/// Partitions a template's own full globular atoms via DOMAK (`SV >= 50.0`), independent of
/// construct alignment coverage, so unaligned sibling domains on multi-domain enzyme crystals
/// remain cleanly separated from construct-overlapped domains.
#[must_use]
pub fn partition_template_atom_domains(
    input: &Domak3dInput<'_>,
    dssp_source: DomakDsspProvider<'_>,
) -> TemplateDomakAtomDomains {
    let n_atoms = input.atoms.len();
    let mut atom_domain = vec![None; n_atoms];
    if n_atoms < MIN_DOMAK_MAPPED_ATOMS {
        return TemplateDomakAtomDomains {
            domain_count: u16::from(n_atoms > 0),
            atom_domain: vec![(n_atoms > 0).then_some(0); n_atoms],
        };
    }
    let exp_z = input.quality.exp_bfactor_z_scores(n_atoms);
    let canon_gaps = canonicalize_polymer_gap_runs(input.gap_runs, n_atoms);
    let dom_atoms = collect_template_globular_atoms(
        input,
        exp_z.as_deref(),
        canon_gaps.as_ref(),
        n_atoms,
        dssp_source,
    );
    if dom_atoms.is_empty() {
        return TemplateDomakAtomDomains {
            domain_count: 1,
            atom_domain: vec![Some(0); n_atoms],
        };
    }
    let partition = partition_template_globular_atoms(&dom_atoms);
    for (idx, atom) in dom_atoms.iter().enumerate() {
        let a_idx = usize::from(atom.template_pos1.get().saturating_sub(1));
        if let Some(slot) = atom_domain.get_mut(a_idx) {
            *slot = partition.domain_of.get(idx).copied();
        }
    }
    TemplateDomakAtomDomains {
        domain_count: partition.domain_count.max(1),
        atom_domain,
    }
}

#[must_use]
pub fn detect_interior_dssp_sse_deletion(
    input: &Domak3dInput<'_>,
) -> Option<DomakTemplateCompleteness> {
    match evaluate_template_completeness(input, DomakDsspProvider::Compute, false) {
        dc @ DomakTemplateCompleteness::InteriorSseDeletion { .. } => Some(dc),
        _ => None,
    }
}

fn prescan_crop_globular_drop(
    base_input: &Domak3dInput<'_>,
    cropped_atom_to_construct: &[Option<ConstructPos0>],
    exp_z: Option<&[f32]>,
) -> Option<usize> {
    let mut total_glob = 0usize;
    let mut crop_ret_total = 0usize;
    let mut dropped_by_crop = 0usize;
    for (a_idx, atom) in base_input.atoms.iter().enumerate() {
        if !atom.ca.iter().all(|c| c.is_finite())
            || !base_input.quality.is_globular_structured_at(exp_z, a_idx)
        {
            continue;
        }
        total_glob += 1;
        let base_ret = base_input
            .atom_to_construct
            .get(a_idx)
            .copied()
            .flatten()
            .is_some_and(|c0| c0.as_usize() < base_input.construct_len);
        let crop_ret = cropped_atom_to_construct
            .get(a_idx)
            .copied()
            .flatten()
            .is_some_and(|c0| c0.as_usize() < base_input.construct_len);
        if crop_ret {
            crop_ret_total += 1;
        } else if base_ret {
            dropped_by_crop += 1;
        }
    }
    if dropped_by_crop == 0
        || total_glob < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS
        || crop_ret_total < MIN_COMPLETENESS_RETAINED_ATOMS
        || total_glob.saturating_sub(crop_ret_total) < MIN_COMPLETENESS_MISSING_ATOMS
    {
        return None;
    }
    Some(total_glob)
}

/// Single-partition per-domain monotonic auto-crop guard (`INV-CROP-DOMAIN-GUARD-1`).
///
/// Computes the DOMAK (`SV >= 50.0`) partition **once** on the template's masked globular atoms,
/// then returns `true` (veto crop) iff **any** autonomous domain `d` both meets the `< 75%`
/// single-domain truncation criterion under `cropped_atom_to_construct` AND strictly loses
/// retained globular atoms on that same domain relative to `baseline_atom_to_construct`.
#[must_use]
fn count_severed_intra_domain_contacts(
    partition: &DomakPartition,
    contact_pairs: &[(usize, usize)],
    base_retained_flags: &[bool],
    crop_retained_flags: &[bool],
) -> Vec<u32> {
    let dom_count = usize::from(partition.domain_count);
    let mut broken_contacts = vec![0u32; dom_count];
    for &(i, j) in contact_pairs {
        let di = usize::from(partition.domain_of[i]);
        let dj = usize::from(partition.domain_of[j]);
        if di != dj || di >= dom_count {
            continue;
        }
        let i_kept = crop_retained_flags[i];
        let j_kept = crop_retained_flags[j];
        let i_excised = base_retained_flags[i] && !i_kept;
        let j_excised = base_retained_flags[j] && !j_kept;
        if (i_kept && j_excised) || (j_kept && i_excised) {
            broken_contacts[di] = broken_contacts[di].saturating_add(1);
        }
    }
    broken_contacts
}

#[must_use]
pub fn template_crop_induces_domain_truncation(
    base_input: &Domak3dInput<'_>,
    cropped_atom_to_construct: &[Option<ConstructPos0>],
    dssp_source: DomakDsspProvider<'_>,
) -> bool {
    let n_atoms = base_input.atoms.len();
    if n_atoms < MIN_COMPLETENESS_TEMPLATE_GLOBULAR_ATOMS || base_input.construct_len == 0 {
        return false;
    }
    let exp_z = base_input.quality.exp_bfactor_z_scores(n_atoms);
    let Some(total_glob) =
        prescan_crop_globular_drop(base_input, cropped_atom_to_construct, exp_z.as_deref())
    else {
        return false;
    };
    let canon_gaps = canonicalize_polymer_gap_runs(base_input.gap_runs, n_atoms);
    let gaps = canon_gaps.as_ref();
    let mut dom_atoms = Vec::with_capacity(total_glob);
    let mut base_retained_flags = Vec::with_capacity(total_glob);
    let mut crop_retained_flags = Vec::with_capacity(total_glob);
    collect_globular_atoms_core(base_input, exp_z.as_deref(), gaps, dssp_source, |v| {
        let Some(tpos1) = ConstructPos1::try_from_usize(v.a_idx + 1) else {
            return;
        };
        let base_c0 = base_input
            .atom_to_construct
            .get(v.a_idx)
            .copied()
            .flatten()
            .filter(|c0| c0.as_usize() < base_input.construct_len);
        let crop_c0 = cropped_atom_to_construct
            .get(v.a_idx)
            .copied()
            .flatten()
            .filter(|c0| c0.as_usize() < base_input.construct_len);
        dom_atoms.push(TemplateGlobularAtom {
            ca: v.ca,
            template_pos1: tpos1,
            polymer_pos1: v.polymer_pos1,
            ss: v.ss,
            construct_pos0: crop_c0,
            preceded_by_gap: v.preceded_by_gap,
        });
        base_retained_flags.push(base_c0.is_some());
        crop_retained_flags.push(crop_c0.is_some());
    });

    let (partition, contact_pairs) = partition_template_globular_atoms_with_contacts(&dom_atoms);
    let dom_count = usize::from(partition.domain_count);
    let mut dom_len = vec![0usize; dom_count];
    let mut ret_base = vec![0usize; dom_count];
    let mut ret_crop = vec![0usize; dom_count];
    for (idx, &dom_id) in partition.domain_of.iter().enumerate() {
        let d = usize::from(dom_id);
        if d >= dom_count {
            continue;
        }
        dom_len[d] += 1;
        if base_retained_flags[idx] {
            ret_base[d] += 1;
        }
        if crop_retained_flags[idx] {
            ret_crop[d] += 1;
        }
    }
    let broken_contacts = count_severed_intra_domain_contacts(
        &partition,
        &contact_pairs,
        &base_retained_flags,
        &crop_retained_flags,
    );
    (0..dom_count).any(|d| {
        ret_crop[d] < ret_base[d]
            && broken_contacts[d] >= MIN_DOMAK_DISCONT_STITCH_CONTACTS
            && domain_counts_are_truncated_fallback(
                dom_len[d],
                ret_crop[d],
                MIN_COMPLETENESS_RETAINED_ATOMS,
            )
    })
}

fn collect_mapped_globular_atoms(
    input: &Domak3dInput<'_>,
    dssp_source: DomakDsspProvider<'_>,
) -> Vec<MappedGlobularAtom> {
    let construct_len = input.construct_len;
    let n_atoms = input.atoms.len();
    if n_atoms < MIN_DOMAK_MAPPED_ATOMS || construct_len < MIN_DOMAK_MAPPED_ATOMS {
        return Vec::new();
    }
    let exp_z = input.quality.exp_bfactor_z_scores(n_atoms);
    let canon_gaps = canonicalize_polymer_gap_runs(input.gap_runs, n_atoms);
    let gaps = canon_gaps.as_ref();
    let mut out = Vec::with_capacity(n_atoms);
    let mut prev_c1 = 0u16;
    collect_globular_atoms_core(input, exp_z.as_deref(), gaps, dssp_source, |v| {
        let Some(c0) = input
            .atom_to_construct
            .get(v.a_idx)
            .copied()
            .flatten()
            .map(ConstructPos0::as_usize)
        else {
            return;
        };
        if c0 >= construct_len {
            return;
        }
        let Some(c1) = u16::try_from(c0 + 1).ok().and_then(ConstructPos1::new) else {
            return;
        };
        if c1.get() <= prev_c1 {
            return;
        }
        prev_c1 = c1.get();
        out.push(MappedGlobularAtom {
            ca: v.ca,
            construct_pos1: c1,
            polymer_pos1: v.polymer_pos1,
            ss: v.ss,
            preceded_by_gap: v.preceded_by_gap,
        });
    });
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

/// Computes per-local-cut admissibility for an ascending `subset` of original atom indices.
/// Enforces both Kabsch–Sander DSSP SSE non-splitting and the inductive discontinuous-seam
/// separation invariant (`INV-W4A-DOMAK-2CUT-2`): a cut `k` is allowed iff it either sits directly
/// on an existing internal excision seam (`subset[k] != subset[k - 1] + 1`) OR lies strictly inside
/// its enclosing contiguous run `[run_lo, run_hi)` at distance `>= MIN_DOMAK_DISCONT_SEG_ATOMS`
/// (`25`) from both run boundaries without bisecting a contiguous DSSP Helix/Sheet element.
fn build_subset_cut_allowed(mapped: &[MappedGlobularAtom], subset: &[usize]) -> Vec<bool> {
    let m = subset.len();
    let mut cut_allowed = vec![false; m];
    let mut run_lo = 0usize;
    while run_lo < m {
        let mut run_hi = run_lo + 1;
        while run_hi < m && subset[run_hi] == subset[run_hi - 1] + 1 {
            run_hi += 1;
        }
        if run_lo > 0 {
            cut_allowed[run_lo] = true;
        }
        let min_k = run_lo.saturating_add(MIN_DOMAK_DISCONT_SEG_ATOMS);
        let max_k = run_hi.saturating_sub(MIN_DOMAK_DISCONT_SEG_ATOMS);
        if min_k <= max_k {
            for k in min_k..=max_k {
                cut_allowed[k] = !cut_slices_contiguous_dssp_sse(mapped, subset[k]);
            }
        }
        run_lo = run_hi;
    }
    cut_allowed
}

/// Builds $O(m + |C|)$ flat 1D CSR contact tables and prefix/suffix arrays for an ascending `subset`
/// of original atom indices, reusing `pos_in_subset` (`u32::MAX` sentinel) with zero $O(m^2)$
/// allocation (`INV-W4A-DOMAK-2CUT-1`).
fn build_subset_contacts(
    mapped: &[MappedGlobularAtom],
    subset: &[usize],
    pos_in_subset: &mut [u32],
    contact_pairs: &[(usize, usize)],
) -> Option<DomakSubsetContacts> {
    let m = subset.len();
    if m < 2 * MIN_DOMAK_GLOBULE_ATOMS {
        return None;
    }
    for (local, &orig) in subset.iter().enumerate() {
        pos_in_subset[orig] = u32::try_from(local).ok()?;
    }

    let mut start_hist = vec![0u32; m];
    let mut end_hist = vec![0u32; m];
    let mut total = 0u32;
    for &(i, j) in contact_pairs {
        let u = pos_in_subset[i];
        let v = pos_in_subset[j];
        if u != u32::MAX && v != u32::MAX {
            start_hist[u as usize] = start_hist[u as usize].saturating_add(1);
            end_hist[v as usize] = end_hist[v as usize].saturating_add(1);
            total = total.saturating_add(1);
        }
    }
    if total == 0 {
        for &orig in subset {
            pos_in_subset[orig] = u32::MAX;
        }
        return None;
    }

    let mut prefix_aa = vec![0u32; m + 1];
    for idx in 0..m {
        prefix_aa[idx + 1] = prefix_aa[idx].saturating_add(end_hist[idx]);
    }
    let mut suffix_bb = vec![0u32; m + 1];
    for idx in (0..m).rev() {
        suffix_bb[idx] = suffix_bb[idx + 1].saturating_add(start_hist[idx]);
    }

    let mut csr_offsets = vec![0u32; m + 1];
    for idx in 0..m {
        csr_offsets[idx + 1] = csr_offsets[idx].saturating_add(start_hist[idx]);
    }
    let mut csr_cursor = csr_offsets[..m].to_vec();
    let mut csr_targets = vec![0u32; total as usize];
    for &(i, j) in contact_pairs {
        let u = pos_in_subset[i];
        let v = pos_in_subset[j];
        if u != u32::MAX && v != u32::MAX {
            let slot = csr_cursor[u as usize] as usize;
            csr_targets[slot] = v;
            csr_cursor[u as usize] += 1;
        }
    }
    for &orig in subset {
        pos_in_subset[orig] = u32::MAX;
    }

    let cut_allowed = build_subset_cut_allowed(mapped, subset);
    Some(DomakSubsetContacts {
        len: m,
        total,
        end_hist,
        prefix_aa,
        suffix_bb,
        csr_offsets,
        csr_targets,
        cut_allowed,
    })
}

fn find_best_1cut_in_subset(contacts: &DomakSubsetContacts) -> Option<usize> {
    let m = contacts.len;
    let k_lo = MIN_DOMAK_GLOBULE_ATOMS;
    let k_hi = m - MIN_DOMAK_GLOBULE_ATOMS;
    let mut scores = vec![0.0f64; m];
    let mut n_ab_vec = vec![u32::MAX; m];
    let mut valid = vec![false; m];
    for k in k_lo..=k_hi {
        let n_aa = contacts.prefix_aa[k];
        let n_bb = contacts.suffix_bb[k];
        let n_ab = contacts.total.saturating_sub(n_aa.saturating_add(n_bb));
        let eff_ab = f64::from(n_ab.max(1));
        let s_k = (f64::from(n_aa) * f64::from(n_bb)) / (eff_ab * eff_ab);
        scores[k] = s_k;
        n_ab_vec[k] = n_ab;
        valid[k] = contacts.cut_allowed[k] && s_k >= DOMAK_MIN_SPLIT_SCORE;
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
    best_cand.map(|c| c.cut_idx)
}

/// Evaluates canonical Siddiqui & Barton (1995) 2-cut discontinuous DOMAK split value
/// `SV(A, B) = (I_A / max(1, E_AB)) * (I_B / max(1, E_AB))` for `A = [0, a) U [b, m)` and
/// `B = [a, b)`, requiring direct 3D stitching `E(A1, A2) >= MIN_DOMAK_DISCONT_STITCH_CONTACTS`
/// (`INV-W4A-DOMAK-2CUT-1`, `INV-W4A-DOMAK-2CUT-2`).
#[inline]
fn eval_2cut_score(
    contacts: &DomakSubsetContacts,
    a: usize,
    b: usize,
    e_a1_b: u32,
    i_b: u32,
) -> Option<(f64, u32)> {
    let i_a1 = contacts.prefix_aa[a];
    let i_a2 = contacts.suffix_bb[b];
    let cross_a = contacts
        .total
        .saturating_sub(i_a1.saturating_add(contacts.suffix_bb[a]));
    let e_a1_a2 = cross_a.saturating_sub(e_a1_b);
    if e_a1_a2 < MIN_DOMAK_DISCONT_STITCH_CONTACTS {
        return None;
    }
    let i_a = i_a1.saturating_add(i_a2).saturating_add(e_a1_a2);
    let len_b = b.saturating_sub(a);
    let len_a = contacts.len.saturating_sub(len_b);
    let i_a_scaled = usize::try_from(i_a)
        .unwrap_or(usize::MAX)
        .saturating_mul(DOMAK_2CUT_MIN_INTRA_CONTACTS_DEN);
    let i_b_scaled = usize::try_from(i_b)
        .unwrap_or(usize::MAX)
        .saturating_mul(DOMAK_2CUT_MIN_INTRA_CONTACTS_DEN);
    if i_a_scaled < len_a.saturating_mul(DOMAK_2CUT_MIN_INTRA_CONTACTS_NUM)
        || i_b_scaled < len_b.saturating_mul(DOMAK_2CUT_MIN_INTRA_CONTACTS_NUM)
    {
        return None;
    }
    let e_b_a2 = contacts.suffix_bb[a].saturating_sub(i_b.saturating_add(i_a2));
    let e_ab = e_a1_b.saturating_add(e_b_a2);
    if e_a1_a2.saturating_mul(2) < e_ab
        || i_a.min(i_b) < e_ab.saturating_mul(DOMAK_2CUT_MIN_DOMAIN_AUTONOMY)
    {
        return None;
    }
    let eff_ab = f64::from(e_ab.max(1));
    let sv = (f64::from(i_a) * f64::from(i_b)) / (eff_ab * eff_ab);
    (sv >= DOMAK_MIN_2CUT_SPLIT_SCORE).then_some((sv, e_ab))
}

/// Centers a winning 2-cut candidate `(cut_a, cut_b)` onto the midpoint of its 1D near-peak
/// (`>= 0.98 * peak_score`, minimum `n_ab`) plateau along `a` then `b` in $O(m + |C|)$ time
/// (`INV-W4A-DOMAK-2CUT-2`).
fn center_2cut_on_plateau(contacts: &DomakSubsetContacts, best: Candidate2Cut) -> (usize, usize) {
    let m = contacts.len;
    let a_min = MIN_DOMAK_DISCONT_SEG_ATOMS;
    let b_max = m - MIN_DOMAK_DISCONT_SEG_ATOMS;
    let near_peak_floor = DOMAK_NEAR_PEAK_FRAC * best.peak_score;

    // 1D plateau centering along `a` at fixed `b = best.cut_b` using `E(A1, B) = prefix_aa[b] - I(A1) - I(B)`.
    let b_fix = best.cut_b;
    let mut sub_start = vec![0u32; b_fix];
    for (u, slot) in sub_start.iter_mut().enumerate() {
        let s = contacts.csr_offsets[u] as usize;
        let e = contacts.csr_offsets[u + 1] as usize;
        for &v in &contacts.csr_targets[s..e] {
            if (v as usize) < b_fix {
                *slot = slot.saturating_add(1);
            }
        }
    }
    let mut suffix_sub = vec![0u32; b_fix + 1];
    for u in (0..b_fix).rev() {
        suffix_sub[u] = suffix_sub[u + 1].saturating_add(sub_start[u]);
    }
    let a_upper = b_fix - MIN_DOMAK_2CUT_INSERT_ATOMS;
    let a_in_plateau = |a: usize| -> bool {
        if a < a_min || a > a_upper || !contacts.cut_allowed[a] {
            return false;
        }
        let i_b = suffix_sub[a];
        let e_a1_b =
            contacts.prefix_aa[b_fix].saturating_sub(contacts.prefix_aa[a].saturating_add(i_b));
        eval_2cut_score(contacts, a, b_fix, e_a1_b, i_b)
            .is_some_and(|(sv, e_ab)| sv >= near_peak_floor && e_ab == best.n_ab)
    };
    let mut a_lo = best.cut_a;
    while a_lo > a_min && a_in_plateau(a_lo - 1) {
        a_lo -= 1;
    }
    let mut a_hi = best.cut_a;
    while a_hi < a_upper && a_in_plateau(a_hi + 1) {
        a_hi += 1;
    }
    let a_mid = usize::midpoint(a_lo, a_hi);

    // 1D plateau centering along `b` at fixed `a = a_mid` via $O(m + |C|)$ forward sweep.
    let mut from_left_end = vec![0u32; m];
    for u in 0..a_mid {
        let s = contacts.csr_offsets[u] as usize;
        let e = contacts.csr_offsets[u + 1] as usize;
        for &v in &contacts.csr_targets[s..e] {
            from_left_end[v as usize] = from_left_end[v as usize].saturating_add(1);
        }
    }
    let b_lower = a_mid + MIN_DOMAK_2CUT_INSERT_ATOMS;
    let mut b_plateau = vec![false; m];
    let mut e_a1_b = 0u32;
    let mut i_b = 0u32;
    for (b, slot) in b_plateau
        .iter_mut()
        .enumerate()
        .take(b_max + 1)
        .skip(a_mid + 1)
    {
        let r = b - 1;
        let fl = from_left_end[r];
        e_a1_b = e_a1_b.saturating_add(fl);
        i_b = i_b.saturating_add(contacts.end_hist[r].saturating_sub(fl));
        if b >= b_lower && contacts.cut_allowed[b] {
            *slot = eval_2cut_score(contacts, a_mid, b, e_a1_b, i_b)
                .is_some_and(|(sv, e_ab)| sv >= near_peak_floor && e_ab == best.n_ab);
        }
    }
    if !b_plateau[b_fix] {
        return (best.cut_a, best.cut_b);
    }
    let mut b_lo = b_fix;
    while b_lo > b_lower && b_plateau[b_lo - 1] {
        b_lo -= 1;
    }
    let mut b_hi = b_fix;
    while b_hi < b_max && b_plateau[b_hi + 1] {
        b_hi += 1;
    }
    let b_mid = usize::midpoint(b_lo, b_hi);
    if b_plateau[b_mid] {
        (a_mid, b_mid)
    } else {
        (best.cut_a, best.cut_b)
    }
}

/// Evaluates all valid 2-cut discontinuous partitions `A = [0, a) U [b, m)`, `B = [a, b)` in
/// $O(m^2)$ worst-case time and strictly $O(m)$ working memory using an L1-cached sweep-line over
/// `contacts` (`INV-W4A-DOMAK-2CUT-1`, `INV-W4A-DOMAK-2CUT-2`).
fn find_best_2cut_in_subset(contacts: &DomakSubsetContacts) -> Option<(usize, usize)> {
    let m = contacts.len;
    let min_m = MIN_DOMAK_2CUT_INSERT_ATOMS + 2 * MIN_DOMAK_DISCONT_SEG_ATOMS;
    if m < min_m {
        return None;
    }
    let a_min = MIN_DOMAK_DISCONT_SEG_ATOMS;
    let b_max = m - MIN_DOMAK_DISCONT_SEG_ATOMS;
    let a_max = b_max - MIN_DOMAK_2CUT_INSERT_ATOMS;

    let mut from_left_end = vec![0u32; m];
    for u in 0..a_min {
        let s = contacts.csr_offsets[u] as usize;
        let e = contacts.csr_offsets[u + 1] as usize;
        for &v in &contacts.csr_targets[s..e] {
            from_left_end[v as usize] = from_left_end[v as usize].saturating_add(1);
        }
    }

    let mut best: Option<Candidate2Cut> = None;
    for a in a_min..=a_max {
        if contacts.cut_allowed[a] {
            let b_min = a + MIN_DOMAK_2CUT_INSERT_ATOMS;
            let mut e_a1_b = 0u32;
            let mut i_b = 0u32;
            for b in (a + 1)..=b_max {
                let r = b - 1;
                let fl = from_left_end[r];
                e_a1_b = e_a1_b.saturating_add(fl);
                i_b = i_b.saturating_add(contacts.end_hist[r].saturating_sub(fl));
                if b >= b_min
                    && contacts.cut_allowed[b]
                    && let Some((sv, e_ab)) = eval_2cut_score(contacts, a, b, e_a1_b, i_b)
                {
                    let replace = best.is_none_or(|prev| {
                        sv.total_cmp(&prev.peak_score)
                            .then_with(|| prev.n_ab.cmp(&e_ab))
                            .then_with(|| prev.cut_a.cmp(&a))
                            .then_with(|| prev.cut_b.cmp(&b))
                            .is_gt()
                    });
                    if replace {
                        best = Some(Candidate2Cut {
                            cut_a: a,
                            cut_b: b,
                            peak_score: sv,
                            n_ab: e_ab,
                        });
                    }
                }
            }
        }
        let s = contacts.csr_offsets[a] as usize;
        let e = contacts.csr_offsets[a + 1] as usize;
        for &v in &contacts.csr_targets[s..e] {
            from_left_end[v as usize] = from_left_end[v as usize].saturating_add(1);
        }
    }
    best.map(|cand| center_2cut_on_plateau(contacts, cand))
}

fn find_best_domak_split_in_subset(contacts: &DomakSubsetContacts) -> Option<DomakSplitKind> {
    // 1-cut-first precedence preserves contiguous multi-domain boundary IoU (`INV-W4A-DOMAK-2CUT-2`).
    if let Some(cut_idx) = find_best_1cut_in_subset(contacts) {
        return Some(DomakSplitKind::OneCut(cut_idx));
    }
    find_best_2cut_in_subset(contacts).map(|(cut_a, cut_b)| DomakSplitKind::TwoCut { cut_a, cut_b })
}

fn select_recursive_domak_domains(
    mapped: &[MappedGlobularAtom],
    contact_pairs: &[(usize, usize)],
) -> DomakPartition {
    let n = mapped.len();
    if n < 2 * MIN_DOMAK_GLOBULE_ATOMS {
        return DomakPartition::single(n);
    }

    let mut domain_of = vec![0u16; n];
    let mut domain_count = 1u16;
    let mut stack = vec![0u16];
    let mut subset_buf = Vec::with_capacity(n);
    let mut pos_in_subset = vec![u32::MAX; n];

    while let Some(cur_dom) = stack.pop() {
        if domain_count == u16::MAX {
            break;
        }
        subset_buf.clear();
        for (idx, &d) in domain_of.iter().enumerate() {
            if d == cur_dom {
                subset_buf.push(idx);
            }
        }
        if subset_buf.len() < 2 * MIN_DOMAK_GLOBULE_ATOMS {
            continue;
        }
        let Some(contacts) =
            build_subset_contacts(mapped, &subset_buf, &mut pos_in_subset, contact_pairs)
        else {
            continue;
        };
        let Some(split) = find_best_domak_split_in_subset(&contacts) else {
            continue;
        };
        let new_dom = domain_count;
        domain_count += 1;
        match split {
            DomakSplitKind::OneCut(k) => {
                for &orig in &subset_buf[k..] {
                    domain_of[orig] = new_dom;
                }
            }
            DomakSplitKind::TwoCut { cut_a, cut_b } => {
                for &orig in &subset_buf[cut_a..cut_b] {
                    domain_of[orig] = new_dom;
                }
            }
        }
        stack.push(cur_dom);
        stack.push(new_dom);
    }

    // Canonicalize domain IDs in deterministic ascending order of first atom index.
    let mut remap = vec![u16::MAX; usize::from(domain_count)];
    let mut next_id = 0u16;
    for d in &mut domain_of {
        let slot = &mut remap[usize::from(*d)];
        if *slot == u16::MAX {
            *slot = next_id;
            next_id += 1;
        }
        *d = *slot;
    }

    let mut cuts = Vec::new();
    for idx in 1..n {
        if domain_of[idx] != domain_of[idx - 1] {
            cuts.push(idx);
        }
    }
    DomakPartition {
        domain_of,
        domain_count: next_id,
        cuts,
    }
}

fn select_recursive_domak_cuts(
    mapped: &[MappedGlobularAtom],
    contact_pairs: &[(usize, usize)],
) -> Vec<usize> {
    select_recursive_domak_domains(mapped, contact_pairs).cuts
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

/// Enforces `INV-W8-2` on a candidate `domak3d` construct span `[start_1b..=end_1b]`:
/// splits the mapped globular-structured atoms inside `[start_1b..=end_1b]` at any internal void
/// `> MAX_DOMAK_INTERNAL_VOID_AA` (`40 aa`) and returns the densest qualifying sub-run satisfying:
/// 1. `structured_atoms >= MIN_DOMAK_GLOBULE_ATOMS` (`40`),
/// 2. `structured_atoms * 2 >= span_len` (`>= 50%` globular-structured density), and
/// 3. max consecutive internal gap `<= 40 aa`.
fn validate_or_trim_domak_domain_span(
    mapped: &[MappedGlobularAtom],
    start_1b: u16,
    end_1b: u16,
) -> Option<ConstructSpan1> {
    if start_1b == 0 || end_1b < start_1b {
        return None;
    }
    let lo = mapped.partition_point(|m| m.construct_pos1.get() < start_1b);
    let hi = mapped.partition_point(|m| m.construct_pos1.get() <= end_1b);
    let slice = &mapped[lo..hi];
    if slice.len() < MIN_DOMAK_GLOBULE_ATOMS {
        return None;
    }
    let mut best: Option<(usize, usize, ConstructSpan1)> = None;
    let mut run_lo = 0usize;
    while run_lo < slice.len() {
        let mut run_hi = run_lo + 1;
        while run_hi < slice.len() {
            let prev = slice[run_hi - 1].construct_pos1.get();
            let cur = slice[run_hi].construct_pos1.get();
            let gap = cur.saturating_sub(prev).saturating_sub(1);
            if gap > MAX_DOMAK_INTERNAL_VOID_AA {
                break;
            }
            run_hi += 1;
        }
        let structured_count = run_hi - run_lo;
        if structured_count >= MIN_DOMAK_GLOBULE_ATOMS {
            let s1 = slice[run_lo].construct_pos1.get();
            let e1 = slice[run_hi - 1].construct_pos1.get();
            let span_len = usize::from(e1.saturating_sub(s1)) + 1;
            if structured_count.saturating_mul(2) >= span_len
                && let Some(span) = ConstructSpan1::from_raw_1based(s1, e1)
            {
                let cand = (structured_count, span_len, span);
                let replace = best.is_none_or(|(p_cnt, p_len, p_sp)| {
                    (structured_count, span_len) > (p_cnt, p_len)
                        || ((structured_count, span_len) == (p_cnt, p_len)
                            && span.start_1based() < p_sp.start_1based())
                });
                if replace {
                    best = Some(cand);
                }
            }
        }
        run_lo = run_hi;
    }
    best.map(|(_, _, span)| span)
}

fn project_domak_cuts_to_construct_domains(
    mapped: &[MappedGlobularAtom],
    coord_8a: &[u16],
    cuts: &[usize],
    construct_len: usize,
) -> Vec<ConstructSpan1> {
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
    let mut domains: Vec<ConstructSpan1> = Vec::with_capacity(valid_boundaries.len() + 1);
    let mut cur_start = first_c1;
    for &(left_end, right_start) in &valid_boundaries {
        if let Some(span) = validate_or_trim_domak_domain_span(mapped, cur_start, left_end) {
            domains.push(span);
        }
        cur_start = right_start;
    }
    if let Some(span) = validate_or_trim_domak_domain_span(mapped, cur_start, last_c1) {
        domains.push(span);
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
    use crate::dssp::DsspAssignment;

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
        let build_case = |gap_at_run_lo: u32, q_span_across_run: usize| -> Option<(u16, u16)> {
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
            let dom_indices: Vec<usize> = (0..60).collect();
            detect_single_domain_interior_dssp_sse_deletion(&dom_atoms, &dom_indices)
        };

        // 1. Small flanking crystal gap (G = 4 < 8) retained in construct (q_span = G + 1 = 5),
        //    10-aa buried core strand deleted (t_polymer_span = 15 >= 5 + 8 = 13) -> DETECTED!
        assert_eq!(build_case(4, 5), Some((10, 10)));

        // 2. Small flanking crystal gap (G = 4 < 8) deleted next to same-length divergent 10-aa
        //    strand (q_span = 11, t_polymer_span = 15 < 11 + 8 = 19) -> REJECTED (zero FP)!
        assert_eq!(build_case(4, 11), None);

        // 3. Large flanking crystal gap (G = 12 >= 8) deleted next to same-length divergent 10-aa
        //    strand (q_span = 11, conservative t_atom_span = 11 < 11 + 8 = 19) -> REJECTED (zero FP)!
        assert_eq!(build_case(12, 11), None);

        // 4. Large flanking crystal gap (G = 12 >= 8) with joint gap + 10-aa buried core excision
        //    (q_span = 1, conservative t_atom_span = 11 >= 1 + 8 = 9) -> DETECTED!
        assert_eq!(build_case(12, 1), Some((10, 10)));
    }

    fn build_inserted_discontinuous_pairs() -> Vec<(usize, usize)> {
        // Host domain A = A1 (0..60) U A2 (140..200) with realistic globular intra-segment packing
        // and strong A1<->A2 3D core stitching (90 distinct contacts so every 1-cut fails
        // SV_1 < 50.0 and A1/A2 remain one unified discontinuous fold), plus compact globular
        // inserted domain B = (60..140) with weak A<->B contacts (6 contacts).
        let mut pairs = Vec::new();
        for &(lo, hi) in &[(0usize, 60usize), (60, 140), (140, 200)] {
            for i in lo..hi {
                for j in (i + 5)..hi.min(i + 10) {
                    pairs.push((i, j));
                }
            }
        }
        // Long-range hydrophobic-core contacts inside inserted domain B (60..140) so B is one fold
        for k in 0..35usize {
            pairs.push((62 + k, 102 + k));
            pairs.push((62 + k, 104 + k));
        }
        // Strong 3D stitching between A1 (0..60) and A2 (140..200): 90 distinct contacts
        for k in 0..30usize {
            pairs.push((10 + k, 150 + k));
            pairs.push((10 + k, 155 + k));
            pairs.push((10 + k, 160 + k));
        }
        // Weak inter-domain interface between A and B: 6 contacts total
        for k in 0..3usize {
            pairs.push((50 + k, 65 + k));
            pairs.push((130 + k, 145 + k));
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }

    #[test]
    fn test_domak_2cut_inserted_discontinuous_domain_and_projection() {
        let pairs = build_inserted_discontinuous_pairs();
        let mapped = mk_loop_chain(200);
        let mut pos_buf = vec![u32::MAX; 200];
        let all_idx: Vec<usize> = (0..200).collect();
        let contacts = build_subset_contacts(&mapped, &all_idx, &mut pos_buf, &pairs)
            .expect("non-empty contacts");
        assert!(
            find_best_1cut_in_subset(&contacts).is_none(),
            "1-cut must fail when A1 and A2 share 60 core-stitching contacts"
        );
        let part = select_recursive_domak_domains(&mapped, &pairs);
        assert_eq!(part.domain_count, 2);
        assert_eq!(part.cuts, vec![60, 140]);
        assert!(part.domain_of[0..60].iter().all(|&d| d == 0));
        assert!(part.domain_of[60..140].iter().all(|&d| d == 1));
        assert!(part.domain_of[140..200].iter().all(|&d| d == 0));

        let coord_8a = vec![10u16; 200];
        let spans = project_domak_cuts_to_construct_domains(&mapped, &coord_8a, &part.cuts, 200);
        assert_eq!(spans.len(), 3, "2-cut must emit 3 ordered spans: {spans:?}");
        assert!(
            spans[0].end_1based() < spans[1].start_1based()
                && spans[1].end_1based() < spans[2].start_1based()
        );
    }

    #[test]
    fn test_domak_2cut_recursive_multidomain_and_seam_separation() {
        // (a) 3-domain architecture: D0 (0..70) + A1 (70..120) + B (120..200) + A2 (200..250).
        let mut pairs = Vec::new();
        for &(lo, hi) in &[(0usize, 70usize), (70, 120), (120, 200), (200, 250)] {
            for i in lo..hi {
                for j in (i + 5)..hi.min(i + 10) {
                    pairs.push((i, j));
                }
            }
        }
        // Long-range hydrophobic-core contacts inside inserted domain B (120..200)
        for k in 0..35usize {
            pairs.push((122 + k, 162 + k));
            pairs.push((122 + k, 164 + k));
        }
        // Strong A1<->A2 core stitching (75 distinct contacts -> SV_1(A1, A2) << 50.0)
        for k in 0..25usize {
            pairs.push((75 + k, 205 + k));
            pairs.push((75 + k, 210 + k));
            pairs.push((75 + k, 215 + k));
        }
        // Weak inter-domain links
        pairs.push((60, 75));
        pairs.push((115, 125));
        pairs.push((195, 205));
        pairs.sort_unstable();
        pairs.dedup();

        let mapped = mk_loop_chain(250);
        let part = select_recursive_domak_domains(&mapped, &pairs);
        assert_eq!(part.domain_count, 3);
        assert_eq!(part.cuts, vec![70, 120, 200]);
        assert_eq!(part.domain_of[70], part.domain_of[200]);
        assert_ne!(part.domain_of[0], part.domain_of[70]);
        assert_ne!(part.domain_of[120], part.domain_of[70]);

        // (b) Discontinuous-subset seam-separation invariant (`INV-W4A-DOMAK-2CUT-2`):
        // Subset A = [0..40) U [120..210) (total len 130) has an internal seam at local idx 40.
        // Run 0..40 (len 40 < 50) has no interior cut with >= 25 aa on both sides; run 40..130
        // (len 90) allows interior cuts strictly in 65..=105 (`>= 25 aa` from seam 40 and end 130).
        let subset: Vec<usize> = (0..40).chain(120..210).collect();
        let allowed = build_subset_cut_allowed(&mapped, &subset);
        assert!(allowed[40], "Exact existing excision seam must be allowed");
        for (k, &is_ok) in allowed.iter().enumerate().take(40).skip(1) {
            assert!(
                !is_ok,
                "Run 0..40 has length 40 < 50, so no interior cut {k} can keep >= 25 aa on both sides"
            );
        }
        for (k, &is_ok) in allowed.iter().enumerate().take(65).skip(41) {
            assert!(
                !is_ok,
                "Interior cut {k} is within < 25 aa of seam 40 and must be disallowed"
            );
        }
        assert!(
            allowed[65],
            "Interior cut 65 is >= 25 aa from both seam 40 and end 130"
        );
        for (k, &is_ok) in allowed.iter().enumerate().take(130).skip(106) {
            assert!(
                !is_ok,
                "Interior cut {k} is within < 25 aa of run end 130 and must be disallowed"
            );
        }
    }

    #[test]
    fn test_domak_2cut_single_domain_and_non_touching_terminal_peel_negative_controls() {
        // (a) Single dense globular domain (200 aa, strong long-range packing everywhere)
        let mut dense_pairs = Vec::new();
        for i in 0..200usize {
            for j in (i + 5)..200usize {
                if (j - i) <= 12 || ((i + j) % 7 == 0 && (j - i) <= 140) {
                    dense_pairs.push((i, j));
                }
            }
        }
        let mapped = mk_loop_chain(200);
        assert!(
            select_recursive_domak_cuts(&mapped, &dense_pairs).is_empty(),
            "Dense single globular domain must never oversplit under 1-cut or 2-cut"
        );

        // (b) Non-touching terminal peel: A1=[0..30), B=[30..170), A2=[170..200) with ZERO
        // A1<->A2 contacts (E(A1, A2) = 0 < MIN_DOMAK_DISCONT_STITCH_CONTACTS = 20), even though
        // unconstrained SV_2 would exceed threshold. Must be rejected by the 3D stitching guard!
        let mut peel_pairs = Vec::new();
        for &(lo, hi) in &[(0usize, 30usize), (30, 170), (170, 200)] {
            for i in lo..hi {
                for j in (i + 5)..hi.min(i + 15) {
                    peel_pairs.push((i, j));
                }
            }
        }
        // Only moderate cross-contacts preventing 1-cut, ZERO A1<->A2 contacts
        for k in 0..24usize {
            peel_pairs.push((5 + k, 35 + k));
            peel_pairs.push((140 + k, 170 + k));
        }
        peel_pairs.sort_unstable();
        peel_pairs.dedup();
        let mut pos_buf = vec![u32::MAX; 200];
        let all_idx: Vec<usize> = (0..200).collect();
        let contacts = build_subset_contacts(&mapped, &all_idx, &mut pos_buf, &peel_pairs)
            .expect("non-empty peel contacts");
        assert!(
            find_best_2cut_in_subset(&contacts).is_none(),
            "Non-touching terminal peel with E(A1, A2) == 0 must be rejected"
        );
    }

    #[test]
    fn test_domak_2cut_prohibits_cutting_buried_dssp_sse_on_either_cut() {
        let pairs = build_inserted_discontinuous_pairs();
        // Mark entire chain as one continuous DSSP alpha-helix -> neither 1-cut nor 2-cut may fire
        let all_helix: Vec<MappedGlobularAtom> = (0..200)
            .map(|i| {
                mk_atom(
                    [0.0, 0.0, 0.0],
                    u16::try_from(i + 1).expect("u16"),
                    SecondaryStructure::Helix,
                )
            })
            .collect();
        assert!(
            select_recursive_domak_cuts(&all_helix, &pairs).is_empty(),
            "2-cut DOMAK must never cut inside a continuous DSSP Helix"
        );

        // Place a buried DSSP Helix specifically spanning cut_a = 60 (55..65) and a buried DSSP
        // Sheet specifically spanning cut_b = 140 (135..145): any emitted cut must stay strictly
        // outside the SSE interiors (56..=64 and 136..=144).
        let mut mixed = mk_loop_chain(200);
        for atom in &mut mixed[55..65] {
            atom.ss = SecondaryStructure::Helix;
        }
        for atom in &mut mixed[135..145] {
            atom.ss = SecondaryStructure::Sheet;
        }
        let cuts = select_recursive_domak_cuts(&mixed, &pairs);
        for &c in &cuts {
            assert!(
                !cut_slices_contiguous_dssp_sse(&mixed, c),
                "2-cut boundary {c} illegally sliced a buried DSSP secondary-structure element"
            );
        }
    }

    #[test]
    fn test_domak_2cut_discontinuous_domain_completeness_excision_vs_isolated_insert() {
        let pairs = build_inserted_discontinuous_pairs();
        let mk_template_atoms =
            |retained_range: std::ops::Range<usize>| -> Vec<TemplateGlobularAtom> {
                (0..200usize)
                    .map(|i| TemplateGlobularAtom {
                        ca: [0.0, 0.0, 0.0],
                        template_pos1: ConstructPos1::try_from_usize(i + 1).expect("pos1"),
                        polymer_pos1: u32::try_from(i + 1).expect("u32"),
                        ss: SecondaryStructure::Helix,
                        construct_pos0: retained_range.contains(&i).then(|| {
                            ConstructPos0::try_from_usize(i - retained_range.start).expect("c0")
                        }),
                        preceded_by_gap: false,
                    })
                    .collect()
            };
        let mapped = mk_loop_chain(200);
        let part = select_recursive_domak_domains(&mapped, &pairs);
        assert_eq!(part.domain_count, 2);

        // Case 1: Clean isolated expression of inserted domain B (60..140) -> Complete!
        let insert_only = mk_template_atoms(60..140);
        for dom_id in 0..part.domain_count {
            let trunc = evaluate_single_domain_coverage_fallback(
                &insert_only,
                DomainMembership {
                    domain_of: &part.domain_of,
                    dom_id,
                },
                MIN_COMPLETENESS_RETAINED_ATOMS,
            );
            assert!(
                trunc.is_none(),
                "Clean isolated expression of inserted domain B must not trigger truncation: {trunc:?}"
            );
        }

        // Case 2: Bisecting discontinuous host domain A by retaining A1 + B (0..140) and excising
        // A2 (140..200) retains only 60/120 (50% < 75%) of host domain 0 -> TruncatedTemplateFallback!
        let chopped_host = mk_template_atoms(0..140);
        let trunc_host = evaluate_single_domain_coverage_fallback(
            &chopped_host,
            DomainMembership {
                domain_of: &part.domain_of,
                dom_id: 0,
            },
            MIN_COMPLETENESS_RETAINED_ATOMS,
        );
        assert_eq!(
            trunc_host,
            Some(DomakTemplateCompleteness::TruncatedTemplateFallback {
                retained_aa: 60,
                domain_aa: 120,
            }),
            "Excising A2 from discontinuous host domain A = A1 U A2 must trigger TruncatedTemplateFallback"
        );
    }

    #[test]
    fn test_count_severed_intra_domain_contacts_distinguishes_tm_separation_from_fold_bisection() {
        // Single unsplit DOMAK partition (120 residues): 0..60 and 60..120 have dense internal
        // contacts but zero cross-cut contacts (Type-I TM receptor ectodomain vs. IC domain).
        let part = DomakPartition::single(120);
        let mut contacts = Vec::new();
        for i in 0..50usize {
            contacts.push((i, i + 6));
            contacts.push((60 + i, 66 + i));
        }
        let base_ret = vec![true; 120];
        let mut crop_ret = vec![false; 120];
        crop_ret[..60].fill(true);

        let severed_clean =
            count_severed_intra_domain_contacts(&part, &contacts, &base_ret, &crop_ret);
        assert_eq!(
            severed_clean,
            vec![0],
            "Excising a non-contacting region across a TM helix must sever 0 3D contacts"
        );

        // Adding >= MIN_DOMAK_DISCONT_STITCH_CONTACTS cross-cut core contacts models a true fold bisection.
        for k in 0..24usize {
            contacts.push((30 + k, 60 + k));
        }
        let severed_bisect =
            count_severed_intra_domain_contacts(&part, &contacts, &base_ret, &crop_ret);
        assert_eq!(severed_bisect, vec![24]);
        assert!(severed_bisect[0] >= MIN_DOMAK_DISCONT_STITCH_CONTACTS);
    }

    fn make_compact_helical_template(
        n: usize,
    ) -> (
        Vec<BackboneResidueAtoms>,
        Vec<Residue>,
        Vec<u8>,
        DsspAssignment,
    ) {
        let residues = vec![Residue::A; n];
        let mut atoms = Vec::with_capacity(n);
        for i in 0..n {
            let x = ((i % 4) as f32) * 4.2;
            let y = (((i / 4) % 5) as f32) * 4.2;
            let z = ((i / 20) as f32) * 4.2;
            atoms.push(BackboneResidueAtoms {
                n: [x - 1.0, y, z],
                ca: [x, y, z],
                c: [x + 1.0, y, z],
                o: [x + 1.0, y + 1.0, z],
                cb: [x, y - 1.4, z],
            });
        }
        let plddts = vec![92u8; n];
        let dssp_all_helix = DsspAssignment {
            states: vec![SecondaryStructure::Helix; n],
            helix_pct: 100.0,
            sheet_pct: 0.0,
            coil_pct: 0.0,
        };
        (atoms, residues, plddts, dssp_all_helix)
    }

    #[test]
    fn test_lane2_single_pass_evaluate_template_completeness_precedence() {
        let n = 100usize;
        let (atoms, residues, plddts, dssp_all_helix) = make_compact_helical_template(n);

        // Case 1: Interior 30-aa excised helical run (35..65) triggers BOTH InteriorSseDeletion
        // and <75% coverage (70/100); single-pass evaluator MUST return InteriorSseDeletion
        // regardless of `run_coverage_fallback`.
        let mut map_interior: Vec<Option<ConstructPos0>> = Vec::with_capacity(n);
        let mut q = 0usize;
        for i in 0..n {
            if (35..65).contains(&i) {
                map_interior.push(None);
            } else {
                map_interior.push(ConstructPos0::try_from_usize(q));
                q += 1;
            }
        }
        let q_res_interior = vec![Residue::A; q];
        let inp_interior = Domak3dInput {
            atoms: &atoms,
            residues: Some(&residues),
            quality: PerResidue3dQuality::PredictedPlddt(&plddts),
            gap_runs: &[],
            atom_to_construct: &map_interior,
            construct_len: q,
            construct_residues: Some(&q_res_interior),
        };
        for run_fb in [false, true] {
            assert_eq!(
                evaluate_template_completeness(
                    &inp_interior,
                    DomakDsspProvider::Explicit(&dssp_all_helix.states),
                    run_fb
                ),
                DomakTemplateCompleteness::InteriorSseDeletion {
                    deleted_ss_aa: 30,
                    deleted_run_aa: 30,
                },
                "InteriorSseDeletion must take precedence over TruncatedTemplateFallback (run_fb={run_fb})"
            );
        }

        // Case 2: Terminal 40-aa truncation (only 0..60 retained) has no interior deletion:
        // returns NotApplicable when run_coverage_fallback=false, TruncatedTemplateFallback when true.
        let mut map_term: Vec<Option<ConstructPos0>> = vec![None; n];
        for (i, slot) in map_term.iter_mut().take(60).enumerate() {
            *slot = ConstructPos0::try_from_usize(i);
        }
        let q_res_term = vec![Residue::A; 60];
        let inp_term = Domak3dInput {
            atoms: &atoms,
            residues: Some(&residues),
            quality: PerResidue3dQuality::PredictedPlddt(&plddts),
            gap_runs: &[],
            atom_to_construct: &map_term,
            construct_len: 60,
            construct_residues: Some(&q_res_term),
        };
        assert_eq!(
            evaluate_template_completeness(
                &inp_term,
                DomakDsspProvider::Explicit(&dssp_all_helix.states),
                false
            ),
            DomakTemplateCompleteness::NotApplicable
        );
        assert_eq!(
            evaluate_template_completeness(
                &inp_term,
                DomakDsspProvider::Explicit(&dssp_all_helix.states),
                true
            ),
            DomakTemplateCompleteness::TruncatedTemplateFallback {
                retained_aa: 60,
                domain_aa: 100,
            }
        );
    }

    #[test]
    fn test_lane2_prescan_two_interior_deletions_monotonic_invariance() {
        let n = 100usize;
        let (atoms, residues, plddts, dssp_all_helix) = make_compact_helical_template(n);

        // Two interior 10-aa deletions (60..70 and 80..90) separated by <15 intervening retained
        // atoms (70..80) with 10 trailing retained atoms (90..100). Deletion #1 has
        // ret_before=60 >= 15 and ret_after=20 >= 15; prescan MUST NOT reset right-flank counting
        // at deletion #2, preserving monotonicity and `run_coverage_fallback` invariance.
        let mut map_two_dels: Vec<Option<ConstructPos0>> = Vec::with_capacity(n);
        let mut q2 = 0usize;
        for i in 0..n {
            if (60..70).contains(&i) || (80..90).contains(&i) {
                map_two_dels.push(None);
            } else {
                map_two_dels.push(ConstructPos0::try_from_usize(q2));
                q2 += 1;
            }
        }
        let q_res_two_dels = vec![Residue::A; q2];
        let inp_two_dels = Domak3dInput {
            atoms: &atoms,
            residues: Some(&residues),
            quality: PerResidue3dQuality::PredictedPlddt(&plddts),
            gap_runs: &[],
            atom_to_construct: &map_two_dels,
            construct_len: q2,
            construct_residues: Some(&q_res_two_dels),
        };
        for run_fb in [false, true] {
            assert_eq!(
                evaluate_template_completeness(
                    &inp_two_dels,
                    DomakDsspProvider::Explicit(&dssp_all_helix.states),
                    run_fb
                ),
                DomakTemplateCompleteness::InteriorSseDeletion {
                    deleted_ss_aa: 10,
                    deleted_run_aa: 10,
                },
                "Two-deletion construct must return InteriorSseDeletion monotonically for run_fb={run_fb}"
            );
        }
    }

    #[test]
    fn test_wave8_inv2_domak_rejects_disordered_void_bridging_and_sub_40_islands() {
        let mk_atom = |pos1: u16, y: f32| MappedGlobularAtom {
            ca: [f32::from(pos1) * 3.8, y, 0.0],
            construct_pos1: ConstructPos1::new(pos1).expect("nonzero pos1"),
            polymer_pos1: u32::from(pos1),
            ss: SecondaryStructure::Helix,
            preceded_by_gap: false,
        };
        // GCN4-like construct (281 aa): tiny structured islands (1..=3, 89..=99, 122..=141, 198..=206)
        // separated by >40 aa disordered voids (~80% disordered across 4..206), plus a coiled-coil tail
        // at 220..=281 (62 structured atoms). Must NEVER emit a phantom domain spanning 4..=206.
        let construct_len = 281usize;
        let mut mapped: Vec<MappedGlobularAtom> = Vec::new();
        for pos1 in 1u16..=3 {
            mapped.push(mk_atom(pos1, 0.0));
        }
        for pos1 in 89u16..=99 {
            mapped.push(mk_atom(pos1, 0.0));
        }
        for pos1 in 122u16..=141 {
            mapped.push(mk_atom(pos1, 0.0));
        }
        for pos1 in 198u16..=206 {
            mapped.push(mk_atom(pos1, 0.0));
        }
        let split_idx = mapped.len();
        for pos1 in 220u16..=281 {
            mapped.push(mk_atom(pos1, 50.0));
        }
        let coord_8a = vec![DOMAK_CORE_MIN_COORD_8A; mapped.len()];
        let spans = project_domak_cuts_to_construct_domains(
            &mapped,
            &coord_8a,
            &[split_idx],
            construct_len,
        );
        assert!(
            spans.is_empty(),
            "Disordered N-terminal islands (<40 atoms, >40 aa voids) must not produce phantom domak3d spans: {spans:?}"
        );

        // Two intact globular domains (1..=80 and 100..=180, each 80 structured atoms, 100% density,
        // 0 internal voids > 40 aa): both domains MUST be preserved cleanly.
        let mut two_doms: Vec<MappedGlobularAtom> = Vec::new();
        for pos1 in 1u16..=80 {
            two_doms.push(mk_atom(pos1, 0.0));
        }
        let dom_split = two_doms.len();
        for pos1 in 100u16..=180 {
            two_doms.push(mk_atom(pos1, 80.0));
        }
        let coord_two = vec![DOMAK_CORE_MIN_COORD_8A; two_doms.len()];
        let intact =
            project_domak_cuts_to_construct_domains(&two_doms, &coord_two, &[dom_split], 180);
        assert_eq!(intact.len(), 2);
        assert_eq!((intact[0].start_1based(), intact[0].end_1based()), (1, 80));
        assert_eq!(
            (intact[1].start_1based(), intact[1].end_1based()),
            (100, 180)
        );
    }
}
