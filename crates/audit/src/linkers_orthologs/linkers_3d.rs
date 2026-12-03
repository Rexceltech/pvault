//! 3D DSSP Inter-Domain Linker Tightening & Hydrophobic/Protease Linker Origin Diagnostics
//! (`pvault_audit::linkers_orthologs::linkers_3d`).

use crate::projection::AtomConstructProjection;
use pvault_3d::nerf::dist_sq;
use pvault_core::biophysics::{
    AaComposition, ConstructCompartmentIntent, InterDomainLinkerAuditDto,
    audit_inter_domain_linkers_with_optional_ca, build_engineered_linker_audit_dto,
    contains_core_synthetic_linker_motif,
};
use pvault_core::types::{
    ConstructSpan1, PolymerGapRun, Residue, SecondaryStructure, canonicalize_polymer_gap_runs,
    polymer_sep_slice,
};
use pvault_query::service::discovery::PrecomputedCluster3d;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GapRunDomainOwner {
    Unassigned = 0,
    DomainA = 1,
    DomainB = 2,
}

const _: () = assert!(core::mem::size_of::<Option<GapRunDomainOwner>>() == 1);

const MAX_3D_GAP_TIGHTEN_AA: usize = 120;
const TERTIARY_CONTACT_CUTOFF_SQ_A2: f32 = 64.0;
/// Non-local tertiary sequence-separation floor (`|i - j| >= 8` in both construct and polymer
/// coordinates) excluding intra-helix/curved-helix local neighbors (`i +- 1..7`) so un-packed
/// helical rods and solvent-exposed `(EAAAK)_n` linkers register zero tertiary contacts.
const TERTIARY_MIN_SEQ_SEP: usize = 8;

#[inline]
fn is_short_synthetic_gs_linker(slice: &[Residue]) -> bool {
    (2..=12).contains(&slice.len())
        && slice.iter().all(|&r| matches!(r, Residue::G | Residue::S))
        && slice.contains(&Residue::G)
        && (slice.contains(&Residue::S) || slice.len() >= 3)
}

#[inline]
fn contains_gs_digram(slice: &[Residue]) -> bool {
    slice.windows(2).any(|w| {
        matches!(
            (w[0], w[1]),
            (Residue::G, Residue::S | Residue::G) | (Residue::S, Residue::G)
        )
    })
}

#[inline]
const fn is_dssp_structured(ss: SecondaryStructure) -> bool {
    matches!(ss, SecondaryStructure::Helix | SecondaryStructure::Sheet)
}

struct ProjectedDsspBackbone<'a> {
    residues: &'a [Residue],
    canon_gaps: Vec<PolymerGapRun>,
    ss: Vec<SecondaryStructure>,
    ca: Vec<Option<[f32; 3]>>,
    atom_idx: Vec<Option<usize>>,
}

impl<'a> ProjectedDsspBackbone<'a> {
    fn build(
        p3d: &PrecomputedCluster3d,
        proj: &AtomConstructProjection,
        residues: &'a [Residue],
    ) -> Self {
        let n_atoms = p3d.atoms0.len();
        let canon_gaps =
            canonicalize_polymer_gap_runs(&p3d.resolved_3d.ensemble.state0.gap_runs, n_atoms)
                .into_owned();
        let dssp = p3d.dssp();

        let n = residues.len();
        let mut ss = vec![SecondaryStructure::Loop; n];
        let mut ca = vec![None; n];
        let mut atom_idx = vec![None; n];
        for q0 in 0..n {
            if let Some(a_idx) = proj.construct_to_atom_usize(q0)
                && let Some(atom) = p3d.atoms0.get(a_idx)
                && atom.ca.iter().all(|v| v.is_finite())
            {
                ca[q0] = Some(atom.ca);
                atom_idx[q0] = Some(a_idx);
                ss[q0] = dssp
                    .states
                    .get(a_idx)
                    .copied()
                    .unwrap_or(SecondaryStructure::Loop);
            }
        }
        Self {
            residues,
            canon_gaps,
            ss,
            ca,
            atom_idx,
        }
    }

    fn count_non_local_tertiary_contacts(
        &self,
        run_range_0b: std::ops::RangeInclusive<usize>,
        dom_range_0b: std::ops::RangeInclusive<usize>,
    ) -> usize {
        let mut contacts = 0usize;
        for q_run in run_range_0b {
            let (Some(ca_run), Some(a_run)) = (self.ca[q_run], self.atom_idx[q_run]) else {
                continue;
            };
            for q_dom in dom_range_0b.clone() {
                if q_run.abs_diff(q_dom) < TERTIARY_MIN_SEQ_SEP {
                    continue;
                }
                let (Some(ca_dom), Some(a_dom)) = (self.ca[q_dom], self.atom_idx[q_dom]) else {
                    continue;
                };
                if polymer_sep_slice(&self.canon_gaps, a_run, a_dom) < TERTIARY_MIN_SEQ_SEP {
                    continue;
                }
                if dist_sq(ca_run, ca_dom) <= TERTIARY_CONTACT_CUTOFF_SQ_A2 {
                    contacts += 1;
                }
            }
        }
        contacts
    }

    fn classify_gap_run(
        &self,
        run_0b: (usize, usize),
        dom_a_0b: (usize, usize),
        dom_b_0b: (usize, usize),
    ) -> GapRunDomainOwner {
        let (r_s, r_e) = run_0b;
        let (a_s, a_e) = dom_a_0b;
        let (b_s, b_e) = dom_b_0b;
        // INV-1B-3: explicit full-gap bridging exclusion preserves N<->C symmetry.
        if r_s == a_e + 1 && r_e + 1 == b_s {
            return GapRunDomainOwner::Unassigned;
        }
        // Strictly require non-local tertiary 3D packing (`|i - j| >= 8`, `d <= 8.0 Å`) against
        // Domain A vs. Domain B so un-packed synthetic rods and solvent-exposed rigid helical
        // linkers (`EAAAK`) remain `Unassigned` with exact N<->C symmetry.
        let contacts_a = self.count_non_local_tertiary_contacts(r_s..=r_e, a_s..=a_e);
        let contacts_b = self.count_non_local_tertiary_contacts(r_s..=r_e, b_s..=b_e);
        if contacts_a >= 2 && contacts_a > contacts_b {
            GapRunDomainOwner::DomainA
        } else if contacts_b >= 2 && contacts_b > contacts_a {
            GapRunDomainOwner::DomainB
        } else {
            GapRunDomainOwner::Unassigned
        }
    }

    fn tighten_domain_pair_bounds(
        &self,
        dom_a: ConstructSpan1,
        dom_b: ConstructSpan1,
    ) -> (u16, u16) {
        let a_s1 = dom_a.start_1based();
        let a_e1 = dom_a.end_1based();
        let b_s1 = dom_b.start_1based();
        let b_e1 = dom_b.end_1based();
        let n = self.residues.len();
        if a_e1 >= b_s1 || usize::from(b_e1) > n {
            return (a_e1, b_s1);
        }
        let raw_gap = usize::from(b_s1 - a_e1).saturating_sub(1);
        if raw_gap == 0 || raw_gap > MAX_3D_GAP_TIGHTEN_AA {
            return (a_e1, b_s1);
        }

        let dom_a_0b = (usize::from(a_s1 - 1), usize::from(a_e1 - 1));
        let dom_b_0b = (usize::from(b_s1 - 1), usize::from(b_e1 - 1));
        let gap_s0 = usize::from(a_e1);
        let gap_e0_excl = usize::from(b_s1 - 1);

        let mut runs: Vec<(usize, usize, GapRunDomainOwner)> = Vec::new();
        let mut cursor = gap_s0;
        while cursor < gap_e0_excl {
            if !is_dssp_structured(self.ss[cursor]) {
                cursor += 1;
                continue;
            }
            let r_s = cursor;
            while cursor < gap_e0_excl && is_dssp_structured(self.ss[cursor]) {
                cursor += 1;
            }
            let r_e = cursor - 1;
            let owner = self.classify_gap_run((r_s, r_e), dom_a_0b, dom_b_0b);
            runs.push((r_s, r_e, owner));
        }

        // N<->C-symmetric non-crossing sweeps (`INV-1B-3`).
        let first_b_idx = runs
            .iter()
            .position(|&(_, _, o)| o == GapRunDomainOwner::DomainB)
            .unwrap_or(runs.len());
        let last_a_idx = runs
            .iter()
            .rposition(|&(_, _, o)| o == GapRunDomainOwner::DomainA);

        let tight_a_end = runs[..first_b_idx]
            .iter()
            .filter(|&&(_, _, o)| o == GapRunDomainOwner::DomainA)
            .map(|&(_, r_e, _)| u16::try_from(r_e + 1).unwrap_or(a_e1))
            .max()
            .unwrap_or(a_e1);

        let suffix_start = last_a_idx.map_or(0, |idx| idx + 1);
        let tight_b_start = runs[suffix_start..]
            .iter()
            .filter(|&&(_, _, o)| o == GapRunDomainOwner::DomainB)
            .map(|&(r_s, _, _)| u16::try_from(r_s + 1).unwrap_or(b_s1))
            .min()
            .unwrap_or(b_s1);

        if tight_a_end < tight_b_start {
            (tight_a_end, tight_b_start)
        } else {
            (a_e1, b_s1)
        }
    }

    fn tighten_domain_spans(&self, spans: &[ConstructSpan1]) -> Vec<ConstructSpan1> {
        if spans.len() < 2 {
            return spans.to_vec();
        }
        let mut raw: Vec<[u16; 2]> = spans
            .iter()
            .map(|s| [s.start_1based(), s.end_1based()])
            .collect();
        for idx in 0..(spans.len() - 1) {
            let (tight_a_end, tight_b_start) =
                self.tighten_domain_pair_bounds(spans[idx], spans[idx + 1]);
            raw[idx][1] = tight_a_end;
            raw[idx + 1][0] = tight_b_start;
        }
        raw.into_iter()
            .filter_map(|[s, e]| ConstructSpan1::from_raw_1based(s, e))
            .collect()
    }

    fn has_3d_delta_loop_deletion(
        &self,
        anchor_a0: usize,
        anchor_b0: usize,
        gap_len: usize,
    ) -> bool {
        let (Some(atom_a), Some(atom_b)) = (
            self.atom_idx.get(anchor_a0).copied().flatten(),
            self.atom_idx.get(anchor_b0).copied().flatten(),
        ) else {
            return false;
        };
        if atom_b <= atom_a {
            return false;
        }
        let template_polymer_gap =
            polymer_sep_slice(&self.canon_gaps, atom_a, atom_b).saturating_sub(1);
        template_polymer_gap >= gap_len.saturating_add(3)
    }
}

fn build_tightened_synthetic_linker_entry(
    backbone: &ProjectedDsspBackbone<'_>,
    gap_span: ConstructSpan1,
    anchor_a0: usize,
    anchor_b0: usize,
    intent: ConstructCompartmentIntent,
) -> Option<InterDomainLinkerAuditDto> {
    let gap_s0 = usize::from(gap_span.start_1based() - 1);
    let gap_e0 = usize::from(gap_span.end_1based());
    let slice = backbone.residues.get(gap_s0..gap_e0)?;
    let comp = AaComposition::from_residues(slice);
    let linker_class = if slice.len() >= 8 && comp.gravy() > 0.50 {
        pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk
    } else {
        pvault_core::biophysics::LinkerClass::FlexibleGs
    };
    let anchor_ca_pair = backbone
        .ca
        .get(anchor_a0)
        .copied()
        .flatten()
        .zip(backbone.ca.get(anchor_b0).copied().flatten());
    build_engineered_linker_audit_dto(
        backbone.residues,
        gap_span,
        linker_class,
        intent,
        anchor_ca_pair,
    )
}

/// Evaluates inter-domain linkers with optional 3D-DSSP domain boundary tightening, short
/// synthetic GS (`2..=12 aa`) classification, and `PolymerGapRun`-aware 3D `Δloop` (`2..=15 aa`)
/// tautness auditing while reconciling cleanly with `pvault-core` (`INV-1B-3`,
/// `INV-AUDIT-COMMERCIAL-SUITE`).
pub(crate) fn evaluate_3d_anchored_inter_domain_linkers(
    residues: &[Residue],
    projected_spans: &[ConstructSpan1],
    p3d_and_proj: Option<(&PrecomputedCluster3d, &AtomConstructProjection)>,
    intent: ConstructCompartmentIntent,
    tm_spans: &[ConstructSpan1],
) -> Vec<InterDomainLinkerAuditDto> {
    let backbone = p3d_and_proj
        .filter(|_| projected_spans.len() >= 2)
        .map(|(p3d, proj)| ProjectedDsspBackbone::build(p3d, proj, residues));
    let tightened_spans = backbone.as_ref().map_or_else(
        || projected_spans.to_vec(),
        |b| b.tighten_domain_spans(projected_spans),
    );
    let fallback_ca: Option<Vec<Option<[f32; 3]>>> = if backbone.is_none() {
        p3d_and_proj.map(|(p3d, proj)| {
            (0..residues.len())
                .map(|q_idx| {
                    proj.construct_to_atom_usize(q_idx)
                        .and_then(|a_idx| p3d.atoms0.get(a_idx))
                        .map(|a| a.ca)
                })
                .collect()
        })
    } else {
        None
    };
    let ca_slice = backbone
        .as_ref()
        .map(|b| b.ca.as_slice())
        .or(fallback_ca.as_deref());
    let domain_slice: &[ConstructSpan1] = if tightened_spans.len() >= 2 {
        &tightened_spans
    } else {
        &[]
    };
    let mut linkers =
        audit_inter_domain_linkers_with_optional_ca(residues, domain_slice, ca_slice, intent);
    // INV-P2-6-LINKER-DOMAIN-GUARD: when `< 2` domains are resolved, retain fallback synthetic
    // linkers only when flanked by `>= 20 aa` on BOTH sides (two distinct unannotated domains),
    // preventing pure synthetic repeats or short terminal tags from emitting `INTER_DOMAIN_LINKER_PASS`.
    if domain_slice.is_empty() {
        let seq_len = residues.len();
        linkers.retain(|lnk| {
            usize::from(lnk.span.start_1based().saturating_sub(1)) >= 20
                && seq_len.saturating_sub(usize::from(lnk.span.end_1based())) >= 20
        });
    }

    // INV-AUDIT-STAGE-SSOT-2: any inter-domain gap overlapping a Stage-1 transmembrane helix
    // span is a transmembrane connector and MUST NEVER be classified as an inter-domain linker
    // (eliminating hydrophobic_collapse_risk false positives on multi-pass TM proteins under any
    // expression intent).
    if !tm_spans.is_empty() {
        linkers.retain(|lnk| !tm_spans.iter().any(|tm| lnk.span.overlaps(*tm)));
    }

    let Some(ref b) = backbone else {
        return linkers;
    };
    let mut inserted = false;
    for pair in tightened_spans.windows(2) {
        let a_end_1 = pair[0].end_1based();
        let b_start_1 = pair[1].start_1based();
        if b_start_1 <= a_end_1.saturating_add(1) {
            continue;
        }
        let gap_start_1 = a_end_1.saturating_add(1);
        let gap_end_1 = b_start_1.saturating_sub(1);
        let Some(gap_span) = ConstructSpan1::from_raw_1based(gap_start_1, gap_end_1) else {
            continue;
        };
        if tm_spans.iter().any(|tm| gap_span.overlaps(*tm)) {
            continue;
        }
        let gap_s0 = usize::from(gap_start_1 - 1);
        let gap_e0 = usize::from(gap_end_1);
        if gap_e0 > residues.len() {
            continue;
        }
        let gap_slice = &residues[gap_s0..gap_e0];
        let anchor_a0 = usize::from(a_end_1 - 1);
        let anchor_b0 = usize::from(b_start_1 - 1);
        let qualifies = is_short_synthetic_gs_linker(gap_slice)
            || ((2..=15).contains(&gap_slice.len())
                && contains_gs_digram(gap_slice)
                && b.has_3d_delta_loop_deletion(anchor_a0, anchor_b0, gap_slice.len()));
        if !qualifies {
            continue;
        }
        let Some(upgraded) =
            build_tightened_synthetic_linker_entry(b, gap_span, anchor_a0, anchor_b0, intent)
        else {
            continue;
        };
        if let Some(existing) = linkers.iter_mut().find(|l| l.span == gap_span) {
            let is_upgradeable_natural = existing.linker_class
                == pvault_core::biophysics::LinkerClass::NaturalInterdomain
                || (existing.linker_class
                    == pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk
                    && !contains_core_synthetic_linker_motif(gap_slice));
            if is_upgradeable_natural {
                *existing = upgraded;
            }
        } else if !linkers.iter().any(|l| l.span.overlaps(gap_span)) {
            linkers.push(upgraded);
            inserted = true;
        }
    }
    if inserted {
        linkers.sort_unstable_by_key(|l| l.span);
    }
    linkers
}

/// Closed 1-byte origin classifier for [`pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk`]
/// entries (`size_of::<Option<Self>>() == 1`), separating native inter-domain hydrophobic hinges
/// (`Info`) from engineered synthetic hydrophobic linkers (`Warning`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HydrophobicLinkerOrigin {
    NaturalDomainGap = 1,
    EngineeredSynthetic = 2,
}

const _: () = assert!(core::mem::size_of::<HydrophobicLinkerOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HydrophobicLinkerOrigin>>() == 1);

/// Classifies a `HydrophobicCollapseRisk` inter-domain linker as either an engineered synthetic
/// spacer or a native domain-gap hydrophobic hinge.
#[must_use]
pub(crate) fn classify_hydrophobic_linker_origin(
    domains: &[crate::dto::ConstructDomainSpanDto],
    lnk: &pvault_core::biophysics::InterDomainLinkerAuditDto,
) -> HydrophobicLinkerOrigin {
    let has_synthetic_spacer_motif = lnk.sequence.contains("GGGGS")
        || lnk.sequence.contains("EAAAK")
        || lnk.sequence.contains("GSAGSA");
    if has_synthetic_spacer_motif || domains.len() < 2 {
        return HydrophobicLinkerOrigin::EngineeredSynthetic;
    }
    let mut intervals: Vec<(u16, u16)> = domains
        .iter()
        .map(|d| (d.span.start_1based(), d.span.end_1based()))
        .collect();
    intervals.sort_unstable();
    let mut merged: Vec<(u16, u16)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    let in_natural_domain_gap = merged.windows(2).any(|w| {
        let gap_start = w[0].1.saturating_add(1);
        let gap_end = w[1].0.saturating_sub(1);
        let exact_gap = gap_start <= gap_end
            && lnk.span.start_1based() >= gap_start
            && lnk.span.end_1based() <= gap_end;
        let dssp_tightened_gap = lnk.span.start_1based() > w[0].0
            && lnk.span.end_1based() < w[1].1
            && lnk.span.start_1based() <= w[1].0
            && lnk.span.end_1based() >= w[0].1;
        exact_gap || dssp_tightened_gap
    });
    if in_natural_domain_gap {
        HydrophobicLinkerOrigin::NaturalDomainGap
    } else {
        HydrophobicLinkerOrigin::EngineeredSynthetic
    }
}

/// Closed 1-byte severity authority for protease-bearing inter-domain linkers (`AUDIT-KI-04`
/// Part 1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum ProteaseLinkerOrigin {
    NaturalSingleTemplate = 1,
    EngineeredOrCompositeChimera = 2,
}

const _: () = assert!(core::mem::size_of::<ProteaseLinkerOrigin>() == 1);

impl ProteaseLinkerOrigin {
    #[inline]
    #[must_use]
    pub(crate) fn classify(
        linker_class: pvault_core::biophysics::LinkerClass,
        protease_liability: &str,
    ) -> Self {
        use pvault_core::biophysics::LinkerClass;

        match linker_class {
            LinkerClass::NaturalInterdomain => {
                if protease_liability == crate::chain_eval::COMPOSITE_CHIMERA_FURIN_LIABILITY_LABEL
                {
                    Self::EngineeredOrCompositeChimera
                } else {
                    Self::NaturalSingleTemplate
                }
            }
            LinkerClass::FlexibleGs
            | LinkerClass::RigidHelicalEaaak
            | LinkerClass::RigidProlinePapap
            | LinkerClass::HydrophobicCollapseRisk => Self::EngineeredOrCompositeChimera,
        }
    }
}
