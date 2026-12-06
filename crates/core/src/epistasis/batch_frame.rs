//! Construct-frame parent-anchored variant diffing, 3D-only overhang calibration, and bounded
//! `RM-171` `site` / `top_defect` synthesis (`INV-AUDIT-STAGE-SSOT-3`, `INV-BATCH-3AXIS-SITE-CTX-1`).

use super::evaluator::HoistedClusterEpistasisTable;
use super::mpnn_ensemble::{BatchMpnnContext, MpnnRelativeDdg, mpnn_relative_ddg};
use super::mutation_spec::ExplicitParentEditAlignment;
use super::parsers::{
    DisulfideBreakSite, TopDefectCandidate, TopDefectIndelKind, TopDefectSubStyle,
};
use super::site_context::{
    ConstructMutationEvent, PerResidue3dSiteTrack, Site1dFlags, event_hits_site_flag_with_offset,
    site_track_offset0_aligned,
};
use super::types::{TerminalCassetteStripResult, span0_from_inclusive};
use crate::types::{Construct, ConstructPos1, FrameProjection, Residue, Span0};

/// Parent construct reference frame used for `ParentAnchored` batch diffing and 3D-only overhang
/// scoring (`INV-AUDIT-STAGE-SSOT-3`).
pub(super) struct ParentConstructFrame<'a> {
    pub(super) raw: &'a [Residue],
    pub(super) stripped: &'a [Residue],
    pub(super) strip_offset0: usize,
    /// Offset of `parent_raw_residues` inside `raw` when `raw` was promoted to
    /// `expressed_parent_residues` (`0` otherwise). Guards `ref_to_mpnn_atom` & `site_track`
    /// lookups against cross-frame shifts (`INV-AUDIT-ADT-TRUST-5`).
    pub(super) parent_raw_offset0: usize,
    pub(super) stripped_n: bool,
    pub(super) stripped_c: bool,
    /// Mapping from `0..raw.len()` -> `Option<centroid_col0>`.
    pub(super) pos_to_col: Vec<Option<usize>>,
    /// Half-open `[first_msa_r, last_msa_r + 1)` 0-based parent index envelope covered by MSA alignment.
    pub(super) msa_r_bounds: Option<Span0<Construct>>,
}

impl<'a> ParentConstructFrame<'a> {
    /// Builds a [`ParentConstructFrame`] from a raw parent slice, its cassette-stripped slice,
    /// and the `parent_stripped <-> centroid` alignment pairs.
    #[must_use]
    pub(super) fn from_pairs(
        raw: &'a [Residue],
        stripped: &'a [Residue],
        strip_offset0: usize,
        stripped_n: bool,
        stripped_c: bool,
        stripped_to_centroid_pairs: &[(u16, u16)],
        c_len: usize,
    ) -> Self {
        let mut pos_to_col = vec![None; raw.len()];
        for &(p_s0, c0) in stripped_to_centroid_pairs {
            let r_idx = strip_offset0.saturating_add(usize::from(p_s0));
            let col = usize::from(c0);
            if r_idx < pos_to_col.len() && col < c_len {
                pos_to_col[r_idx] = Some(col);
            }
        }
        let msa_r_bounds = pos_to_col
            .iter()
            .position(Option::is_some)
            .zip(pos_to_col.iter().rposition(Option::is_some))
            .and_then(|(lo, hi)| span0_from_inclusive(lo, hi));
        Self {
            raw,
            stripped,
            strip_offset0,
            parent_raw_offset0: 0,
            stripped_n,
            stripped_c,
            pos_to_col,
            msa_r_bounds,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn with_parent_raw_offset0(mut self, offset0: usize) -> Self {
        self.parent_raw_offset0 = offset0;
        self
    }

    /// Maps a 0-based `raw` position to its MPNN 3D atom index, accounting for `parent_raw_offset0`
    /// when `ref_to_mpnn_atom` was built in the cargo frame rather than the expressed frame.
    #[inline]
    #[must_use]
    fn mpnn_atom_for_raw_pos(&self, map: &[Option<usize>], r_idx: usize) -> Option<usize> {
        if map.len() == self.raw.len() {
            map.get(r_idx).copied().flatten()
        } else if self.parent_raw_offset0 > 0 {
            let cargo_idx = r_idx.checked_sub(self.parent_raw_offset0)?;
            map.get(cargo_idx).copied().flatten()
        } else {
            map.get(r_idx).copied().flatten()
        }
    }
}

/// Candidate slices preserved for `ParentAnchored` construct-frame diffing.
#[derive(Copy, Clone)]
pub(super) struct CandFrameSlices<'a> {
    pub(super) raw: &'a [Residue],
    pub(super) stripped: &'a [Residue],
    pub(super) stripped_offset0: usize,
    pub(super) stripped_n: bool,
    pub(super) stripped_c: bool,
    /// Exact parent-relative indel delta (`cand.indel_delta_e - masked_parent_indel_bits`).
    pub(super) rel_indel_delta: f32,
    pub(super) explicit_alignment: Option<&'a ExplicitParentEditAlignment>,
}

/// Exact construct-frame mutation breakdown returned by [`analyze_parent_anchored_construct_diff`].
#[derive(Clone, Debug, Default)]
pub(super) struct ConstructDiffOutcome {
    pub(super) mutated_sites: u16,
    pub(super) scored_edit_count: u16,
    pub(super) s_msa_count: u16,
    pub(super) s_3d_count: u16,
    pub(super) overhang_composite_bits: f32,
    pub(super) overhang_mpnn_nats: f32,
    pub(super) mpnn_overhang_poisoned: bool,
    pub(super) unscored_positions: Vec<ConstructPos1>,
    pub(super) unmodeled_3d_sites: Vec<ConstructPos1>,
    pub(super) has_template_mismatch_abstained: bool,
    pub(super) events: Vec<ConstructMutationEvent>,
    pub(super) top_defect: Option<TopDefectCandidate>,
    pub(super) disulfide_break_site: Option<DisulfideBreakSite>,
}

#[derive(Copy, Clone, Default)]
struct DisulfideTrackCtx<'a> {
    track: Option<(&'a PerResidue3dSiteTrack, usize)>,
}

impl<'a> DisulfideTrackCtx<'a> {
    #[inline]
    fn from_frame(
        site_track: Option<&'a PerResidue3dSiteTrack>,
        frame: &ParentConstructFrame<'_>,
    ) -> Self {
        let track = site_track.and_then(|t| {
            site_track_offset0_aligned(
                t,
                frame.raw.len(),
                frame.strip_offset0,
                frame.stripped.len(),
            )
            .map(|off| (t, off))
        });
        Self { track }
    }

    #[inline]
    fn event_breaks_disulfide(self, ev: ConstructMutationEvent) -> bool {
        self.track.is_some_and(|(t, off)| {
            event_hits_site_flag_with_offset(t, ev, off, Site1dFlags::DISULFIDE)
        })
    }
}

#[derive(Default)]
struct DiffAccumulator<'a> {
    mutated_sites: u16,
    scored_edit_count: u16,
    s_msa_count: u16,
    s_3d_count: u16,
    overhang_composite_bits: f32,
    overhang_mpnn_nats: f32,
    mpnn_overhang_poisoned: bool,
    unscored_positions: Vec<ConstructPos1>,
    unmodeled_3d_sites: Vec<ConstructPos1>,
    has_template_mismatch_abstained: bool,
    events: Vec<ConstructMutationEvent>,
    worst_defect: Option<TopDefectCandidate>,
    disulfide_ctx: DisulfideTrackCtx<'a>,
    disulfide_break_site: Option<DisulfideBreakSite>,
}

#[derive(Copy, Clone)]
struct SubDiffSite {
    r_idx: usize,
    q_pos1_disp: usize,
    ref_aa: Residue,
    cand_aa: Residue,
}

#[derive(Copy, Clone)]
struct InsDiffSite {
    left_r: usize,
    right_r: usize,
    q_after1: u16,
    inserted_len: usize,
}

impl DiffAccumulator<'_> {
    fn update_defect(&mut self, cand: TopDefectCandidate) {
        let score = cand.score_bits();
        if !score.is_finite() {
            return;
        }
        if self.worst_defect.is_none_or(|cur| score < cur.score_bits()) {
            self.worst_defect = Some(cand);
        }
    }

    fn record_substitution(
        &mut self,
        table: &HoistedClusterEpistasisTable,
        frame: &ParentConstructFrame<'_>,
        site: SubDiffSite,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) {
        let SubDiffSite {
            r_idx,
            q_pos1_disp,
            ref_aa,
            cand_aa,
        } = site;
        self.mutated_sites = self.mutated_sites.saturating_add(1);
        let disp_pos1 = u16::try_from(q_pos1_disp).unwrap_or(u16::MAX);
        let pos1_opt = u16::try_from(r_idx + 1).ok().and_then(ConstructPos1::new);
        if let Some(pos1) = pos1_opt {
            let ev = ConstructMutationEvent::Sub { pos1 };
            self.events.push(ev);
            if self.disulfide_break_site.is_none() && self.disulfide_ctx.event_breaks_disulfide(ev)
            {
                self.disulfide_break_site = Some(DisulfideBreakSite::Sub {
                    ref_aa,
                    pos1: disp_pos1,
                    cand_aa,
                });
            }
        }
        let col_opt = frame
            .pos_to_col
            .get(r_idx)
            .copied()
            .flatten()
            .filter(|&c| c < table.dms_delta_e.len());

        if let Some(col_idx) = col_opt {
            self.s_msa_count = self.s_msa_count.saturating_add(1);
            self.scored_edit_count = self.scored_edit_count.saturating_add(1);
            if let Some(mpnn) = mpnn_context {
                match mpnn
                    .col_to_mpnn_atom
                    .get(col_idx)
                    .copied()
                    .flatten()
                    .filter(|&atom_idx| atom_idx < mpnn.ddg_log_odds.len())
                {
                    None => {
                        if let Some(pos1) = pos1_opt {
                            self.unmodeled_3d_sites.push(pos1);
                        }
                    }
                    Some(atom_idx) if mpnn.is_template_mismatched_atom(atom_idx) => {
                        self.has_template_mismatch_abstained = true;
                    }
                    Some(_) => {}
                }
            }
            let fused =
                table.fused_single_site_delta_e_for_defect(col_idx, ref_aa, cand_aa, mpnn_context);
            self.update_defect(TopDefectCandidate::Substitution {
                ref_aa,
                pos1: disp_pos1,
                cand_aa,
                score_bits: fused.delta_bits,
                display_score: fused.delta_bits,
                style: TopDefectSubStyle::Bits,
            });
            if fused.has_3d_site {
                self.s_3d_count = self.s_3d_count.saturating_add(1);
            }
            return;
        }

        // Outside MSA envelope: attempt single-SSOT 3D-only overhang calibration.
        self.record_overhang_substitution(frame, site, disp_pos1, pos1_opt, mpnn_context);
    }

    fn record_overhang_substitution(
        &mut self,
        frame: &ParentConstructFrame<'_>,
        site: SubDiffSite,
        disp_pos1: u16,
        pos1_opt: Option<ConstructPos1>,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) {
        let mut scored_3d = false;
        if let Some(mpnn) = mpnn_context {
            let overhang_atom = mpnn
                .ref_to_mpnn_atom
                .and_then(|map| frame.mpnn_atom_for_raw_pos(map, site.r_idx))
                .filter(|&atom_idx| atom_idx < mpnn.ddg_log_odds.len());
            if overhang_atom.is_none()
                && mpnn.ref_to_mpnn_atom.is_some()
                && let Some(pos1) = pos1_opt
            {
                self.unmodeled_3d_sites.push(pos1);
            }
            if let Some(atom_idx) = overhang_atom
                && mpnn.is_template_mismatched_atom(atom_idx)
            {
                self.has_template_mismatch_abstained = true;
            } else if let Some(atom_idx) = overhang_atom
                && let Some(row) = mpnn.ddg_log_odds.get(atom_idx)
            {
                match mpnn_relative_ddg(row, site.ref_aa, site.cand_aa) {
                    MpnnRelativeDdg::NonCanonicalResidue => {}
                    MpnnRelativeDdg::NonFiniteTensor => {
                        self.mpnn_overhang_poisoned = true;
                    }
                    MpnnRelativeDdg::Finite(ddg) => {
                        let site_rel = mpnn
                            .atom_reliability
                            .and_then(|rel| rel.get(atom_idx).copied());
                        let cofactor_blind = mpnn.site_safety.is_cofactor_blind_atom(atom_idx);
                        if let Some(overhang_bits) =
                            mpnn.scale.combine_3d_only_overhang_site_with_safety(
                                ddg,
                                site_rel,
                                cofactor_blind,
                            )
                        {
                            scored_3d = true;
                            self.s_3d_count = self.s_3d_count.saturating_add(1);
                            self.scored_edit_count = self.scored_edit_count.saturating_add(1);
                            self.overhang_composite_bits += overhang_bits;
                            self.overhang_mpnn_nats += ddg;
                            self.update_defect(TopDefectCandidate::Substitution {
                                ref_aa: site.ref_aa,
                                pos1: disp_pos1,
                                cand_aa: site.cand_aa,
                                score_bits: overhang_bits,
                                display_score: ddg,
                                style: TopDefectSubStyle::Overhang3dNats,
                            });
                        }
                    }
                }
            }
        }
        if !scored_3d && let Some(pos1) = pos1_opt {
            self.unscored_positions.push(pos1);
        }
    }

    fn record_deletion_span(
        &mut self,
        frame: &ParentConstructFrame<'_>,
        r_span: core::ops::Range<usize>,
        flank_q1: (Option<u16>, Option<u16>),
        penalty_hint: Option<f32>,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) {
        let (start_r, end_r_exclusive) = (r_span.start, r_span.end);
        if end_r_exclusive <= start_r {
            return;
        }
        let del_len = u16::try_from(end_r_exclusive - start_r).unwrap_or(u16::MAX);
        self.mutated_sites = self.mutated_sites.saturating_add(del_len);
        let start1 = u16::try_from(start_r + 1).unwrap_or(u16::MAX);
        let end1 = u16::try_from(end_r_exclusive).unwrap_or(u16::MAX);
        let ev = ConstructMutationEvent::DelSpan { start1, end1 };
        self.events.push(ev);
        if self.disulfide_break_site.is_none() && self.disulfide_ctx.event_breaks_disulfide(ev) {
            self.disulfide_break_site = Some(DisulfideBreakSite::DelSpan { start1, end1 });
        }

        if let Some(mpnn) = mpnn_context {
            for r in start_r..end_r_exclusive {
                let is_unmodeled = if let Some(col_idx) = frame.pos_to_col.get(r).copied().flatten()
                {
                    mpnn.col_to_mpnn_atom
                        .get(col_idx)
                        .copied()
                        .flatten()
                        .is_none_or(|atom_idx| atom_idx >= mpnn.ddg_log_odds.len())
                } else if let Some(map) = mpnn.ref_to_mpnn_atom {
                    frame
                        .mpnn_atom_for_raw_pos(map, r)
                        .is_none_or(|atom_idx| atom_idx >= mpnn.ddg_log_odds.len())
                } else {
                    false
                };
                if is_unmodeled
                    && let Some(pos1) = u16::try_from(r + 1).ok().and_then(ConstructPos1::new)
                {
                    self.unmodeled_3d_sites.push(pos1);
                }
            }
        }

        let any_msa = (start_r..end_r_exclusive)
            .any(|r| frame.pos_to_col.get(r).copied().flatten().is_some());
        if any_msa {
            self.s_msa_count = self.s_msa_count.saturating_add(del_len);
            self.scored_edit_count = self.scored_edit_count.saturating_add(1);
            let penalty = penalty_hint.unwrap_or(-f32::from(del_len));
            let kind = match flank_q1 {
                (Some(after1), Some(before1)) => TopDefectIndelKind::DelInternal {
                    after1,
                    before1,
                    deleted_len: del_len,
                },
                (None, Some(before1)) => TopDefectIndelKind::DelBefore {
                    before1,
                    deleted_len: del_len,
                    n_term_label: false,
                },
                (Some(after1), None) => TopDefectIndelKind::DelAfter {
                    after1,
                    deleted_len: del_len,
                    c_term_label: false,
                },
                (None, None) => TopDefectIndelKind::DelSpan {
                    start1,
                    end1,
                    include_len: true,
                },
            };
            self.update_defect(TopDefectCandidate::Indel {
                kind,
                score_bits: penalty,
            });
        } else {
            for r in start_r..end_r_exclusive {
                if let Some(pos1) = u16::try_from(r + 1).ok().and_then(ConstructPos1::new) {
                    self.unscored_positions.push(pos1);
                }
            }
        }
    }

    fn record_insertion_span(
        &mut self,
        frame: &ParentConstructFrame<'_>,
        site: InsDiffSite,
        penalty_hint: Option<f32>,
    ) {
        let InsDiffSite {
            left_r,
            right_r,
            q_after1,
            inserted_len,
        } = site;
        if inserted_len == 0 {
            return;
        }
        let ins_u16 = u16::try_from(inserted_len).unwrap_or(u16::MAX);
        self.mutated_sites = self.mutated_sites.saturating_add(ins_u16);
        let after_pos1 = u16::try_from(left_r + 1).unwrap_or(u16::MAX);
        self.events.push(ConstructMutationEvent::InsJunction {
            after_pos1,
            inserted_len: ins_u16,
        });
        // `fill_projected_columns_and_insertions_from_pairs` only scores interior insertions
        // strictly enclosed within the parent's aligned MSA centroid envelope `[lo, hi]`.
        let strictly_in_msa = frame
            .msa_r_bounds
            .is_some_and(|span| left_r >= span.start_usize() && right_r < span.end_usize());
        if strictly_in_msa {
            self.s_msa_count = self.s_msa_count.saturating_add(ins_u16);
            self.scored_edit_count = self.scored_edit_count.saturating_add(1);
            let penalty = penalty_hint.unwrap_or(-f32::from(ins_u16));
            self.update_defect(TopDefectCandidate::Indel {
                kind: TopDefectIndelKind::Ins {
                    after1: q_after1,
                    inserted_len: ins_u16,
                },
                score_bits: penalty,
            });
        } else if let Some(pos1) = ConstructPos1::new(after_pos1.max(1)) {
            self.unscored_positions.push(pos1);
        }
    }

    fn record_terminal_insertion(&mut self, after_pos1: u16, inserted_len: usize) {
        if inserted_len == 0 {
            return;
        }
        let ins_u16 = u16::try_from(inserted_len).unwrap_or(u16::MAX);
        self.mutated_sites = self.mutated_sites.saturating_add(ins_u16);
        self.events.push(ConstructMutationEvent::InsJunction {
            after_pos1,
            inserted_len: ins_u16,
        });
        if let Some(pos1) = ConstructPos1::new(after_pos1.max(1)) {
            self.unscored_positions.push(pos1);
        }
    }

    fn into_outcome(mut self) -> ConstructDiffOutcome {
        self.unscored_positions.sort_unstable();
        self.unscored_positions.dedup();
        self.unmodeled_3d_sites.sort_unstable();
        self.unmodeled_3d_sites.dedup();
        let top_defect = self
            .worst_defect
            .or_else(|| (self.mutated_sites == 0).then_some(TopDefectCandidate::WildType));
        ConstructDiffOutcome {
            mutated_sites: self.mutated_sites,
            scored_edit_count: self.scored_edit_count,
            s_msa_count: self.s_msa_count,
            s_3d_count: self.s_3d_count,
            overhang_composite_bits: self.overhang_composite_bits,
            overhang_mpnn_nats: self.overhang_mpnn_nats,
            mpnn_overhang_poisoned: self.mpnn_overhang_poisoned,
            unscored_positions: self.unscored_positions,
            unmodeled_3d_sites: self.unmodeled_3d_sites,
            has_template_mismatch_abstained: self.has_template_mismatch_abstained,
            events: self.events,
            top_defect,
            disulfide_break_site: self.disulfide_break_site,
        }
    }
}

#[derive(Copy, Clone)]
struct DiffSlicePair<'a> {
    cand_slice: &'a [Residue],
    parent_slice: &'a [Residue],
    r_offset: usize,
    q_offset: usize,
    cand_stripped_n: bool,
}

#[derive(Copy, Clone)]
struct AlignedExtrema {
    first_r: Option<usize>,
    last_r: Option<usize>,
    first_q: Option<usize>,
    last_q: Option<usize>,
}

/// Returns `true` when two equal-length residue slices differ at most at `2` positions, guarding
/// fast-path single-residue initiator-`Met1` offset shifts against frame-shifting indels.
#[inline]
fn slices_match_closely(a: &[Residue], b: &[Residue]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .filter(|(x, y)| x != y)
            .take(3)
            .count()
            <= 2
}

/// Returns `true` when the parent construct frame omitted the native initiator `Met1` because an
/// N-terminal expression cassette replaced it (either stripped inside `batch_frame` via
/// `frame.stripped_n` with `Met1` absent from `frame.stripped`, or pre-cleaved by the caller so
/// parent residue 0 aligns to MSA column `1` while centroid column `0` is `Residue::M`).
#[inline]
fn parent_missing_native_met1(
    table: &HoistedClusterEpistasisTable,
    frame: &ParentConstructFrame<'_>,
) -> bool {
    let col0 = frame.pos_to_col.get(frame.strip_offset0).copied().flatten();
    (frame.stripped_n && col0 != Some(0) && frame.stripped.first() != Some(&Residue::M))
        || (col0 == Some(1) && table.centroid_residues.first() == Some(&Residue::M))
}

/// Returns `true` when a candidate's N-terminal cassette actually replaced `parent`'s initiator
/// `Met1` rather than being fused in front of an intact `Met1`.
#[inline]
fn cand_dropped_initiator_met1(cand_slice: &[Residue], parent_slice: &[Residue]) -> bool {
    cand_slice.first() != Some(&Residue::M) || parent_slice.get(1) == Some(&Residue::M)
}

fn resolve_diff_slice_pair<'a>(
    table: &HoistedClusterEpistasisTable,
    cand: CandFrameSlices<'a>,
    frame: &'a ParentConstructFrame<'a>,
) -> Option<DiffSlicePair<'a>> {
    let parent_omits_met1 = parent_missing_native_met1(table, frame);
    let cand_tag_replaced_parent_met1 = cand.stripped_n
        && !parent_omits_met1
        && frame.stripped.first() == Some(&Residue::M)
        && cand_dropped_initiator_met1(cand.stripped, frame.stripped);
    let parent_tag_replaced_cand_met1 = parent_omits_met1
        && cand.stripped.first() == Some(&Residue::M)
        && (!cand.stripped_n || cand.stripped.get(1) == frame.stripped.first());
    if cand.stripped == frame.stripped
        || (cand_tag_replaced_parent_met1
            && frame.stripped.len() > 1
            && cand.stripped == &frame.stripped[1..])
        || (parent_tag_replaced_cand_met1
            && cand.stripped.len() > 1
            && &cand.stripped[1..] == frame.stripped)
    {
        return None;
    }

    let shift_parent_met1 = cand_tag_replaced_parent_met1
        && frame.stripped.len() > 1
        && slices_match_closely(cand.stripped, &frame.stripped[1..]);
    let shift_cand_met1 = !shift_parent_met1
        && parent_tag_replaced_cand_met1
        && cand.stripped.len() > 1
        && slices_match_closely(&cand.stripped[1..], frame.stripped);
    let use_stripped = cand.stripped_n
        || frame.stripped_n
        || cand.stripped_c
        || frame.stripped_c
        || shift_cand_met1;
    let pair = if use_stripped {
        if shift_parent_met1 {
            DiffSlicePair {
                cand_slice: cand.stripped,
                parent_slice: &frame.stripped[1..],
                r_offset: frame.strip_offset0 + 1,
                q_offset: cand.stripped_offset0,
                cand_stripped_n: cand.stripped_n,
            }
        } else if shift_cand_met1 {
            DiffSlicePair {
                cand_slice: &cand.stripped[1..],
                parent_slice: frame.stripped,
                r_offset: frame.strip_offset0,
                q_offset: cand.stripped_offset0 + 1,
                cand_stripped_n: cand.stripped_n,
            }
        } else {
            DiffSlicePair {
                cand_slice: cand.stripped,
                parent_slice: frame.stripped,
                r_offset: frame.strip_offset0,
                q_offset: cand.stripped_offset0,
                cand_stripped_n: cand.stripped_n,
            }
        }
    } else {
        DiffSlicePair {
            cand_slice: cand.raw,
            parent_slice: frame.raw,
            r_offset: 0,
            q_offset: 0,
            cand_stripped_n: cand.stripped_n,
        }
    };
    Some(pair)
}

fn record_projected_interior_diffs(
    acc: &mut DiffAccumulator,
    table: &HoistedClusterEpistasisTable,
    frame: &ParentConstructFrame<'_>,
    slices: DiffSlicePair<'_>,
    mpnn_context: Option<BatchMpnnContext<'_>>,
    rel_indel_hint: Option<f32>,
) -> AlignedExtrema {
    let proj =
        FrameProjection::<Construct, Construct>::build(slices.cand_slice, slices.parent_slice);
    let mut prev: Option<(usize, usize)> = None;
    let mut extrema = AlignedExtrema {
        first_r: None,
        last_r: None,
        first_q: None,
        last_q: None,
    };

    for (local_r, &ref_aa) in slices.parent_slice.iter().enumerate() {
        let Some(q_pos0) = proj.project_back_raw_0based(local_r) else {
            continue;
        };
        let q_idx = q_pos0.as_usize();
        let Some(&cand_aa) = slices.cand_slice.get(q_idx) else {
            continue;
        };
        extrema.first_r.get_or_insert(local_r);
        extrema.last_r = Some(local_r);
        extrema.first_q.get_or_insert(q_idx);
        extrema.last_q = Some(q_idx);

        if let Some((prev_q, prev_r)) = prev {
            if local_r > prev_r + 1 {
                let after1 = u16::try_from(slices.q_offset + prev_q + 1).ok();
                let before1 = u16::try_from(slices.q_offset + q_idx + 1).ok();
                acc.record_deletion_span(
                    frame,
                    (slices.r_offset + prev_r + 1)..(slices.r_offset + local_r),
                    (after1, before1),
                    rel_indel_hint,
                    mpnn_context,
                );
            }
            if q_idx > prev_q + 1 {
                let q_after1 = u16::try_from(slices.q_offset + prev_q + 1).unwrap_or(u16::MAX);
                acc.record_insertion_span(
                    frame,
                    InsDiffSite {
                        left_r: slices.r_offset + prev_r,
                        right_r: slices.r_offset + local_r,
                        q_after1,
                        inserted_len: q_idx - (prev_q + 1),
                    },
                    rel_indel_hint,
                );
            }
        }
        prev = Some((q_idx, local_r));
        if cand_aa != ref_aa {
            acc.record_substitution(
                table,
                frame,
                SubDiffSite {
                    r_idx: slices.r_offset + local_r,
                    q_pos1_disp: slices.q_offset + q_idx + 1,
                    ref_aa,
                    cand_aa,
                },
                mpnn_context,
            );
        }
    }
    extrema
}

fn record_terminal_indel_diffs(
    acc: &mut DiffAccumulator,
    table: &HoistedClusterEpistasisTable,
    frame: &ParentConstructFrame<'_>,
    slices: DiffSlicePair<'_>,
    extrema: AlignedExtrema,
    rel_indel_hint: Option<f32>,
    mpnn_context: Option<BatchMpnnContext<'_>>,
) {
    if let Some(f_r) = extrema.first_r
        && f_r > 0
    {
        // Symmetric N-terminal initiator-Met1 tag-swap exemption: when a candidate's N-terminal
        // cassette replaced the parent's native initiator Met1, omit the 1-aa Met1 deletion even
        // when the candidate also carries other indels preventing equal-length fast-path slicing.
        let is_cand_tag_replaced_parent_met1 = f_r == 1
            && extrema.first_q == Some(0)
            && slices.r_offset == frame.strip_offset0
            && slices.parent_slice.first() == Some(&Residue::M)
            && slices.cand_stripped_n
            && !parent_missing_native_met1(table, frame)
            && cand_dropped_initiator_met1(slices.cand_slice, slices.parent_slice);
        if !is_cand_tag_replaced_parent_met1 {
            let before1 = extrema
                .first_q
                .and_then(|fq| u16::try_from(slices.q_offset + fq + 1).ok());
            acc.record_deletion_span(
                frame,
                slices.r_offset..(slices.r_offset + f_r),
                (None, before1),
                rel_indel_hint,
                mpnn_context,
            );
        }
    }
    if let Some(l_r) = extrema.last_r
        && l_r + 1 < slices.parent_slice.len()
    {
        let after1 = extrema
            .last_q
            .and_then(|lq| u16::try_from(slices.q_offset + lq + 1).ok());
        acc.record_deletion_span(
            frame,
            (slices.r_offset + l_r + 1)..(slices.r_offset + slices.parent_slice.len()),
            (after1, None),
            rel_indel_hint,
            mpnn_context,
        );
    }
    if let Some(f_q) = extrema.first_q
        && f_q > 0
    {
        // Native initiator Met1 retained on an untagged candidate when the parent had an N-terminal
        // expression cassette replacing Met1 is equivalent to WT (mirrors `parent_missing_native_met1`),
        // whereas all other terminal insertions are never scored by MSA/3D indel models.
        let is_initiator_met_tag_swap = f_q == 1
            && extrema.first_r == Some(0)
            && slices.r_offset == frame.strip_offset0
            && slices.cand_slice.first() == Some(&Residue::M)
            && parent_missing_native_met1(table, frame);
        if !is_initiator_met_tag_swap {
            let after_pos1 =
                u16::try_from(slices.r_offset + extrema.first_r.unwrap_or(0)).unwrap_or(0);
            acc.record_terminal_insertion(after_pos1, f_q);
        }
    }
    if let Some(l_q) = extrema.last_q
        && l_q + 1 < slices.cand_slice.len()
    {
        let end_r1 = slices.r_offset
            + extrema
                .last_r
                .unwrap_or(slices.parent_slice.len().saturating_sub(1))
            + 1;
        let after_pos1 = u16::try_from(end_r1).unwrap_or(u16::MAX);
        acc.record_terminal_insertion(after_pos1, slices.cand_slice.len() - (l_q + 1));
    }
}

/// Parent cassette boundaries used for unified parent-anchored cassette + cargo diffing across
/// both MSA/Hybrid (`batch_frame.rs`) and orphan 3D (`mpnn_ensemble.rs`) batch ranking
/// (`INV-AUDIT-ADT-TRUST-5`).
#[derive(Copy, Clone)]
pub(super) struct ParentCassetteSpec<'a> {
    pub(super) raw: &'a [Residue],
    pub(super) cargo: &'a [Residue],
    pub(super) cargo_offset0: usize,
    pub(super) stripped_n: bool,
    pub(super) stripped_c: bool,
}

/// Unscored edits detected in a retained homologous parent terminal cassette.
#[derive(Clone, Debug, Default)]
pub(super) struct CassetteDiffSummary {
    pub(super) mutated_sites: u16,
    pub(super) unscored_positions: Vec<ConstructPos1>,
    pub(super) events: Vec<ConstructMutationEvent>,
}

/// Partitioned candidate cargo slice and any in-place edits inside retained parent cassettes.
pub(super) struct PartitionedCandCassette<'a> {
    pub(super) cargo: &'a [Residue],
    pub(super) cargo_offset0: usize,
    pub(super) stripped_n: bool,
    pub(super) stripped_c: bool,
    pub(super) cassette_diff: CassetteDiffSummary,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TerminalCassetteKind {
    Fusion(crate::biophysics::BuiltInFusionTagKind),
    Protease(&'static str),
    BareAffinity,
}

fn detect_terminal_cassette_kind(raw: &[Residue], is_n_term: bool) -> TerminalCassetteKind {
    if let Some(hit) = crate::biophysics::detect_builtin_fusion_tag(
        crate::types::PolypeptideSlice::full_length(raw),
        crate::biophysics::SignalPeptideOverride::Predicted,
    ) {
        let hit_is_n = hit.terminus == crate::biophysics::FusionTagTerminus::NTerm;
        if hit_is_n == is_n_term {
            return TerminalCassetteKind::Fusion(hit.kind);
        }
    }
    let scan = crate::biophysics::scan_terminal_engineering_cassettes(raw, None);
    let protease = if is_n_term {
        scan.n_protease
    } else {
        scan.c_protease
    };
    if let Some(hit) = protease.cleavable() {
        return TerminalCassetteKind::Protease(hit.label);
    }
    TerminalCassetteKind::BareAffinity
}

/// Minimum pairwise identity percentage (`>= 65%`) required to classify a candidate terminal
/// prefix/suffix as an in-place edit of a retained parent cassette rather than a distinct cassette
/// swap or unrelated terminal insertion (`INV-AUDIT-ADT-TRUST-5`).
const MIN_RETAINED_CASSETTE_IDENTITY_PCT: usize = 65;

fn push_cassette_pos1(out: &mut Vec<ConstructPos1>, r_idx0: usize) {
    if let Some(pos1) = u16::try_from(r_idx0.saturating_add(1))
        .ok()
        .and_then(ConstructPos1::new)
    {
        out.push(pos1);
    }
}

/// Diffs a candidate terminal cassette segment against the parent's raw cassette at
/// `parent_offset0`. Returns `None` when the segments share `< 65%` identity (indicating a
/// distinct cassette swap or unrelated insertion rather than an in-place edit).
fn diff_retained_cassette(
    cand_cass: &[Residue],
    parent_cass: &[Residue],
    parent_offset0: usize,
) -> Option<CassetteDiffSummary> {
    if cand_cass.is_empty() || parent_cass.is_empty() {
        return None;
    }
    if cand_cass == parent_cass {
        return Some(CassetteDiffSummary::default());
    }
    if cand_cass.len() == parent_cass.len() {
        return diff_retained_cassette_equal_len(cand_cass, parent_cass, parent_offset0);
    }
    diff_retained_cassette_projected(cand_cass, parent_cass, parent_offset0)
}

fn diff_retained_cassette_equal_len(
    cand_cass: &[Residue],
    parent_cass: &[Residue],
    parent_offset0: usize,
) -> Option<CassetteDiffSummary> {
    let matches = cand_cass
        .iter()
        .zip(parent_cass.iter())
        .filter(|(a, b)| a == b)
        .count();
    if matches.saturating_mul(100)
        < parent_cass
            .len()
            .saturating_mul(MIN_RETAINED_CASSETTE_IDENTITY_PCT)
    {
        return None;
    }
    let mut summary = CassetteDiffSummary::default();
    for (i, (&c_aa, &p_aa)) in cand_cass.iter().zip(parent_cass.iter()).enumerate() {
        if c_aa != p_aa {
            let r_idx = parent_offset0.saturating_add(i);
            summary.mutated_sites = summary.mutated_sites.saturating_add(1);
            if let Some(pos1) = u16::try_from(r_idx.saturating_add(1))
                .ok()
                .and_then(ConstructPos1::new)
            {
                summary.unscored_positions.push(pos1);
                summary.events.push(ConstructMutationEvent::Sub { pos1 });
            }
        }
    }
    Some(summary)
}

fn diff_retained_cassette_projected(
    cand_cass: &[Residue],
    parent_cass: &[Residue],
    parent_offset0: usize,
) -> Option<CassetteDiffSummary> {
    let proj = FrameProjection::<Construct, Construct>::build(cand_cass, parent_cass);
    let mut matches = 0usize;
    for (r, &p_aa) in parent_cass.iter().enumerate() {
        if let Some(q0) = proj.project_back_raw_0based(r)
            && cand_cass.get(q0.as_usize()) == Some(&p_aa)
        {
            matches += 1;
        }
    }
    let denom = cand_cass.len().max(parent_cass.len());
    if matches.saturating_mul(100) < denom.saturating_mul(MIN_RETAINED_CASSETTE_IDENTITY_PCT) {
        return None;
    }

    let mut summary = CassetteDiffSummary::default();
    let mut prev: Option<(usize, usize)> = None;
    let mut extrema = AlignedExtrema {
        first_r: None,
        last_r: None,
        first_q: None,
        last_q: None,
    };

    for (r, &p_aa) in parent_cass.iter().enumerate() {
        let Some(q0) = proj.project_back_raw_0based(r) else {
            continue;
        };
        let q = q0.as_usize();
        let Some(&c_aa) = cand_cass.get(q) else {
            continue;
        };
        extrema.first_r.get_or_insert(r);
        extrema.last_r = Some(r);
        extrema.first_q.get_or_insert(q);
        extrema.last_q = Some(q);
        if let Some((prev_q, prev_r)) = prev {
            if r > prev_r + 1 {
                record_cassette_del_span(
                    &mut summary,
                    parent_offset0 + prev_r + 1,
                    parent_offset0 + r,
                );
            }
            if q > prev_q + 1 {
                record_cassette_ins(
                    &mut summary,
                    u16::try_from(parent_offset0 + prev_r + 1).unwrap_or(u16::MAX),
                    q - (prev_q + 1),
                );
            }
        }
        prev = Some((q, r));
        if c_aa != p_aa {
            let r_idx = parent_offset0.saturating_add(r);
            summary.mutated_sites = summary.mutated_sites.saturating_add(1);
            if let Some(pos1) = u16::try_from(r_idx.saturating_add(1))
                .ok()
                .and_then(ConstructPos1::new)
            {
                summary.unscored_positions.push(pos1);
                summary.events.push(ConstructMutationEvent::Sub { pos1 });
            }
        }
    }
    record_cassette_terminal_indels(
        &mut summary,
        extrema,
        parent_offset0,
        parent_cass.len(),
        cand_cass.len(),
    );
    Some(summary)
}

fn record_cassette_terminal_indels(
    summary: &mut CassetteDiffSummary,
    extrema: AlignedExtrema,
    parent_offset0: usize,
    parent_len: usize,
    cand_len: usize,
) {
    if let Some(fr) = extrema.first_r
        && fr > 0
    {
        record_cassette_del_span(summary, parent_offset0, parent_offset0 + fr);
    }
    if let Some(lr) = extrema.last_r
        && lr + 1 < parent_len
    {
        record_cassette_del_span(
            summary,
            parent_offset0 + lr + 1,
            parent_offset0 + parent_len,
        );
    }
    if let Some(fq) = extrema.first_q
        && fq > 0
    {
        let after_pos1 = u16::try_from(parent_offset0 + extrema.first_r.unwrap_or(0)).unwrap_or(0);
        record_cassette_ins(summary, after_pos1, fq);
    }
    if let Some(lq) = extrema.last_q
        && lq + 1 < cand_len
    {
        let end_r1 = parent_offset0 + extrema.last_r.unwrap_or(parent_len.saturating_sub(1)) + 1;
        record_cassette_ins(
            summary,
            u16::try_from(end_r1).unwrap_or(u16::MAX),
            cand_len - (lq + 1),
        );
    }
}

fn record_cassette_del_span(
    summary: &mut CassetteDiffSummary,
    start_r: usize,
    end_r_exclusive: usize,
) {
    if end_r_exclusive <= start_r {
        return;
    }
    let del_len = u16::try_from(end_r_exclusive - start_r).unwrap_or(u16::MAX);
    summary.mutated_sites = summary.mutated_sites.saturating_add(del_len);
    let start1 = u16::try_from(start_r + 1).unwrap_or(u16::MAX);
    let end1 = u16::try_from(end_r_exclusive).unwrap_or(u16::MAX);
    summary
        .events
        .push(ConstructMutationEvent::DelSpan { start1, end1 });
    for r in start_r..end_r_exclusive {
        push_cassette_pos1(&mut summary.unscored_positions, r);
    }
}

fn record_cassette_ins(summary: &mut CassetteDiffSummary, after_pos1: u16, inserted_len: usize) {
    if inserted_len == 0 {
        return;
    }
    let ins_u16 = u16::try_from(inserted_len).unwrap_or(u16::MAX);
    summary.mutated_sites = summary.mutated_sites.saturating_add(ins_u16);
    summary.events.push(ConstructMutationEvent::InsJunction {
        after_pos1,
        inserted_len: ins_u16,
    });
    if let Some(pos1) = ConstructPos1::new(after_pos1.max(1)) {
        summary.unscored_positions.push(pos1);
    }
}

fn merge_cassette_summary(dst: &mut CassetteDiffSummary, src: CassetteDiffSummary) {
    dst.mutated_sites = dst.mutated_sites.saturating_add(src.mutated_sites);
    dst.unscored_positions.extend(src.unscored_positions);
    dst.events.extend(src.events);
}

fn is_distinct_intact_cassette_swap(
    cand_raw: &[Residue],
    parent_raw: &[Residue],
    is_n_term: bool,
) -> bool {
    let parent_kind = detect_terminal_cassette_kind(parent_raw, is_n_term);
    let cand_kind = detect_terminal_cassette_kind(cand_raw, is_n_term);
    parent_kind != cand_kind
}

fn partition_n_term_cassette(
    cand_raw: &[Residue],
    cand_stripped_offset0: usize,
    cand_stripped_n: bool,
    parent: ParentCassetteSpec<'_>,
    parent_c_start: usize,
    proj: &FrameProjection<Construct, Construct>,
    cassette_diff: &mut CassetteDiffSummary,
) -> Option<usize> {
    let parent_n_cass = &parent.raw[..parent.cargo_offset0.min(parent.raw.len())];
    if parent_n_cass.is_empty() {
        return None;
    }
    let n_boundary = (parent.cargo_offset0..parent_c_start)
        .find_map(|r| {
            proj.project_back_raw_0based(r)
                .map(|q0| q0.as_usize().saturating_sub(r - parent.cargo_offset0))
        })
        .unwrap_or(cand_stripped_offset0)
        .min(cand_raw.len());
    let cand_n_prefix = &cand_raw[..n_boundary];
    let boundary_consistent = n_boundary == cand_stripped_offset0
        || (cand_stripped_offset0 == n_boundary.saturating_add(1)
            && parent.cargo.first() == Some(&Residue::M)
            && cand_raw.get(cand_stripped_offset0) != Some(&Residue::M))
        || (n_boundary == cand_stripped_offset0.saturating_add(1)
            && cand_raw.get(cand_stripped_offset0) == Some(&Residue::M)
            && parent.cargo.first() != Some(&Residue::M));
    let is_intact_swap = cand_stripped_n
        && boundary_consistent
        && is_distinct_intact_cassette_swap(cand_raw, parent.raw, true);
    if !cand_n_prefix.is_empty()
        && !is_intact_swap
        && let Some(n_diff) = diff_retained_cassette(cand_n_prefix, parent_n_cass, 0)
    {
        merge_cassette_summary(cassette_diff, n_diff);
        return Some(n_boundary);
    }
    None
}

fn partition_c_term_cassette(
    cand_raw: &[Residue],
    cand_stripped_end: usize,
    cand_stripped_c: bool,
    parent: ParentCassetteSpec<'_>,
    parent_c_start: usize,
    proj: &FrameProjection<Construct, Construct>,
    cassette_diff: &mut CassetteDiffSummary,
) -> Option<usize> {
    let parent_c_cass = &parent.raw[parent_c_start..];
    if parent_c_cass.is_empty() {
        return None;
    }
    let c_boundary = (parent.cargo_offset0..parent_c_start)
        .rev()
        .find_map(|r| {
            proj.project_back_raw_0based(r).map(|q0| {
                q0.as_usize()
                    .saturating_add(1)
                    .saturating_add(parent_c_start.saturating_sub(1).saturating_sub(r))
            })
        })
        .unwrap_or(cand_stripped_end)
        .min(cand_raw.len());
    let cand_c_suffix = &cand_raw[c_boundary..];
    let is_intact_swap = cand_stripped_c
        && c_boundary == cand_stripped_end
        && is_distinct_intact_cassette_swap(cand_raw, parent.raw, false);
    if !cand_c_suffix.is_empty()
        && !is_intact_swap
        && let Some(c_diff) = diff_retained_cassette(cand_c_suffix, parent_c_cass, parent_c_start)
    {
        merge_cassette_summary(cassette_diff, c_diff);
        return Some(c_boundary);
    }
    None
}

/// Partitions a candidate construct's terminal cassettes relative to a tagged parent
/// (`INV-AUDIT-ADT-TRUST-5`, preserving `INV-BATCH-TAG-PEEL-1` symmetry):
///
/// 1. Whole-cassette removal or distinct intact cassette swap -> `0` cassette edits.
/// 2. In-place edit of a retained homologous parent cassette (including cassette-breaking edits
///    like `Q19A` in `ENLYFAG` where automated tag stripping partially peeled or missed the tag)
///    -> accumulates 1-based parent-frame edited positions in `cassette_diff` and anchors the
///    candidate's mature cargo slice at the true cargo boundary.
pub(super) fn partition_cand_relative_to_parent_cassettes<'a>(
    cand_raw: &'a [Residue],
    cand_stripped: &'a [Residue],
    cand_stripped_offset0: usize,
    cand_stripped_n: bool,
    cand_stripped_c: bool,
    parent: ParentCassetteSpec<'_>,
) -> PartitionedCandCassette<'a> {
    let cand_stripped_end = cand_stripped_offset0
        .saturating_add(cand_stripped.len())
        .min(cand_raw.len());
    let mut cargo_start = cand_stripped_offset0.min(cand_raw.len());
    let mut cargo_end = cand_stripped_end.max(cargo_start);
    let mut eff_stripped_n = cand_stripped_n;
    let mut eff_stripped_c = cand_stripped_c;
    let mut cassette_diff = CassetteDiffSummary::default();

    if !parent.stripped_n && !parent.stripped_c {
        return PartitionedCandCassette {
            cargo: cand_stripped,
            cargo_offset0: cand_stripped_offset0,
            stripped_n: cand_stripped_n,
            stripped_c: cand_stripped_c,
            cassette_diff,
        };
    }

    let parent_c_start = parent
        .cargo_offset0
        .saturating_add(parent.cargo.len())
        .min(parent.raw.len());
    let parent_n_cass = &parent.raw[..parent.cargo_offset0.min(parent.raw.len())];
    let parent_c_cass = &parent.raw[parent_c_start..];

    let n_exact_match = !parent.stripped_n
        || (cand_stripped_n
            && cand_stripped_offset0 == parent_n_cass.len()
            && cand_raw.get(..cand_stripped_offset0) == Some(parent_n_cass));
    let c_exact_match = !parent.stripped_c
        || (cand_stripped_c
            && cand_raw.len().saturating_sub(cand_stripped_end) == parent_c_cass.len()
            && cand_raw.get(cand_stripped_end..) == Some(parent_c_cass));
    if n_exact_match && c_exact_match {
        return PartitionedCandCassette {
            cargo: cand_stripped,
            cargo_offset0: cand_stripped_offset0,
            stripped_n: cand_stripped_n,
            stripped_c: cand_stripped_c,
            cassette_diff,
        };
    }

    let proj = FrameProjection::<Construct, Construct>::build(cand_raw, parent.raw);
    if parent.stripped_n
        && !n_exact_match
        && let Some(nb) = partition_n_term_cassette(
            cand_raw,
            cand_stripped_offset0,
            cand_stripped_n,
            parent,
            parent_c_start,
            &proj,
            &mut cassette_diff,
        )
    {
        cargo_start = nb;
        eff_stripped_n = true;
    }
    if parent.stripped_c
        && !c_exact_match
        && let Some(cb) = partition_c_term_cassette(
            cand_raw,
            cand_stripped_end,
            cand_stripped_c,
            parent,
            parent_c_start,
            &proj,
            &mut cassette_diff,
        )
    {
        cargo_end = cb;
        eff_stripped_c = true;
    }

    if cargo_end < cargo_start {
        cargo_start = cand_stripped_offset0.min(cand_raw.len());
        cargo_end = cand_stripped_end.max(cargo_start);
    }
    cassette_diff.unscored_positions.sort_unstable();
    cassette_diff.unscored_positions.dedup();
    PartitionedCandCassette {
        cargo: &cand_raw[cargo_start..cargo_end],
        cargo_offset0: cargo_start,
        stripped_n: eff_stripped_n,
        stripped_c: eff_stripped_c,
        cassette_diff,
    }
}

fn analyze_explicit_parent_edit_diff(
    table: &HoistedClusterEpistasisTable,
    cand: CandFrameSlices<'_>,
    frame: &ParentConstructFrame<'_>,
    edit_align: &ExplicitParentEditAlignment,
    mpnn_context: Option<BatchMpnnContext<'_>>,
    disulfide_ctx: DisulfideTrackCtx<'_>,
) -> ConstructDiffOutcome {
    let rel_indel_hint = cand
        .rel_indel_delta
        .is_finite()
        .then_some(cand.rel_indel_delta);
    let mut acc = DiffAccumulator {
        disulfide_ctx,
        ..DiffAccumulator::default()
    };
    let mut prev: Option<(usize, usize)> = None;
    let mut extrema = AlignedExtrema {
        first_r: None,
        last_r: None,
        first_q: None,
        last_q: None,
    };

    for &(q_u16, r_u16) in &edit_align.cand_to_parent_pairs {
        let q_idx = usize::from(q_u16);
        let r_idx = usize::from(r_u16);
        let (Some(&cand_aa), Some(&ref_aa)) = (cand.raw.get(q_idx), frame.raw.get(r_idx)) else {
            continue;
        };
        extrema.first_r.get_or_insert(r_idx);
        extrema.last_r = Some(r_idx);
        extrema.first_q.get_or_insert(q_idx);
        extrema.last_q = Some(q_idx);

        if let Some((prev_q, prev_r)) = prev {
            if r_idx > prev_r + 1 {
                let after1 = u16::try_from(prev_q + 1).ok();
                let before1 = u16::try_from(q_idx + 1).ok();
                acc.record_deletion_span(
                    frame,
                    (prev_r + 1)..r_idx,
                    (after1, before1),
                    rel_indel_hint,
                    mpnn_context,
                );
            }
            if q_idx > prev_q + 1 {
                let q_after1 = u16::try_from(prev_q + 1).unwrap_or(u16::MAX);
                acc.record_insertion_span(
                    frame,
                    InsDiffSite {
                        left_r: prev_r,
                        right_r: r_idx,
                        q_after1,
                        inserted_len: q_idx - (prev_q + 1),
                    },
                    rel_indel_hint,
                );
            }
        }
        prev = Some((q_idx, r_idx));
        if cand_aa != ref_aa {
            acc.record_substitution(
                table,
                frame,
                SubDiffSite {
                    r_idx,
                    q_pos1_disp: q_idx + 1,
                    ref_aa,
                    cand_aa,
                },
                mpnn_context,
            );
        }
    }

    if let Some(f_r) = extrema.first_r
        && f_r > 0
    {
        let before1 = extrema.first_q.and_then(|fq| u16::try_from(fq + 1).ok());
        acc.record_deletion_span(frame, 0..f_r, (None, before1), rel_indel_hint, mpnn_context);
    }
    if let Some(l_r) = extrema.last_r
        && l_r + 1 < frame.raw.len()
    {
        let after1 = extrema.last_q.and_then(|lq| u16::try_from(lq + 1).ok());
        acc.record_deletion_span(
            frame,
            (l_r + 1)..frame.raw.len(),
            (after1, None),
            rel_indel_hint,
            mpnn_context,
        );
    }
    if let Some(f_q) = extrema.first_q
        && f_q > 0
    {
        let after_pos1 = u16::try_from(extrema.first_r.unwrap_or(0)).unwrap_or(0);
        acc.record_terminal_insertion(after_pos1, f_q);
    }
    if let Some(l_q) = extrema.last_q
        && l_q + 1 < cand.raw.len()
    {
        let end_r1 = extrema.last_r.unwrap_or(frame.raw.len().saturating_sub(1)) + 1;
        let after_pos1 = u16::try_from(end_r1).unwrap_or(u16::MAX);
        acc.record_terminal_insertion(after_pos1, cand.raw.len() - (l_q + 1));
    }
    acc.into_outcome()
}

fn cassette_only_diff_outcome(cassette_diff: CassetteDiffSummary) -> ConstructDiffOutcome {
    if cassette_diff.mutated_sites == 0 {
        ConstructDiffOutcome {
            top_defect: Some(TopDefectCandidate::WildType),
            ..ConstructDiffOutcome::default()
        }
    } else {
        ConstructDiffOutcome {
            mutated_sites: cassette_diff.mutated_sites,
            unscored_positions: cassette_diff.unscored_positions,
            events: cassette_diff.events,
            top_defect: None,
            ..ConstructDiffOutcome::default()
        }
    }
}

fn record_close_match_substitutions(
    acc: &mut DiffAccumulator<'_>,
    table: &HoistedClusterEpistasisTable,
    frame: &ParentConstructFrame<'_>,
    slices: DiffSlicePair<'_>,
    mpnn_context: Option<BatchMpnnContext<'_>>,
) {
    for (i, (&ref_aa, &cand_aa)) in slices
        .parent_slice
        .iter()
        .zip(slices.cand_slice.iter())
        .enumerate()
    {
        if cand_aa != ref_aa {
            acc.record_substitution(
                table,
                frame,
                SubDiffSite {
                    r_idx: slices.r_offset + i,
                    q_pos1_disp: slices.q_offset + i + 1,
                    ref_aa,
                    cand_aa,
                },
                mpnn_context,
            );
        }
    }
}

/// Computes exact construct-frame differences, 3D-only overhang contributions, unscored position
/// accounting, and construct-frame `top_defect` / `events` between a candidate and its
/// `ParentAnchored` parent (`INV-AUDIT-STAGE-SSOT-3`, `INV-AUDIT-ADT-TRUST-5`, `Bug 1.6`).
pub(super) fn analyze_parent_anchored_construct_diff(
    table: &HoistedClusterEpistasisTable,
    cand: CandFrameSlices<'_>,
    frame: &ParentConstructFrame<'_>,
    mpnn_context: Option<BatchMpnnContext<'_>>,
    site_track: Option<&PerResidue3dSiteTrack>,
) -> ConstructDiffOutcome {
    if cand.raw == frame.raw {
        return ConstructDiffOutcome {
            top_defect: Some(TopDefectCandidate::WildType),
            ..ConstructDiffOutcome::default()
        };
    }
    let disulfide_ctx = DisulfideTrackCtx::from_frame(site_track, frame);
    if let Some(edit_align) = cand.explicit_alignment
        && edit_align.matches_lengths(frame.raw.len(), cand.raw.len())
    {
        return analyze_explicit_parent_edit_diff(
            table,
            cand,
            frame,
            edit_align,
            mpnn_context,
            disulfide_ctx,
        );
    }

    let partitioned = partition_cand_relative_to_parent_cassettes(
        cand.raw,
        cand.stripped,
        cand.stripped_offset0,
        cand.stripped_n,
        cand.stripped_c,
        ParentCassetteSpec {
            raw: frame.raw,
            cargo: frame.stripped,
            cargo_offset0: frame.strip_offset0,
            stripped_n: frame.stripped_n,
            stripped_c: frame.stripped_c,
        },
    );
    let eff_cand = CandFrameSlices {
        stripped: partitioned.cargo,
        stripped_offset0: partitioned.cargo_offset0,
        stripped_n: partitioned.stripped_n,
        stripped_c: partitioned.stripped_c,
        ..cand
    };
    let cassette_diff = partitioned.cassette_diff;

    let Some(slices) = resolve_diff_slice_pair(table, eff_cand, frame) else {
        return cassette_only_diff_outcome(cassette_diff);
    };

    let rel_indel_hint = cand
        .rel_indel_delta
        .is_finite()
        .then_some(cand.rel_indel_delta);

    let mut acc = DiffAccumulator {
        mutated_sites: cassette_diff.mutated_sites,
        unscored_positions: cassette_diff.unscored_positions,
        events: cassette_diff.events,
        disulfide_ctx,
        ..DiffAccumulator::default()
    };
    if slices_match_closely(slices.cand_slice, slices.parent_slice) {
        record_close_match_substitutions(&mut acc, table, frame, slices, mpnn_context);
        return acc.into_outcome();
    }

    let extrema = record_projected_interior_diffs(
        &mut acc,
        table,
        frame,
        slices,
        mpnn_context,
        rel_indel_hint,
    );
    record_terminal_indel_diffs(
        &mut acc,
        table,
        frame,
        slices,
        extrema,
        rel_indel_hint,
        mpnn_context,
    );
    acc.into_outcome()
}

/// Strips detected synthetic terminal engineering cassettes and built-in solubility fusion tags
/// (e.g., `His6-TEV`, `His6-3C`, `His6-SUMO`, `His6-MBP-TEV`, `C-term Strep-II`) from a batch
/// candidate prior to centroid projection (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`, `INV-W3A-2`,
/// `INV-BATCH-TAG-PEEL-1`), returning `(stripped_slice, construct_offset_0based)`.
#[must_use]
pub fn strip_non_homologous_terminal_cassette<'a>(
    residues: &'a [Residue],
    centroid: &[Residue],
) -> (&'a [Residue], usize) {
    let res = strip_non_homologous_terminal_cassette_detailed(residues, centroid);
    (res.slice, res.offset0)
}

/// Detailed terminal cassette peeling returning both the cargo slice/offset and explicit flags
/// indicating whether an N-terminal or C-terminal synthetic cassette was stripped (`RW-3`).
///
/// - Built-in large fusions and un-proteased bare affinity runs are stripped **only** when the
///   overhang is non-homologous (`< 60%` exact identity) to the centroid's corresponding terminus,
///   protecting native SUMO/MBP/GST/Trx domains and native poly-His tracts.
/// - Explicit cleavable terminal protease cassettes (`n_protease.is_cleavable()` /
///   `c_protease.is_cleavable()`, e.g., `MGSSHHHHHHSSGENLYFQG`, `LEVLFQGP`, `LVPRGS`) are peeled
///   unconditionally so a PDB-contaminated cluster centroid carrying an engineered tag never
///   penalizes tagged vs. untagged WT constructs in parent-anchored or cold-batch mode.
#[must_use]
pub fn strip_non_homologous_terminal_cassette_detailed<'a>(
    residues: &'a [Residue],
    centroid: &[Residue],
) -> TerminalCassetteStripResult<'a> {
    const MIN_CORE_AFTER_STRIP: usize = 15;
    if residues.len() <= MIN_CORE_AFTER_STRIP || centroid.is_empty() {
        return TerminalCassetteStripResult {
            slice: residues,
            offset0: 0,
            stripped_n_cassette: false,
            stripped_c_cassette: false,
        };
    }
    let mut slice = residues;
    let mut offset0 = 0usize;
    let mut stripped_n_cassette = false;
    let mut stripped_c_cassette = false;

    // Step A: Built-in large solubility fusions (His6-SUMO, His6-MBP-TEV, GST, Trx, NusA, GB1)
    // guarded by centroid terminus non-homology so native fusion-homolog families stay intact.
    if let Some(hit) = crate::biophysics::detect_builtin_fusion_tag(
        crate::types::PolypeptideSlice::full_length(slice),
        crate::biophysics::SignalPeptideOverride::Predicted,
    ) {
        let mut s0 =
            usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1)).min(slice.len());
        let e0 = usize::from(hit.cargo_span_1based.end_1based())
            .min(slice.len())
            .max(s0);
        if hit.terminus == crate::biophysics::FusionTagTerminus::NTerm {
            let peeled = crate::biophysics::peel_chained_n_terminal_protease(
                slice,
                crate::biophysics::ProteaseCutHit {
                    label: hit.protease_label,
                    motif_start: hit.scissile_cut_0based,
                    scissile_cut: hit.scissile_cut_0based,
                    motif_recognition_end: hit.motif_recognition_end_0based,
                },
                e0,
            );
            if peeled.motif_recognition_end > hit.motif_recognition_end_0based {
                s0 = peeled.motif_recognition_end.min(e0);
            }
        }
        let is_n_term = hit.terminus == crate::biophysics::FusionTagTerminus::NTerm;
        let overhang = if is_n_term {
            &slice[..s0]
        } else {
            &slice[e0..]
        };
        if !overhang.is_empty()
            && e0.saturating_sub(s0) >= MIN_CORE_AFTER_STRIP
            && !prefix_matches_terminus(overhang, centroid, is_n_term)
        {
            slice = &slice[s0..e0];
            offset0 = offset0.saturating_add(s0);
            if is_n_term {
                stripped_n_cassette = true;
            } else {
                stripped_c_cassette = true;
            }
        }
    }

    // Step B: Small terminal affinity / protease cassettes. Explicit cleavable protease cassettes
    // peel unconditionally; bare affinity runs retain the `< 60%` centroid non-homology guard.
    let cassette = crate::biophysics::scan_terminal_engineering_cassettes(slice, None);
    let mut s0 = cassette.n_synthetic_end.min(slice.len());
    let mut e0 = cassette.c_synthetic_start.min(slice.len()).max(s0);
    if s0 == 0 && e0 == slice.len() {
        return TerminalCassetteStripResult {
            slice,
            offset0,
            stripped_n_cassette,
            stripped_c_cassette,
        };
    }
    if s0 > 0
        && !cassette.n_protease.is_cleavable()
        && prefix_matches_terminus(&slice[..s0], centroid, true)
    {
        s0 = 0;
    }
    if e0 < slice.len()
        && !cassette.c_protease.is_cleavable()
        && prefix_matches_terminus(&slice[e0..], centroid, false)
    {
        e0 = slice.len();
    }
    if e0.saturating_sub(s0) >= MIN_CORE_AFTER_STRIP && (s0 > 0 || e0 < slice.len()) {
        if s0 > 0 {
            stripped_n_cassette = true;
        }
        if e0 < slice.len() {
            stripped_c_cassette = true;
        }
        TerminalCassetteStripResult {
            slice: &slice[s0..e0],
            offset0: offset0.saturating_add(s0),
            stripped_n_cassette,
            stripped_c_cassette,
        }
    } else {
        TerminalCassetteStripResult {
            slice,
            offset0,
            stripped_n_cassette,
            stripped_c_cassette,
        }
    }
}

fn prefix_matches_terminus(overhang: &[Residue], centroid: &[Residue], is_n_term: bool) -> bool {
    let ov_len = overhang.len();
    if ov_len == 0 || centroid.len() < ov_len {
        return false;
    }
    let cent_slice = if is_n_term {
        &centroid[..ov_len]
    } else {
        &centroid[centroid.len() - ov_len..]
    };
    let exact = overhang
        .iter()
        .zip(cent_slice.iter())
        .filter(|&(a, b)| a == b)
        .count();
    exact.saturating_mul(5) >= ov_len.saturating_mul(3)
}
