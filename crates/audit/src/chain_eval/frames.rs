//! Typed Sequence Coordinate Frames & Cargo-to-Expressed Rebasing
//! (`pvault_audit::chain_eval::frames`).
//!
//! Separates the full submitted expressed construct (`ExpressedPolypeptide<'a>`) from the
//! post-cleavage mature polypeptide (`MatureCargoView<'a>`) at compile time, and centralizes
//! total cargo-to-expressed 1-based coordinate rebasing (`CargoToExpressedFrame`) for N- and
//! C-terminal built-in fusion constructs (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `INV-W0-1`).

use super::ChainEvolutionaryAnd3dExtras;
use super::biology::ResolvedSignalPeptide;
use super::motifs::PartitionedChainMotifs;
use super::outcomes::{CladeEvalOutcome, RescueTrackOutcome};
use crate::dto::ChainSurfaceAuditDto;
use crate::linkers_orthologs::ChainDomainsAndLinkers;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, CleavageMatureProfileDto, SignalPeptideProvenance, SolubleCoreCropDto,
    TopologySpanDto, TopologySpanKind,
};
use pvault_core::types::{
    CentroidCol, CentroidCol0, Construct, ConstructPos1, ConstructSpan1, FrameProjection,
    PolypeptideSlice, Pos0, Residue, SequenceTermini,
};
use pvault_query::colabfold::ParsedFastaChain;
use std::borrow::Cow;
use std::ops::Range;

/// Extreme C-terminal 4-aa `CaptureSelect` `C-tag` motif (`EPEA`).
pub(super) const EXTREME_CTAG_EPEA: [Residue; 4] = [Residue::E, Residue::P, Residue::E, Residue::A];

/// Returns `true` iff `query` ends with `EPEA` AND its last 4 residues align 1-to-1 flush to
/// `homolog`'s extreme C-terminus with zero overhang and `>= 75%` (`>= 3 / 4`) residue identity
/// (`INV-W1A-CONSERVED-CTAG-4`).
#[must_use]
pub(super) fn is_flush_conserved_cterm_epea(query: &[Residue], homolog: &[Residue]) -> bool {
    let q_len = query.len();
    let h_len = homolog.len();
    if q_len < 4 || h_len < 4 || query[(q_len - 4)..] != EXTREME_CTAG_EPEA {
        return false;
    }
    let h_tail = &homolog[(h_len - 4)..];
    let tail_matches = EXTREME_CTAG_EPEA
        .iter()
        .zip(h_tail)
        .filter(|&(a, b)| a == b)
        .count();
    if tail_matches < 3 {
        return false;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(query, homolog);
    let q_base = q_len - 4;
    let h_base = h_len - 4;
    for offset in 0..4 {
        let Some(q_col) = Pos0::<Construct>::try_from_usize(q_base + offset) else {
            return false;
        };
        let Some(h_col) = proj.project_0based(q_col) else {
            return false;
        };
        if h_col.as_usize() != h_base + offset {
            return false;
        }
    }
    true
}

/// Zero-copy typed view of the full submitted expressed construct (`1..=L_exp`, `INV-W0-1`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ExpressedPolypeptide<'a>(PolypeptideSlice<'a>);

impl<'a> ExpressedPolypeptide<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(slice: PolypeptideSlice<'a>) -> Self {
        Self(slice)
    }

    #[inline]
    #[must_use]
    pub(crate) fn from_parsed_chain(chain: &'a ParsedFastaChain) -> Self {
        Self(chain.as_polypeptide_slice())
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_slice(self) -> PolypeptideSlice<'a> {
        self.0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn residues(self) -> &'a [Residue] {
        self.0.residues()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        self.0.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn termini(self) -> SequenceTermini {
        self.0.termini()
    }

    #[inline]
    #[must_use]
    pub(crate) fn subslice(self, range: Range<usize>) -> Option<PolypeptideSlice<'a>> {
        self.0.subslice(range)
    }
}

/// Zero-copy typed view of the post-cleavage mature polypeptide inside `ExpressedPolypeptide<'a>`
/// (`INV-W0-1`).
///
/// Guarantees a non-empty subslice (`1 <= expressed_span.start <= expressed_span.end <= L_exp`)
/// with exact expressed-frame coordinates and tag-shift state so downstream biophysics, fitness,
/// and cysteine accounting routines never accidentally read uncleaved tags or raw sequences.
#[derive(Copy, Clone, Debug)]
pub(crate) struct MatureCargoView<'a> {
    expressed_span: ConstructSpan1,
    slice: PolypeptideSlice<'a>,
    is_tag_shifted: bool,
}

impl<'a> MatureCargoView<'a> {
    /// Derives the canonical post-cleavage mature polypeptide view from `expressed` and
    /// `cleavage` (`INV-W0-1`).
    ///
    /// Returns `None` when `expressed` is empty, `cleavage.mature_len == 0`, `cleavage.mature_span`
    /// is absent, or the clamped interval is empty.
    #[must_use]
    pub(crate) fn from_cleavage_profile(
        expressed: ExpressedPolypeptide<'a>,
        cleavage: &CleavageMatureProfileDto,
    ) -> Option<Self> {
        if expressed.is_empty() || cleavage.mature_len == 0 {
            return None;
        }
        let raw_span = cleavage.mature_span?;
        let exp_len = expressed.len();
        let s0 = usize::from(raw_span.start_1based().saturating_sub(1)).min(exp_len);
        let e0 = usize::from(raw_span.end_1based()).min(exp_len).max(s0);
        if e0 <= s0 {
            return None;
        }
        let slice = expressed.subslice(s0..e0)?;
        let start1 = u16::try_from(s0.saturating_add(1)).ok()?;
        let end1 = u16::try_from(e0).ok()?;
        let expressed_span = ConstructSpan1::from_raw_1based(start1, end1)?;
        let is_tag_shifted = s0 > 0 || e0 < exp_len;
        Some(Self {
            expressed_span,
            slice,
            is_tag_shifted,
        })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn expressed_span(self) -> ConstructSpan1 {
        self.expressed_span
    }

    #[inline]
    #[must_use]
    pub(crate) const fn slice(self) -> PolypeptideSlice<'a> {
        self.slice
    }

    #[inline]
    #[must_use]
    pub(crate) const fn residues(self) -> &'a [Residue] {
        self.slice.residues()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        self.slice.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_tag_shifted(self) -> bool {
        self.is_tag_shifted
    }

    /// Returns the post-signal-peptide mature residue slice respecting single-authority
    /// [`ResolvedSignalPeptide`] (trimming strictly when `sp` is `Active` and overlaps the
    /// N-terminus of `expressed_span`; leaving `self.residues()` untouched when `None`,
    /// `ActiveUnlocalizedCurated`, or `SuppressedCytoplasmic`).
    #[must_use]
    pub(crate) fn post_sp_residues(self, sp: ResolvedSignalPeptide) -> &'a [Residue] {
        let Some(sp_end) = sp.cleavage_pos() else {
            return self.slice().residues();
        };
        let sp_end0 = usize::from(sp_end.get());
        let mat_s0 = if self.is_tag_shifted() {
            usize::from(self.expressed_span().start_1based().saturating_sub(1))
        } else {
            0
        };
        let rel_trim = sp_end0.saturating_sub(mat_s0).min(self.len());
        &self.slice().residues()[rel_trim..]
    }
}

/// Unconditionally extracted expressed-frame signal peptide bounds for an N-terminally shifted
/// fusion construct (`cargo_offset0 > 0`), preserving cassette-masked leaders (`sp_start > 1`).
#[derive(Clone, Debug, Default)]
pub(super) struct ExpressedSpContext {
    pub(super) has_signal_peptide: bool,
    pub(super) provenance: Option<SignalPeptideProvenance>,
    pub(super) cleavage_pos: Option<ConstructPos1>,
    pub(super) topology_span: Option<TopologySpanDto>,
}

/// Total cargo-to-expressed 1-based coordinate-frame translator and per-residue mask expander
/// (`INV-W2A-THREE-PHASE-BIFURCATION-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct CargoToExpressedFrame {
    offset0: u16,
    expressed_len: usize,
    is_bifurcated: bool,
}

impl CargoToExpressedFrame {
    #[inline]
    pub(super) fn from_fusion(
        builtin_fusion: Option<BuiltInFusionTagHit>,
        expressed_len: usize,
    ) -> Self {
        match builtin_fusion {
            Some(hit) => Self {
                offset0: hit.cargo_span_1based.start_1based().saturating_sub(1),
                expressed_len,
                is_bifurcated: true,
            },
            None => Self {
                offset0: 0,
                expressed_len,
                is_bifurcated: false,
            },
        }
    }

    #[inline]
    pub(super) const fn is_shifted(self) -> bool {
        self.offset0 > 0
    }

    #[inline]
    pub(super) const fn is_bifurcated(self) -> bool {
        self.is_bifurcated
    }

    #[inline]
    fn shift_pos(self, pos: ConstructPos1) -> ConstructPos1 {
        if self.offset0 == 0 {
            return pos;
        }
        pos.get()
            .checked_add(self.offset0)
            .and_then(ConstructPos1::new)
            .unwrap_or(pos)
    }

    #[inline]
    fn shift_span(self, span: ConstructSpan1) -> ConstructSpan1 {
        if self.offset0 == 0 {
            return span;
        }
        span.checked_shift(self.offset0).unwrap_or(span)
    }

    pub(super) fn expand_bool_mask(self, cargo_mask: &[bool]) -> Cow<'_, [bool]> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_mask.len() == self.expressed_len) {
            return Cow::Borrowed(cargo_mask);
        }
        let mut out = vec![false; self.expressed_len];
        let s0 = usize::from(self.offset0);
        for (i, &flag) in cargo_mask.iter().enumerate() {
            if let Some(slot) = out.get_mut(s0.saturating_add(i)) {
                *slot = flag;
            }
        }
        Cow::Owned(out)
    }

    fn expand_aligned_cols(
        self,
        cargo_cols: Vec<Option<CentroidCol0>>,
    ) -> Vec<Option<CentroidCol0>> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_cols.len() == self.expressed_len) {
            return cargo_cols;
        }
        let mut out = vec![None; self.expressed_len];
        let s0 = usize::from(self.offset0);
        for (i, col_opt) in cargo_cols.into_iter().enumerate() {
            if let Some(slot) = out.get_mut(s0.saturating_add(i)) {
                *slot = col_opt;
            }
        }
        out
    }

    pub(super) fn rebase_soluble_core_crop(
        self,
        crop: &mut SolubleCoreCropDto,
        expressed_sp: Option<&ExpressedSpContext>,
    ) {
        if self.offset0 > 0 {
            crop.recommended_span = crop.recommended_span.map(|sp| self.shift_span(sp));
            for ts in &mut crop.topology_spans {
                ts.span = self.shift_span(ts.span);
            }
            for motif in &mut crop.removed_functional_motifs {
                motif.span = self.shift_span(motif.span);
            }
            for rat in &mut crop.rationale {
                if let Some(shifted) = shift_text_aa_coords(rat, self.offset0) {
                    *rat = shifted;
                }
            }
            // Cargo SP (if any) is interior to the expressed construct when offset0 > 0; replace
            // cleanly with the unconditionally extracted expressed N-terminal/cassette-masked SP.
            crop.topology_spans
                .retain(|ts| ts.kind != TopologySpanKind::SignalPeptide);
            crop.signal_peptide_cleavage_pos = None;
            if let Some(sp_ctx) = expressed_sp {
                crop.signal_peptide_cleavage_pos = sp_ctx.cleavage_pos;
                if let Some(sp_span) = sp_ctx.topology_span {
                    crop.topology_spans.insert(0, sp_span);
                }
            }
        }
    }

    pub(super) fn rebase_crop_abstention_reason(self, reason: &mut Option<Cow<'static, str>>) {
        if self.offset0 == 0 {
            return;
        }
        if let Some(cow) = reason.as_mut()
            && let Some(shifted) = shift_text_aa_coords(cow.as_ref(), self.offset0)
        {
            *cow = Cow::Owned(shifted);
        }
    }

    pub(super) fn rebase_evo_3d(self, evo_3d: &mut ChainEvolutionaryAnd3dExtras) {
        if !self.is_bifurcated {
            return;
        }
        if self.offset0 > 0 {
            if let CladeEvalOutcome::Evaluated {
                ref mut violations, ..
            } = evo_3d.clade_outcome
            {
                for viol in violations {
                    viol.query_pos_1based = viol.query_pos_1based.map(|p| self.shift_pos(p));
                }
            }
            if let Some(surf) = evo_3d.surface_audit.as_mut() {
                self.rebase_surface_audit(surf);
            }
            for cys in &mut evo_3d.raw_tail_exposed_free_cysteines {
                cys.residue_1based = self.shift_pos(cys.residue_1based);
            }
            if let RescueTrackOutcome::Proposed(ref mut muts) = evo_3d.pross_outcome {
                for m in muts {
                    m.position_1based = self.shift_pos(m.position_1based);
                }
            }
            if let RescueTrackOutcome::Proposed(ref mut patches) = evo_3d.serp_outcome {
                for patch in patches {
                    patch.span = self.shift_span(patch.span);
                    for tok in &mut patch.suggested_substitutions {
                        if let Some(shifted) = shift_substitution_token(tok, self.offset0) {
                            *tok = shifted;
                        }
                    }
                }
            }
        }
        if let Some(cols) = evo_3d.aligned_query_cols.take() {
            evo_3d.aligned_query_cols = Some(self.expand_aligned_cols(cols));
        }
        if let Some(mask) = evo_3d.extra_cofactor_pocket_mask.take() {
            evo_3d.extra_cofactor_pocket_mask = Some(self.expand_bool_mask(&mask).into_owned());
        }
    }

    fn rebase_surface_audit(self, surf: &mut ChainSurfaceAuditDto) {
        for pair in &mut surf.disulfide_pairs {
            pair.res_i_1based = self.shift_pos(pair.res_i_1based);
            pair.res_j_1based = self.shift_pos(pair.res_j_1based);
        }
        for cys in &mut surf.exposed_free_cysteines {
            cys.residue_1based = self.shift_pos(cys.residue_1based);
        }
        for pos in &mut surf.metal_coordinated_residues {
            *pos = self.shift_pos(*pos);
        }
        for dom in &mut surf.projected_domains {
            dom.query_span = self.shift_span(dom.query_span);
        }
    }

    pub(super) fn rebase_domains_and_linkers(self, dl: &mut ChainDomainsAndLinkers) {
        if self.offset0 == 0 {
            return;
        }
        for dom in &mut dl.domains {
            dom.span = self.shift_span(dom.span);
        }
        for lnk in &mut dl.inter_domain_linkers {
            lnk.span = self.shift_span(lnk.span);
        }
        for m in &mut dl.template_mutations {
            m.pos_1based = self.shift_pos(m.pos_1based);
            m.hgvs_short = format!("{}{}{}", m.ref_residue, m.pos_1based.get(), m.alt_residue);
        }
    }

    pub(super) fn rebase_motifs(self, motifs: &mut PartitionedChainMotifs) {
        if self.offset0 == 0 {
            return;
        }
        for m in &mut motifs.liability_motifs {
            if let Some(old_sp) = m.span {
                let new_sp = self.shift_span(old_sp);
                let old_tok = format!("[{}..={}]", old_sp.start_1based(), old_sp.end_1based());
                let new_tok = format!("[{}..={}]", new_sp.start_1based(), new_sp.end_1based());
                m.display = m.display.replacen(&old_tok, &new_tok, 1);
                m.span = Some(new_sp);
            }
        }
        for sp in &mut motifs.nglyc_spans {
            *sp = self.shift_span(*sp);
        }
    }
}

fn shift_substitution_token(token: &str, offset0: u16) -> Option<String> {
    if offset0 == 0 {
        return None;
    }
    let trimmed = token.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || !bytes[bytes.len() - 1].is_ascii_alphabetic()
    {
        return None;
    }
    let pos1 = trimmed[1..bytes.len() - 1].parse::<u16>().ok()?;
    let shifted = pos1.checked_add(offset0)?;
    Some(format!(
        "{}{shifted}{}",
        char::from(bytes[0]),
        char::from(bytes[bytes.len() - 1])
    ))
}

fn parse_u16_prefix(s: &str) -> Option<(u16, usize)> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    if end == 0 {
        return None;
    }
    let val = s[..end].parse::<u16>().ok()?;
    Some((val, end))
}

fn shift_text_aa_coords(text: &str, offset0: u16) -> Option<String> {
    if offset0 == 0 || (!text.contains("aa ") && !text.contains("micro-snap at ")) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    let mut changed = false;

    while i < bytes.len() {
        let at_word_boundary = i == 0 || matches!(bytes[i - 1], b'(' | b' ' | b',' | b'[');
        if at_word_boundary
            && text[i..].starts_with("aa ")
            && let Some((start_pos, digits_len)) = parse_u16_prefix(&text[i + 3..])
            && let Some(shifted_start) = start_pos.checked_add(offset0)
        {
            out.push_str("aa ");
            out.push_str(&shifted_start.to_string());
            let mut next = i + 3 + digits_len;
            if let Some(sep) = if text[next..].starts_with("..=") {
                Some("..=")
            } else if text[next..].starts_with("..") {
                Some("..")
            } else {
                None
            } && let Some((end_pos, end_digits)) = parse_u16_prefix(&text[next + sep.len()..])
                && let Some(shifted_end) = end_pos.checked_add(offset0)
            {
                out.push_str(sep);
                out.push_str(&shifted_end.to_string());
                next += sep.len() + end_digits;
            }
            i = next;
            changed = true;
            continue;
        }
        if text[i..].starts_with("micro-snap at ") {
            let prefix_len = "micro-snap at ".len();
            let rest = &text[i + prefix_len..];
            if let Some(first_b) = rest.as_bytes().first().copied()
                && first_b.is_ascii_uppercase()
                && let Some((pos, digits_len)) = parse_u16_prefix(&rest[1..])
                && let Some(shifted) = pos.checked_add(offset0)
            {
                out.push_str("micro-snap at ");
                out.push(char::from(first_b));
                out.push_str(&shifted.to_string());
                i += prefix_len + 1 + digits_len;
                changed = true;
                continue;
            }
        }
        let ch = text[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}
