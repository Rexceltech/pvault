//! Terminal Boundary Secondary-Structure Cap & Reference Truncation Evaluators.

use super::{CleavageMatureProfileDto, MIN_MATURE_CORE_LEN};
use crate::types::{
    Canonical, Construct, ConstructSpan1, FrameProjection, Residue, SecondaryStructure,
};
use serde::{Deserialize, Serialize};

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum TerminalCapDefectLocus {
    #[default]
    None = 0,
    NTerminus = 1,
    CTerminus = 2,
    BothTermini = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum TerminalCapNoteKind {
    #[default]
    None = 0,
    UncleavedSpAndProline = 1,
    UncleavedSp = 2,
    CProlineOverhang = 3,
    GenericCapOrOverhang = 4,
    Dssp3dSeveredElement = 5,
}

/// Verified 3D Kabsch-Sander (1983) DSSP mid-element terminal truncation evidence for one terminus
/// (`INV-W3B-DSSP-TERMINAL-CUT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DsspTerminusCut {
    /// Severed secondary-structure element class (`SecondaryStructure::Helix` or `SecondaryStructure::Sheet`).
    pub element: SecondaryStructure,
    /// 1-based full-construct coordinate of the severed terminal residue.
    pub construct_pos_1based: u16,
    /// Optional 1-based full-construct inward DSSP coil/turn snap coordinate strictly for a
    /// dangling `<= 4 aa` stub of an independent adjacent domain (`INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`);
    /// `None` whenever the excised flank packs against the retained folded 3D domain.
    pub inward_loop_snap_1based: Option<u16>,
}

impl DsspTerminusCut {
    #[inline]
    const fn is_structured(self) -> bool {
        matches!(
            self.element,
            SecondaryStructure::Helix | SecondaryStructure::Sheet
        )
    }

    #[inline]
    const fn element_label(self) -> &'static str {
        match self.element {
            SecondaryStructure::Helix => "α-helix",
            SecondaryStructure::Sheet => "β-strand",
            SecondaryStructure::Turn | SecondaryStructure::Loop => "secondary-structure element",
        }
    }

    #[inline]
    const fn shifted_by(self, offset: u16) -> Self {
        Self {
            element: self.element,
            construct_pos_1based: self.construct_pos_1based.saturating_add(offset),
            inward_loop_snap_1based: match self.inward_loop_snap_1based {
                Some(pos) => Some(pos.saturating_add(offset)),
                None => None,
            },
        }
    }
}

/// Cohesive 3D Kabsch-Sander DSSP terminal boundary cut evidence applied onto
/// [`TerminalBoundaryCapAuditDto`] (`INV-W3B-DSSP-TERMINAL-CUT-1`, `INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DsspTerminalCutEvidence {
    pub n_cut: Option<DsspTerminusCut>,
    pub c_cut: Option<DsspTerminusCut>,
    pub eval_start_1based: u16,
    pub eval_end_1based: u16,
    pub full_seq_len: u16,
}

/// N/C-terminal boundary secondary-structure cap & hydrophobic overhang check.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TerminalBoundaryCapAuditDto {
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub cuts_structured_element: bool,
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub hydrophobic_overhang: bool,
    /// `true` when the C-terminal boundary exposes a disordered proline-rich tail (`>= 4` Pro in
    /// the last 6 residues); kept strictly distinct from `cuts_structured_element` because
    /// poly-Pro tails are intrinsically disordered rather than severed secondary-structure elements.
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub disordered_proline_overhang: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapped_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_note: Option<String>,
    #[serde(skip)]
    pub(super) defect_locus: TerminalCapDefectLocus,
    #[serde(skip)]
    note_kind: TerminalCapNoteKind,
    #[serde(skip)]
    eval_start_1based: u16,
    #[serde(skip)]
    eval_end_1based: u16,
    #[serde(skip)]
    uncleaved_sp_end_core0: Option<u16>,
    #[serde(skip)]
    dssp_n_cut: Option<DsspTerminusCut>,
    #[serde(skip)]
    dssp_c_cut: Option<DsspTerminusCut>,
}

impl TerminalBoundaryCapAuditDto {
    #[inline]
    #[must_use]
    pub const fn has_cap_defect(&self) -> bool {
        self.cuts_structured_element
            || self.hydrophobic_overhang
            || self.disordered_proline_overhang
    }

    /// Returns `true` iff this boundary cap audit is a no-op (zero cap defects, no boundary note,
    /// and no non-trivial snapped trim) and can be omitted cleanly from wire JSON.
    #[inline]
    #[must_use]
    pub const fn is_noop(&self) -> bool {
        let span_is_noop = match self.snapped_span {
            None => true,
            Some(span) => {
                self.eval_start_1based > 0
                    && span.start_1based() == self.eval_start_1based
                    && span.end_1based() == self.eval_end_1based
            }
        };
        !self.has_cap_defect() && self.boundary_note.is_none() && span_is_noop
    }

    /// Returns `true` when the sole terminal boundary cap defect is an uncleaved N-terminal
    /// signal peptide leader (with no C-terminal overhang or 3D DSSP mid-element cut), allowing
    /// `Cytosolic` diagnostics to avoid duplicating `SIGNAL_PEPTIDE_IN_CYTOSOLIC` (`P0-5`).
    #[inline]
    #[must_use]
    pub const fn is_solely_uncleaved_sp_defect(&self) -> bool {
        matches!(self.note_kind, TerminalCapNoteKind::UncleavedSp)
            && self.dssp_n_cut.is_none()
            && self.dssp_c_cut.is_none()
    }

    fn format_dssp_3d_boundary_note(
        &self,
        eval_s: u16,
        eval_e: u16,
        snapped_s: u16,
        snapped_e: u16,
    ) -> String {
        let lead = match (self.dssp_n_cut, self.dssp_c_cut) {
            (Some(nc), Some(cc)) => format!(
                "3D Kabsch-Sander DSSP indicates N-terminal boundary (aa {}) severs a {} and C-terminal boundary (aa {}) severs a {}",
                nc.construct_pos_1based,
                nc.element_label(),
                cc.construct_pos_1based,
                cc.element_label(),
            ),
            (Some(nc), None) => format!(
                "3D Kabsch-Sander DSSP indicates N-terminal boundary (aa {}) severs a {}",
                nc.construct_pos_1based,
                nc.element_label(),
            ),
            (None, Some(cc)) if self.uncleaved_sp_end_core0.is_some() => format!(
                "N-terminal boundary retains an uncleaved signal peptide leader and 3D Kabsch-Sander DSSP indicates C-terminal boundary (aa {}) severs a {}",
                cc.construct_pos_1based,
                cc.element_label(),
            ),
            (None, Some(cc)) => format!(
                "3D Kabsch-Sander DSSP indicates C-terminal boundary (aa {}) severs a {}",
                cc.construct_pos_1based,
                cc.element_label(),
            ),
            (None, None) => {
                "3D Kabsch-Sander DSSP indicates terminal boundary severs a secondary-structure element"
                    .to_owned()
            }
        };
        if snapped_s != eval_s || snapped_e != eval_e {
            format!("{lead}; consider snapping crop to aa {snapped_s}..={snapped_e}.")
        } else {
            format!(
                "{lead} of the folded 3D domain; extend construct boundaries outward to intact loop/domain boundaries rather than trimming further into the fold."
            )
        }
    }

    fn format_active_boundary_note(&self, snapped_s: u16, snapped_e: u16) -> Option<String> {
        let eval_s = self.eval_start_1based.max(1);
        let eval_e = self.eval_end_1based.max(eval_s);
        if self.note_kind == TerminalCapNoteKind::Dssp3dSeveredElement {
            return Some(self.format_dssp_3d_boundary_note(eval_s, eval_e, snapped_s, snapped_e));
        }
        let kind = if self.note_kind == TerminalCapNoteKind::None {
            TerminalCapNoteKind::GenericCapOrOverhang
        } else {
            self.note_kind
        };
        format_terminal_boundary_note_from_kind(
            kind,
            usize::from(eval_s),
            usize::from(eval_e),
            usize::from(snapped_s),
            usize::from(snapped_e),
        )
    }

    /// Atomically updates `snapped_span` and `boundary_note`
    /// (`INV-BOUNDARY-CAP-UNIFIED-SNAP-1`) so prose and remediation bounds never diverge.
    pub fn retarget_snap_bounds(&mut self, start_1based: u16, end_1based: u16) {
        self.snapped_span = ConstructSpan1::from_raw_1based(start_1based, end_1based);
        if self.has_cap_defect() {
            self.boundary_note = self.format_active_boundary_note(start_1based, end_1based);
        }
    }

    /// Atomically shifts `eval_start_1based`, `eval_end_1based`, `snapped_span`, DSSP cut
    /// coordinates, and `boundary_note` by `offset` (`0`-based slice start) so cropped-core
    /// terminal boundary diagnostics stay coordinate-consistent in full-construct space
    /// (`INV-BOUNDARY-CAP-UNIFIED-SNAP-1`).
    pub fn rebase_by_offset(&mut self, offset: u16) {
        if offset == 0 {
            return;
        }
        if self.eval_start_1based > 0 {
            self.eval_start_1based = self.eval_start_1based.saturating_add(offset);
        }
        if self.eval_end_1based > 0 {
            self.eval_end_1based = self.eval_end_1based.saturating_add(offset);
        }
        if let Some(span) = self.snapped_span
            && let Some(shifted) = span.checked_shift(offset)
        {
            self.snapped_span = Some(shifted);
        }
        self.dssp_n_cut = self.dssp_n_cut.map(|c| c.shifted_by(offset));
        self.dssp_c_cut = self.dssp_c_cut.map(|c| c.shifted_by(offset));
        if self.has_cap_defect() {
            let eval_s = self.eval_start_1based.max(1);
            let eval_e = self.eval_end_1based.max(eval_s);
            let snapped_s = self.snapped_span.map_or(eval_s, |s| s.start_1based());
            let snapped_e = self.snapped_span.map_or(eval_e, |s| s.end_1based());
            self.boundary_note = self.format_active_boundary_note(snapped_s, snapped_e);
        }
    }

    /// Upgrades this terminal boundary cap audit with verified 3D Kabsch-Sander (1983) DSSP
    /// mid-element cut evidence (`INV-W3B-DSSP-TERMINAL-CUT-1`, `INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`),
    /// suppressing destructive 1D hydrophobic inward trims on severed single-domain termini while
    /// preserving any valid N-terminal uncleaved signal peptide snap.
    pub fn apply_dssp_3d_terminal_cuts(&mut self, evidence: DsspTerminalCutEvidence) {
        let n_cut = evidence.n_cut.filter(|c| c.is_structured());
        let c_cut = evidence.c_cut.filter(|c| c.is_structured());
        if n_cut.is_none() && c_cut.is_none() {
            return;
        }
        let full_end = evidence
            .full_seq_len
            .max(evidence.eval_end_1based)
            .max(self.eval_end_1based)
            .max(1);
        let prev_n = matches!(
            self.defect_locus,
            TerminalCapDefectLocus::NTerminus | TerminalCapDefectLocus::BothTermini
        );
        let prev_c = matches!(
            self.defect_locus,
            TerminalCapDefectLocus::CTerminus | TerminalCapDefectLocus::BothTermini
        );
        let has_uncleaved_sp = self.uncleaved_sp_end_core0.is_some();

        let (eval_s_full, snapped_s_full) = if let Some(nc) = n_cut {
            let es = evidence.eval_start_1based.clamp(1, full_end);
            let ss = if has_uncleaved_sp {
                self.snapped_span
                    .map_or(es, |s| s.start_1based().clamp(es, full_end))
            } else {
                nc.inward_loop_snap_1based
                    .map_or(es, |pos| pos.clamp(es, full_end))
            };
            (es, ss)
        } else if prev_n {
            let es = self.eval_start_1based.clamp(1, full_end);
            let ss = self
                .snapped_span
                .map_or(es, |s| s.start_1based().clamp(es, full_end));
            (es, ss)
        } else {
            (1, 1)
        };

        let (eval_e_full, snapped_e_full) = if let Some(cc) = c_cut {
            let ee = evidence.eval_end_1based.clamp(eval_s_full, full_end);
            let se = cc
                .inward_loop_snap_1based
                .map_or(ee, |pos| pos.clamp(snapped_s_full, ee));
            (ee, se)
        } else if prev_c {
            let ee = self.eval_end_1based.clamp(eval_s_full, full_end);
            let se = self
                .snapped_span
                .map_or(ee, |s| s.end_1based().clamp(snapped_s_full, ee));
            (ee, se)
        } else {
            (full_end, full_end)
        };

        let n_def = prev_n || n_cut.is_some();
        let c_def = prev_c || c_cut.is_some();
        self.cuts_structured_element = true;
        self.defect_locus = match (n_def, c_def) {
            (true, true) => TerminalCapDefectLocus::BothTermini,
            (true, false) => TerminalCapDefectLocus::NTerminus,
            (false, true) => TerminalCapDefectLocus::CTerminus,
            (false, false) => TerminalCapDefectLocus::None,
        };
        self.dssp_n_cut = n_cut;
        self.dssp_c_cut = c_cut;
        self.note_kind = TerminalCapNoteKind::Dssp3dSeveredElement;
        self.eval_start_1based = eval_s_full;
        self.eval_end_1based = eval_e_full;
        self.retarget_snap_bounds(snapped_s_full, snapped_e_full);
    }

    /// Returns `true` when `snapped_span` forms a valid, non-noop trim relative to
    /// the evaluated bounds (`fallback_eval_start..=fallback_eval_end`).
    #[inline]
    #[must_use]
    pub fn has_actionable_snap(&self, fallback_eval_start: u16, fallback_eval_end: u16) -> bool {
        let Some(snapped) = self.snapped_span.filter(|_| self.has_cap_defect()) else {
            return false;
        };
        let eval_s = if self.eval_start_1based > 0 {
            self.eval_start_1based
        } else {
            fallback_eval_start.max(1)
        };
        let eval_e = if self.eval_end_1based > 0 {
            self.eval_end_1based
        } else {
            fallback_eval_end.max(eval_s)
        };
        snapped.start_1based() != eval_s || snapped.end_1based() != eval_e
    }

    /// Returns the valid closed 1-based offending span (`ConstructSpan1`,
    /// `INV-DIAG-OFFENDING-SPAN-1`) for `TERMINAL_BOUNDARY_CAP` diagnostics.
    #[inline]
    #[must_use]
    pub fn offending_span(
        &self,
        fallback_eval_start: u16,
        fallback_eval_end: u16,
    ) -> Option<ConstructSpan1> {
        if !self.has_cap_defect() {
            return None;
        }
        let eval_s = if self.eval_start_1based > 0 {
            self.eval_start_1based
        } else {
            fallback_eval_start.max(1)
        };
        let eval_e = if self.eval_end_1based > 0 {
            self.eval_end_1based.max(eval_s)
        } else {
            fallback_eval_end.max(eval_s)
        };
        let snapped_s = self.snapped_span.map_or(eval_s, |s| s.start_1based());
        let snapped_e = self.snapped_span.map_or(eval_e, |s| s.end_1based());
        let locus = if self.defect_locus == TerminalCapDefectLocus::None {
            match (snapped_s > eval_s, snapped_e < eval_e) {
                (true, false) => TerminalCapDefectLocus::NTerminus,
                (false, true) => TerminalCapDefectLocus::CTerminus,
                _ => TerminalCapDefectLocus::BothTermini,
            }
        } else {
            self.defect_locus
        };
        let [s, e] = match locus {
            TerminalCapDefectLocus::BothTermini | TerminalCapDefectLocus::None => [eval_s, eval_e],
            TerminalCapDefectLocus::NTerminus => {
                if snapped_s > eval_s {
                    [eval_s, (snapped_s - 1).min(eval_e)]
                } else {
                    [eval_s, eval_s.saturating_add(1).min(eval_e)]
                }
            }
            TerminalCapDefectLocus::CTerminus => {
                if snapped_e < eval_e {
                    [(snapped_e + 1).max(eval_s), eval_e]
                } else {
                    [eval_e.saturating_sub(1).max(eval_s), eval_e]
                }
            }
        };
        ConstructSpan1::from_raw_1based(s, e)
    }
}

#[inline]
const fn is_bulky_hydrophobic(r: Residue) -> bool {
    matches!(
        r,
        Residue::L | Residue::I | Residue::V | Residue::F | Residue::W | Residue::Y | Residue::M
    )
}

/// Canonical Chou & Fasman (1978, *Adv. Enzymol.* 47:45–148) / Pace & Scholtz (1998, *Biophys. J.*
/// 75:422–427) $\alpha$-helix formers ($P_\alpha \ge 1.06$ plus Pace–Scholtz top-3 helix former `R`),
/// excluding helix breakers and turn/loop residues (`{P, G, N, S, D, H, C, T, Y}`).
#[inline]
const fn is_chou_fasman_alpha_helix_former(r: Residue) -> bool {
    matches!(
        r,
        Residue::A
            | Residue::E
            | Residue::L
            | Residue::M
            | Residue::Q
            | Residue::K
            | Residue::R
            | Residue::I
            | Residue::V
            | Residue::F
            | Residue::W
    )
}

/// Chou & Fasman (1978, Table I) $\beta$-sheet propensity (`× 100` integer hundredths) for
/// $\beta$-sheet-compatible residues (`{V, I, Y, F, W, L, T, Q, M}` plus indifferent `A` at `83`);
/// returns `None` for $\beta$-breakers (`{P, G, D, E, K, R, N, S, H}`), free-thiol `C`, and
/// non-canonical residues.
#[inline]
const fn chou_fasman_beta_propensity_x100(r: Residue) -> Option<u16> {
    match r {
        Residue::V => Some(170),
        Residue::I => Some(160),
        Residue::Y => Some(147),
        Residue::F => Some(138),
        Residue::W => Some(137),
        Residue::L => Some(130),
        Residue::T => Some(119),
        Residue::Q => Some(110),
        Residue::M => Some(105),
        Residue::A => Some(83),
        _ => None,
    }
}

/// Returns `true` iff a 4-residue boundary window spans a coherent Chou–Fasman (1978) /
/// Pace–Scholtz (1998) $\alpha$-helix or $\beta$-sheet propensity run (all 4 residues in the
/// $\alpha$-helix-former set `{A, E, L, M, Q, K, R, I, V, F, W}`, OR all 4 residues non-breaking
/// $\beta$-sheet-compatible with mean Chou–Fasman $P_\beta \ge 1.10$, explicitly including
/// $\beta$-sheet former `T` while excluding loop/turn breakers `{G, P, S, N, D, H}`).
#[inline]
const fn is_structured_helix_or_sheet_window(window: [Residue; 4]) -> bool {
    let all_alpha = is_chou_fasman_alpha_helix_former(window[0])
        && is_chou_fasman_alpha_helix_former(window[1])
        && is_chou_fasman_alpha_helix_former(window[2])
        && is_chou_fasman_alpha_helix_former(window[3]);
    if all_alpha {
        return true;
    }
    match (
        chou_fasman_beta_propensity_x100(window[0]),
        chou_fasman_beta_propensity_x100(window[1]),
        chou_fasman_beta_propensity_x100(window[2]),
        chou_fasman_beta_propensity_x100(window[3]),
    ) {
        (Some(p0), Some(p1), Some(p2), Some(p3)) => (p0 + p1 + p2 + p3) >= 440,
        _ => false,
    }
}

/// Disorder-promoting polar/flexible residues eligible for C-terminal poly-Pro tail snapping
/// (Campen et al. 2008 TOP-IDP disorder-promoting set `{G, S, P, A, E, Q, K, D, N, T}` —
/// strictly excluding aromatic `Y` and $\beta$-branched hydrophobic `V`).
#[inline]
const fn is_disordered_tail_strip_residue(r: Residue) -> bool {
    matches!(
        r,
        Residue::G
            | Residue::S
            | Residue::P
            | Residue::A
            | Residue::E
            | Residue::Q
            | Residue::K
            | Residue::D
            | Residue::N
            | Residue::T
    )
}

fn format_terminal_boundary_note_from_kind(
    kind: TerminalCapNoteKind,
    eval_s_1based: usize,
    eval_e_1based: usize,
    snapped_s_1based: usize,
    snapped_e_1based: usize,
) -> Option<String> {
    let prefix = match kind {
        TerminalCapNoteKind::None => return None,
        TerminalCapNoteKind::UncleavedSpAndProline => {
            "Terminal boundaries retain an uncleaved N-terminal signal peptide leader and C-terminal proline-rich overhang"
        }
        TerminalCapNoteKind::UncleavedSp => {
            "N-terminal boundary retains an uncleaved hydrophobic signal peptide leader"
        }
        TerminalCapNoteKind::CProlineOverhang => {
            "C-terminal boundary exposes a proline-rich disordered tail overhang"
        }
        TerminalCapNoteKind::GenericCapOrOverhang => {
            "Terminal boundary exposes hydrophobic overhang or cuts secondary-structure cap"
        }
        TerminalCapNoteKind::Dssp3dSeveredElement => {
            "3D Kabsch-Sander DSSP indicates terminal boundary severs a secondary-structure element"
        }
    };
    if snapped_s_1based == eval_s_1based && snapped_e_1based == eval_e_1based {
        Some(format!(
            "{prefix} (no clean loop snap within 4 residues; inspect terminal cap manually)."
        ))
    } else {
        Some(format!(
            "{prefix}; consider snapping crop to aa {snapped_s_1based}..={snapped_e_1based}."
        ))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CapBounds {
    start: usize,
    end: usize,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NDefectKind {
    None = 0,
    CapOrStructured = 1,
    UncleavedSp = 2,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CDefectKind {
    None = 0,
    CapOrHydrophobic = 1,
    ProlineOverhang = 2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CapDefectFlags {
    n_defect: NDefectKind,
    c_defect: CDefectKind,
}

impl CapDefectFlags {
    #[inline]
    const fn has_n_defect(self) -> bool {
        !matches!(self.n_defect, NDefectKind::None)
    }

    #[inline]
    const fn has_c_defect(self) -> bool {
        !matches!(self.c_defect, CDefectKind::None)
    }

    #[inline]
    const fn defect_locus(self) -> TerminalCapDefectLocus {
        match (self.has_n_defect(), self.has_c_defect()) {
            (true, true) => TerminalCapDefectLocus::BothTermini,
            (true, false) => TerminalCapDefectLocus::NTerminus,
            (false, true) => TerminalCapDefectLocus::CTerminus,
            (false, false) => TerminalCapDefectLocus::None,
        }
    }

    #[inline]
    const fn note_kind(self) -> TerminalCapNoteKind {
        match (self.n_defect, self.c_defect) {
            (NDefectKind::UncleavedSp, CDefectKind::ProlineOverhang) => {
                TerminalCapNoteKind::UncleavedSpAndProline
            }
            (NDefectKind::UncleavedSp, _) => TerminalCapNoteKind::UncleavedSp,
            (_, CDefectKind::ProlineOverhang) => TerminalCapNoteKind::CProlineOverhang,
            (NDefectKind::CapOrStructured, _) | (_, CDefectKind::CapOrHydrophobic) => {
                TerminalCapNoteKind::GenericCapOrOverhang
            }
            (NDefectKind::None, CDefectKind::None) => TerminalCapNoteKind::None,
        }
    }
}

fn snap_terminal_cap_indices(
    residues: &[Residue],
    bounds: CapBounds,
    uncleaved_sp_end: Option<usize>,
    defects: CapDefectFlags,
) -> (usize, usize) {
    let s_idx = bounds.start;
    let e_idx = bounds.end;
    let mut snapped_s = s_idx;
    if let Some(sp_e) = uncleaved_sp_end {
        snapped_s = sp_e.min(e_idx);
    } else if defects.has_n_defect() {
        for delta in 1..=4 {
            let cand = s_idx + delta;
            if cand + MIN_MATURE_CORE_LEN <= e_idx + 1 && !is_bulky_hydrophobic(residues[cand]) {
                snapped_s = cand;
                break;
            }
        }
    }

    let mut snapped_e = e_idx;
    match defects.c_defect {
        CDefectKind::ProlineOverhang => {
            while snapped_e > snapped_s + MIN_MATURE_CORE_LEN
                && is_disordered_tail_strip_residue(residues[snapped_e])
                && e_idx.saturating_sub(snapped_e) < 16
            {
                snapped_e -= 1;
            }
        }
        CDefectKind::CapOrHydrophobic => {
            for delta in 1..=4 {
                let cand = e_idx.saturating_sub(delta);
                if cand >= snapped_s + MIN_MATURE_CORE_LEN && !is_bulky_hydrophobic(residues[cand])
                {
                    snapped_e = cand;
                    break;
                }
            }
        }
        CDefectKind::None => {}
    }
    (snapped_s, snapped_e)
}

/// Rebases a full-construct [`super::super::SignalPeptideOverride`] and [`super::PredictedSpClampPolicy`]
/// into `core_slice` coordinates (`core_s0 > 0`), disabling SP re-detection whenever an upstream
/// signal peptide has already been cleaved (`INV-W1A-SP-SNAP-BOUNDARY-3`, `INV-W1B-SP-CLAMP-1`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "core_s0 is bounded by seq_len <= u16::MAX"
)]
fn rebase_sp_override_and_clamp_for_core(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    cleavage: &CleavageMatureProfileDto,
    sp_override: super::super::SignalPeptideOverride,
    sp_clamp: super::PredictedSpClampPolicy,
    core_s0: usize,
) -> (
    super::super::SignalPeptideOverride,
    super::PredictedSpClampPolicy,
) {
    if core_s0 == 0 {
        return (sp_override, sp_clamp);
    }
    let stripped_upstream_sp = cleavage.detected_tags.iter().any(|t| {
        t.kind == super::super::TerminalTagKind::SignalPeptide
            && usize::from(t.span.end_1based()) <= core_s0
    });
    let raw_outer_sp =
        super::super::resolve_construct_sp_cleavage_end(polypeptide, sp_override).unwrap_or(0);
    let outer_sp_end =
        if super::super::detect_canonical_expression_leader_with_core(polypeptide.residues())
            .is_some()
            && raw_outer_sp > 0
            && sp_clamp != super::PredictedSpClampPolicy::Retracted
        {
            raw_outer_sp
        } else {
            sp_clamp
                .apply_to_cleavage_end(sp_override, raw_outer_sp)
                .unwrap_or(0)
        };
    let sp_already_stripped =
        stripped_upstream_sp || (outer_sp_end > 0 && usize::from(outer_sp_end) <= core_s0);
    if sp_already_stripped {
        return (
            super::super::SignalPeptideOverride::curated_flag(false),
            super::PredictedSpClampPolicy::Retracted,
        );
    }
    let rebased_clamp = sp_clamp.rebase_for_core_start(core_s0, false);
    let rebased_override = match sp_override {
        super::super::SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: Some(pos),
        } => {
            let shifted = pos.get().saturating_sub(core_s0 as u16);
            if shifted > 0 {
                super::super::SignalPeptideOverride::curated_with_end(true, shifted)
            } else {
                super::super::SignalPeptideOverride::curated_flag(false)
            }
        }
        super::super::SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: None,
        } => {
            let shifted = outer_sp_end.saturating_sub(core_s0 as u16);
            if shifted > 0 {
                super::super::SignalPeptideOverride::curated_with_end(true, shifted)
            } else {
                super::super::SignalPeptideOverride::Predicted
            }
        }
        super::super::SignalPeptideOverride::NeuralPredicted {
            cleavage_end: Some(pos),
        } => {
            let shifted = pos.get().saturating_sub(core_s0 as u16);
            if shifted > 0 {
                super::super::SignalPeptideOverride::neural_predicted(Some(shifted))
            } else {
                super::super::SignalPeptideOverride::neural_predicted(None)
            }
        }
        super::super::SignalPeptideOverride::NeuralPredicted { cleavage_end: None } => {
            super::super::SignalPeptideOverride::neural_predicted(None)
        }
        super::super::SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            ..
        }
        | super::super::SignalPeptideOverride::Predicted => sp_override,
    };
    (rebased_override, rebased_clamp)
}

/// Cohesive request bundle for [`evaluate_target_core_boundary_caps`] (`C3`), consolidating
/// cleavage profile, optional homologous biological reference, [`super::super::SignalPeptideOverride`],
/// and [`super::PredictedSpClampPolicy`].
#[derive(Copy, Clone, Debug)]
pub struct TerminalCapEvalRequest<'a> {
    pub polypeptide: crate::types::PolypeptideSlice<'a>,
    pub cleavage: &'a CleavageMatureProfileDto,
    pub reference_residues: Option<&'a [Residue]>,
    pub sp_override: super::super::SignalPeptideOverride,
    pub sp_clamp: super::PredictedSpClampPolicy,
}

impl<'a> TerminalCapEvalRequest<'a> {
    /// Default target-core boundary-cap request (`reference_residues: None`, `Predicted` SP,
    /// `Unclamped` SP clamp policy).
    #[inline]
    #[must_use]
    pub const fn new(
        polypeptide: crate::types::PolypeptideSlice<'a>,
        cleavage: &'a CleavageMatureProfileDto,
    ) -> Self {
        Self {
            polypeptide,
            cleavage,
            reference_residues: None,
            sp_override: super::super::SignalPeptideOverride::Predicted,
            sp_clamp: super::PredictedSpClampPolicy::Unclamped,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_reference(mut self, reference_residues: Option<&'a [Residue]>) -> Self {
        self.reference_residues = reference_residues;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_sp_override(
        mut self,
        sp_override: super::super::SignalPeptideOverride,
    ) -> Self {
        self.sp_override = sp_override;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_sp_clamp(mut self, sp_clamp: super::PredictedSpClampPolicy) -> Self {
        self.sp_clamp = sp_clamp;
        self
    }
}

/// Audits whether the construct's N/C-terminal boundaries (`start_1based..=end_1based`) slice into a
/// structured secondary-structure cap, retain an uncleaved N-terminal signal peptide leader, or leave a
/// terminal hydrophobic / proline-rich disordered overhang, proposing a 1-click snapped loop range.
#[must_use]
pub fn evaluate_terminal_boundary_caps(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    start_1based: u16,
    end_1based: u16,
) -> TerminalBoundaryCapAuditDto {
    evaluate_span_boundary_caps(
        polypeptide,
        start_1based,
        end_1based,
        super::super::SignalPeptideOverride::Predicted,
        super::PredictedSpClampPolicy::Unclamped,
    )
}

fn resolve_uncleaved_sp_end(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    seq_len: usize,
    s_idx: usize,
    e_idx: usize,
    sp_override: super::super::SignalPeptideOverride,
    sp_clamp: super::PredictedSpClampPolicy,
) -> Option<usize> {
    if s_idx != 0 {
        return None;
    }
    let sub = polypeptide.subslice(0..seq_len)?;
    let raw_sp = super::super::resolve_construct_sp_cleavage_end(sub, sp_override)?;
    let sp_end = if super::super::detect_canonical_expression_leader_with_core(sub.residues())
        .is_some()
        && sp_clamp != super::PredictedSpClampPolicy::Retracted
    {
        Some(usize::from(raw_sp))
    } else {
        sp_clamp
            .apply_to_cleavage_end(sp_override, raw_sp)
            .map(usize::from)
    }?;
    (sp_end > 0 && sp_end + MIN_MATURE_CORE_LEN <= e_idx + 1).then_some(sp_end)
}

#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices are bounded by u16::MAX"
)]
fn evaluate_span_boundary_caps(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    start_1based: u16,
    end_1based: u16,
    sp_override: super::super::SignalPeptideOverride,
    sp_clamp: super::PredictedSpClampPolicy,
) -> TerminalBoundaryCapAuditDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len < 12 || start_1based == 0 || end_1based == 0 || start_1based > end_1based {
        return TerminalBoundaryCapAuditDto {
            snapped_span: ConstructSpan1::from_raw_1based(start_1based, end_1based),
            ..TerminalBoundaryCapAuditDto::default()
        };
    }
    let s_idx = usize::from(start_1based.saturating_sub(1)).min(seq_len - 1);
    let e_idx = usize::from(end_1based.saturating_sub(1)).min(seq_len - 1);
    let uncleaved_sp_end =
        resolve_uncleaved_sp_end(polypeptide, seq_len, s_idx, e_idx, sp_override, sp_clamp);

    let n_hydro_overhang = uncleaved_sp_end.is_some();
    let c_hydro_overhang = false;
    let c_proline_overhang = e_idx >= 5
        && residues[e_idx.saturating_sub(5)..=e_idx]
            .iter()
            .filter(|&&r| r == Residue::P)
            .count()
            >= 4;
    let n_cuts_ss = s_idx > 0
        && s_idx + 2 < seq_len
        && is_structured_helix_or_sheet_window([
            residues[s_idx - 1],
            residues[s_idx],
            residues[s_idx + 1],
            residues[s_idx + 2],
        ]);
    let c_cuts_ss = e_idx + 1 < seq_len
        && e_idx >= 2
        && is_structured_helix_or_sheet_window([
            residues[e_idx - 2],
            residues[e_idx - 1],
            residues[e_idx],
            residues[e_idx + 1],
        ]);

    let defects = CapDefectFlags {
        n_defect: if uncleaved_sp_end.is_some() {
            NDefectKind::UncleavedSp
        } else if n_cuts_ss {
            NDefectKind::CapOrStructured
        } else {
            NDefectKind::None
        },
        c_defect: if c_proline_overhang {
            CDefectKind::ProlineOverhang
        } else if c_hydro_overhang || c_cuts_ss {
            CDefectKind::CapOrHydrophobic
        } else {
            CDefectKind::None
        },
    };
    let (snapped_s, snapped_e) = snap_terminal_cap_indices(
        residues,
        CapBounds {
            start: s_idx,
            end: e_idx,
        },
        uncleaved_sp_end,
        defects,
    );
    let defect_locus = defects.defect_locus();
    let note_kind = defects.note_kind();
    let boundary_note = format_terminal_boundary_note_from_kind(
        note_kind,
        s_idx + 1,
        e_idx + 1,
        snapped_s + 1,
        snapped_e + 1,
    );

    TerminalBoundaryCapAuditDto {
        cuts_structured_element: n_cuts_ss || c_cuts_ss,
        hydrophobic_overhang: n_hydro_overhang || c_hydro_overhang,
        disordered_proline_overhang: c_proline_overhang,
        snapped_span: ConstructSpan1::from_raw_1based(
            (snapped_s + 1) as u16,
            (snapped_e + 1) as u16,
        ),
        boundary_note,
        defect_locus,
        note_kind,
        eval_start_1based: (s_idx + 1) as u16,
        eval_end_1based: (e_idx + 1) as u16,
        uncleaved_sp_end_core0: uncleaved_sp_end.map(|sp| sp as u16),
        dssp_n_cut: None,
        dssp_c_cut: None,
    }
}

/// Evaluates N/C-terminal secondary-structure cap and hydrophobic overhang defects on the isolated
/// biological `target_core` slice when synthetic terminal tags or cleavage cassettes are present,
/// translating defective terminal coordinates back to 1-based full-construct space while preserving
/// undamaged opposite-terminus tags (`1` or `seq_len`).
/// Returns `true` iff `core_s0` marks an intact native leading secretory signal-peptide cleavage
/// junction (`TerminalTagKind::SignalPeptide` spanning `1..=core_s0`). Under `Secreted`/`Membrane`
/// intent this physiological Signal Peptidase I junction is never an actionable N-terminal
/// truncation defect (`P0-5`).
#[must_use]
pub fn is_native_secreted_sp_junction(cleavage: &CleavageMatureProfileDto, core_s0: usize) -> bool {
    core_s0 > 0
        && cleavage.detected_tags.iter().any(|t| {
            t.kind == super::super::TerminalTagKind::SignalPeptide
                && t.span.start_1based() == 1
                && usize::from(t.span.end_1based()) == core_s0
        })
}

#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are explicitly clamped to <= u16::MAX"
)]
fn evaluate_target_core_caps_core(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    cleavage: &CleavageMatureProfileDto,
    sp_override: super::super::SignalPeptideOverride,
    sp_clamp: super::PredictedSpClampPolicy,
) -> TerminalBoundaryCapAuditDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return TerminalBoundaryCapAuditDto::default();
    }
    let full_end_1based = seq_len as u16;
    if cleavage.detected_tags.is_empty() && !cleavage.has_any_protease_site() {
        return evaluate_span_boundary_caps(polypeptide, 1, full_end_1based, sp_override, sp_clamp);
    }

    let (core_s1, core_e1) = cleavage
        .target_core_span
        .map_or((1, full_end_1based), |s| (s.start_1based(), s.end_1based()));
    let core_s0 = usize::from(core_s1.saturating_sub(1)).min(seq_len);
    let core_e0 = usize::from(core_e1).min(seq_len).max(core_s0);
    let core_slice = &residues[core_s0..core_e0];
    if core_slice.len() < MIN_MATURE_CORE_LEN {
        return evaluate_span_boundary_caps(polypeptide, 1, full_end_1based, sp_override, sp_clamp);
    }

    let core_len_u16 = core_slice.len() as u16;
    let core_termini = crate::types::SequenceTermini::from_flags(
        polypeptide.termini().has_intact_n_term(),
        core_e0 == seq_len && polypeptide.termini().has_intact_c_term(),
    );
    let (core_sp_override, core_sp_clamp) = rebase_sp_override_and_clamp_for_core(
        polypeptide,
        cleavage,
        sp_override,
        sp_clamp,
        core_s0,
    );
    let mut cap = evaluate_span_boundary_caps(
        crate::types::PolypeptideSlice::with_termini(core_slice, core_termini),
        1,
        core_len_u16,
        core_sp_override,
        core_sp_clamp,
    );
    // P0-5: Under Secreted/Membrane intent with an intact native leading SP (`1..=sp_end`),
    // the physiological Signal Peptidase I cleavage junction (`core_s0 == sp_end`, e.g., Insulin
    // mature B-chain `F25-V26`) is never an actionable N-terminal `crop_core` trim and must never
    // emit a `start > 1` crop action stripping the native SP.
    let native_sp_junction = is_native_secreted_sp_junction(cleavage, core_s0);
    if native_sp_junction {
        apply_native_secreted_sp_junction_guard(&mut cap);
    }
    let n_def = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::NTerminus | TerminalCapDefectLocus::BothTermini
    );
    let c_def = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::CTerminus | TerminalCapDefectLocus::BothTermini
    );
    let offset_u16 = core_s0 as u16;
    let cap_snapped_s = cap.snapped_span.map_or(1, |s| s.start_1based());
    let cap_snapped_e = cap.snapped_span.map_or(core_len_u16, |s| s.end_1based());
    let eval_s_full = if n_def { offset_u16 + 1 } else { 1 };
    let snapped_s_full = if n_def { offset_u16 + cap_snapped_s } else { 1 };
    let eval_e_full = if c_def {
        offset_u16 + core_len_u16
    } else {
        full_end_1based
    };
    let snapped_e_full = if c_def {
        offset_u16 + cap_snapped_e
    } else {
        full_end_1based
    };
    cap.eval_start_1based = eval_s_full;
    cap.eval_end_1based = eval_e_full;
    if cap.has_cap_defect() {
        cap.retarget_snap_bounds(snapped_s_full, snapped_e_full);
    } else {
        cap.snapped_span = ConstructSpan1::from_raw_1based(snapped_s_full, snapped_e_full);
        if native_sp_junction {
            cap.boundary_note = None;
        }
    }
    cap
}

/// Clears N-terminal uncleaved-SP/structured overhang defects on an intact native Signal Peptidase I
/// cleavage junction (`core_s0 == sp_end`, e.g., Insulin B-chain `F25-V26`), preserving any genuine
/// C-terminal defect (`P0-5`).
fn apply_native_secreted_sp_junction_guard(cap: &mut TerminalBoundaryCapAuditDto) {
    let c_def_only = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::CTerminus | TerminalCapDefectLocus::BothTermini
    );
    cap.defect_locus = if c_def_only {
        TerminalCapDefectLocus::CTerminus
    } else {
        TerminalCapDefectLocus::None
    };
    cap.hydrophobic_overhang = false;
    if c_def_only {
        let c_kind = if cap.disordered_proline_overhang
            || matches!(
                cap.note_kind,
                TerminalCapNoteKind::CProlineOverhang | TerminalCapNoteKind::UncleavedSpAndProline
            ) {
            CDefectKind::ProlineOverhang
        } else {
            CDefectKind::CapOrHydrophobic
        };
        cap.note_kind = CapDefectFlags {
            n_defect: NDefectKind::None,
            c_defect: c_kind,
        }
        .note_kind();
    } else {
        cap.cuts_structured_element = false;
        cap.disordered_proline_overhang = false;
        cap.note_kind = TerminalCapNoteKind::None;
    }
}

fn detect_reference_structured_truncation(
    core_slice: &[Residue],
    ref_seq: &[Residue],
    is_native_met1_initiator: bool,
) -> (bool, bool) {
    let proj = FrameProjection::<Construct, Canonical>::build(core_slice, ref_seq);
    let n_cuts_ref = !is_native_met1_initiator
        && proj
            .project_raw_0based(0)
            .map(crate::types::Pos0::as_usize)
            .is_some_and(|ref_n0| {
                ref_n0 > 0
                    && core_slice.len() >= 3
                    && is_structured_helix_or_sheet_window([
                        ref_seq[ref_n0 - 1],
                        core_slice[0],
                        core_slice[1],
                        core_slice[2],
                    ])
            });
    let last_c = core_slice.len() - 1;
    let c_cuts_ref = proj
        .project_raw_0based(last_c)
        .map(crate::types::Pos0::as_usize)
        .is_some_and(|ref_c0| {
            ref_c0 + 1 < ref_seq.len()
                && core_slice.len() >= 3
                && is_structured_helix_or_sheet_window([
                    core_slice[last_c - 2],
                    core_slice[last_c - 1],
                    core_slice[last_c],
                    ref_seq[ref_c0 + 1],
                ])
        });
    (n_cuts_ref, c_cuts_ref)
}

/// Evaluates N/C-terminal boundary caps for a construct's biological target core honoring
/// optional homologous biological reference context, [`SignalPeptideOverride`], and
/// [`super::PredictedSpClampPolicy`] (`[MEDIUM-1]`, `INV-SP-CURATED-HYDRATION-PARITY`,
/// `INV-W1B-SP-CLAMP-1`, `C3`).
///
/// - **Tag-Invariance Preserved**: Synthetic terminal tags/scars (`LEHHHHHH`, `ENLYFQG`) appended to
///   an uncropped biological core do **not** advance `reference_residues` beyond its true biological
///   terminus (`ref_idx == 0` or `ref_idx + 1 == ref_seq.len()`), so synthetic cloning scars never
///   trigger false-positive secondary-structure cut warnings.
/// - **Biological Mid-Element Truncation Detected**: When `target_core` genuinely truncates `reference_residues`
///   (`ref_n0 > 0` or `ref_c0 + 1 < ref_seq.len()`) inside a 4-residue structured helix/sheet run,
///   `cuts_structured_element` fires and snaps the affected terminus back into an adjacent loop residue.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are explicitly clamped to <= u16::MAX"
)]
pub fn evaluate_target_core_boundary_caps(
    req: &TerminalCapEvalRequest<'_>,
) -> TerminalBoundaryCapAuditDto {
    let polypeptide = req.polypeptide;
    let cleavage = req.cleavage;
    let mut cap =
        evaluate_target_core_caps_core(polypeptide, cleavage, req.sp_override, req.sp_clamp);
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    let Some(ref_seq) = req
        .reference_residues
        .filter(|r| r.len() >= MIN_MATURE_CORE_LEN)
    else {
        return cap;
    };
    if seq_len < MIN_MATURE_CORE_LEN {
        return cap;
    }

    let has_tags = !cleavage.detected_tags.is_empty() || cleavage.has_any_protease_site();
    let (core_s0, core_e0) = if has_tags {
        let (cs1, ce1) = cleavage
            .target_core_span
            .map_or((1, seq_len as u16), |s| (s.start_1based(), s.end_1based()));
        let s0 = usize::from(cs1.saturating_sub(1)).min(seq_len);
        let e0 = usize::from(ce1).min(seq_len).max(s0);
        (s0, e0)
    } else {
        (0, seq_len)
    };
    let core_slice = &residues[core_s0..core_e0];
    if core_slice.len() < MIN_MATURE_CORE_LEN {
        return cap;
    }

    let is_native_met1_initiator = core_s0 == 0
        && polypeptide.termini().has_intact_n_term()
        && residues.first() == Some(&Residue::M);
    let n_exempt = is_native_met1_initiator || is_native_secreted_sp_junction(cleavage, core_s0);
    let (n_cuts_ref, c_cuts_ref) =
        detect_reference_structured_truncation(core_slice, ref_seq, n_exempt);

    if !n_cuts_ref && !c_cuts_ref {
        return cap;
    }

    let prev_n = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::NTerminus | TerminalCapDefectLocus::BothTermini
    );
    let prev_c = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::CTerminus | TerminalCapDefectLocus::BothTermini
    );
    let preserved_sp_end = cap.uncleaved_sp_end_core0.map(usize::from);
    let c_proline = cap.note_kind == TerminalCapNoteKind::CProlineOverhang
        || cap.note_kind == TerminalCapNoteKind::UncleavedSpAndProline;
    let defects = CapDefectFlags {
        n_defect: if preserved_sp_end.is_some() {
            NDefectKind::UncleavedSp
        } else if prev_n || n_cuts_ref {
            NDefectKind::CapOrStructured
        } else {
            NDefectKind::None
        },
        c_defect: if c_proline {
            CDefectKind::ProlineOverhang
        } else if prev_c || c_cuts_ref {
            CDefectKind::CapOrHydrophobic
        } else {
            CDefectKind::None
        },
    };
    apply_reference_truncation_snap(&mut cap, core_slice, core_s0, seq_len, defects);
    cap
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are explicitly clamped to <= u16::MAX"
)]
fn apply_reference_truncation_snap(
    cap: &mut TerminalBoundaryCapAuditDto,
    core_slice: &[Residue],
    core_s0: usize,
    seq_len: usize,
    defects: CapDefectFlags,
) {
    let preserved_sp_end = cap.uncleaved_sp_end_core0.map(usize::from);
    let (snapped_core_s, snapped_core_e) = snap_terminal_cap_indices(
        core_slice,
        CapBounds {
            start: 0,
            end: core_slice.len() - 1,
        },
        preserved_sp_end,
        defects,
    );

    let full_end_1based = seq_len as u16;
    let offset_u16 = core_s0 as u16;
    let core_len_u16 = core_slice.len() as u16;
    let n_def = defects.has_n_defect();
    let c_def = defects.has_c_defect();
    let eval_s_full = if n_def { offset_u16 + 1 } else { 1 };
    let snapped_s_full = if n_def {
        offset_u16 + (snapped_core_s as u16) + 1
    } else {
        1
    };
    let eval_e_full = if c_def {
        offset_u16 + core_len_u16
    } else {
        full_end_1based
    };
    let snapped_e_full = if c_def {
        offset_u16 + (snapped_core_e as u16) + 1
    } else {
        full_end_1based
    };

    cap.cuts_structured_element = true;
    cap.defect_locus = defects.defect_locus();
    if cap.note_kind == TerminalCapNoteKind::None {
        cap.note_kind = TerminalCapNoteKind::GenericCapOrOverhang;
    }
    cap.eval_start_1based = eval_s_full;
    cap.eval_end_1based = eval_e_full;
    cap.retarget_snap_bounds(snapped_s_full, snapped_e_full);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biophysics::{
        CleavageEvalOptions, ConstructCompartmentIntent, PredictedSpClampPolicy,
        SignalPeptideOverride, evaluate_cleavage_and_mature_profile_with_options,
    };
    use crate::types::PolypeptideSlice;

    use crate::test_helpers::parse_seq_lossy as parse_seq;

    #[test]
    fn retired_1d_hydrophobic_overhang_does_not_warn_on_insulin_b_or_gpx4_cropped() {
        // 1. Mature human Insulin B-chain (`FVNQH...`, N-terminal Phe1-Val2 bulky hydrophobic).
        let insulin_b = parse_seq("FVNQHLCGSHLVEALYLVCGERGFFYTPKT");
        let ins_len = u16::try_from(insulin_b.len()).expect("len");
        let ins_cap =
            evaluate_terminal_boundary_caps(PolypeptideSlice::full_length(&insulin_b), 1, ins_len);
        assert!(
            !ins_cap.hydrophobic_overhang && !ins_cap.has_cap_defect(),
            "Insulin B N-term Phe1-Val2 must not trigger retired 1D hydrophobic_overhang: {ins_cap:?}"
        );

        // 2. Human GPX4 cytosolic/cropped core (aa 26..=197, ending in native `...HYF` bulky hydrophobic).
        let gpx4_26_197 = parse_seq(concat!(
            "TMCASRDDWRCARSMHEFSAKDIDGHMVNLDKYRGFVCIVTNVASQCGKTEVNYTQLVDL",
            "HARYAECGLRILAFPCNQFGKQEPGSNEEIKEFAAGYNVKFDMFSKICVNGDDAHPLWKW",
            "MKIQPKGKGILGNAIKWNFTKFLIDKNGCVVKRYGPMEEPLVIEKDLPHYF"
        ));
        let gpx4_len = u16::try_from(gpx4_26_197.len()).expect("len");
        let gpx4_poly = PolypeptideSlice::full_length(&gpx4_26_197);
        let gpx4_clv = evaluate_cleavage_and_mature_profile_with_options(
            gpx4_poly,
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let gpx4_cap = evaluate_target_core_boundary_caps(
            &TerminalCapEvalRequest::new(gpx4_poly, &gpx4_clv)
                .with_sp_override(SignalPeptideOverride::curated_flag(false))
                .with_sp_clamp(PredictedSpClampPolicy::Retracted),
        );
        assert!(
            !gpx4_cap.hydrophobic_overhang && !gpx4_cap.has_cap_defect(),
            "GPX4 26..197 ending in ...HYF must not trigger retired 1D hydrophobic_overhang: {gpx4_cap:?}"
        );
        assert!(!gpx4_cap.has_actionable_snap(1, gpx4_len));
    }

    #[test]
    fn c_proline_overhang_uncleaved_sp_and_3d_dssp_cuts_still_fire() {
        // 1. C-terminal poly-Proline overhang (>= 4 Pro in last 6 aa) fires as disordered overhang,
        //    NOT as `cuts_structured_element`.
        let poly_p = parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGPPPPPP");
        let pp_len = u16::try_from(poly_p.len()).expect("len");
        let pp_cap =
            evaluate_terminal_boundary_caps(PolypeptideSlice::full_length(&poly_p), 1, pp_len);
        assert!(
            !pp_cap.cuts_structured_element
                && pp_cap.disordered_proline_overhang
                && pp_cap.has_cap_defect()
        );
        assert!(pp_cap.has_actionable_snap(1, pp_len));

        // 2. 3D Kabsch-Sander DSSP severed secondary-structure element still fires.
        let mut dssp_cap = TerminalBoundaryCapAuditDto::default();
        dssp_cap.apply_dssp_3d_terminal_cuts(DsspTerminalCutEvidence {
            n_cut: None,
            c_cut: Some(DsspTerminusCut {
                element: SecondaryStructure::Helix,
                construct_pos_1based: 40,
                inward_loop_snap_1based: None,
            }),
            eval_start_1based: 1,
            eval_end_1based: 40,
            full_seq_len: 40,
        });
        assert!(dssp_cap.cuts_structured_element && dssp_cap.has_cap_defect());
        assert!(
            dssp_cap
                .boundary_note
                .as_deref()
                .is_some_and(|n| n.contains("α-helix"))
        );
    }

    #[test]
    fn chou_fasman_propensity_window_and_disordered_tail_strip_exclude_aromatic_beta_residues() {
        // 1. Charged alpha-helix formers (E, Q, K, R) and beta-sheet former (T) trigger
        //    `cuts_structured_element` on interior crop cuts, while loop residues do not.
        let charged_helix = parse_seq("MGSNGSPGNSGSPGNEQKRGNSG");
        let ch_cap = evaluate_terminal_boundary_caps(
            PolypeptideSlice::full_length(&charged_helix),
            1,
            18, // slices inside `E(16)-Q(17)-K(18) | R(19)`
        );
        assert!(
            ch_cap.cuts_structured_element && ch_cap.has_cap_defect(),
            "Chou-Fasman/Pace-Scholtz charged helix EQKR cut must set cuts_structured_element"
        );

        let beta_strand = parse_seq("MGSNGSPGNSGSPGNVTIYGNSG");
        let bs_cap = evaluate_terminal_boundary_caps(
            PolypeptideSlice::full_length(&beta_strand),
            1,
            18, // slices inside `V(16)-T(17)-I(18) | Y(19)`
        );
        assert!(
            bs_cap.cuts_structured_element && bs_cap.has_cap_defect(),
            "Chou-Fasman beta-strand VTIY cut (including T) must set cuts_structured_element"
        );

        let loop_cut = parse_seq("MGSNGSPGNSGSPGNGSPNGNSG");
        let lp_cap =
            evaluate_terminal_boundary_caps(PolypeptideSlice::full_length(&loop_cut), 1, 18);
        assert!(
            !lp_cap.cuts_structured_element && !lp_cap.has_cap_defect(),
            "Loop/turn residues GSPN must not trigger cuts_structured_element"
        );

        // 2. Disordered poly-Pro tail snap strips {G,S,P,A,E,Q,K,D,N,T} and STOPS before Y and V.
        let yv_tail = parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIYVSPPPP");
        let yv_len = u16::try_from(yv_tail.len()).expect("len");
        let yv_cap =
            evaluate_terminal_boundary_caps(PolypeptideSlice::full_length(&yv_tail), 1, yv_len);
        assert!(!yv_cap.cuts_structured_element);
        assert!(yv_cap.disordered_proline_overhang);
        assert!(yv_cap.has_cap_defect());
        // `...Y(31) V(32) S(33) P(34) P(35) P(36) P(37)` -> strips `S, P, P, P, P`, stops at `V(32)`!
        let snapped = yv_cap.snapped_span.expect("snapped_span");
        assert_eq!(snapped.start_1based(), 1);
        assert_eq!(
            snapped.end_1based(),
            32,
            "Disordered tail strip must stop at V(32) and never chew into V or Y"
        );
    }

    #[test]
    fn cap_defect_flags_enum_matrix_maps_locus_and_note_kind() {
        let cases = [
            (
                NDefectKind::None,
                CDefectKind::None,
                TerminalCapDefectLocus::None,
                TerminalCapNoteKind::None,
            ),
            (
                NDefectKind::None,
                CDefectKind::ProlineOverhang,
                TerminalCapDefectLocus::CTerminus,
                TerminalCapNoteKind::CProlineOverhang,
            ),
            (
                NDefectKind::None,
                CDefectKind::CapOrHydrophobic,
                TerminalCapDefectLocus::CTerminus,
                TerminalCapNoteKind::GenericCapOrOverhang,
            ),
            (
                NDefectKind::UncleavedSp,
                CDefectKind::None,
                TerminalCapDefectLocus::NTerminus,
                TerminalCapNoteKind::UncleavedSp,
            ),
            (
                NDefectKind::UncleavedSp,
                CDefectKind::ProlineOverhang,
                TerminalCapDefectLocus::BothTermini,
                TerminalCapNoteKind::UncleavedSpAndProline,
            ),
            (
                NDefectKind::UncleavedSp,
                CDefectKind::CapOrHydrophobic,
                TerminalCapDefectLocus::BothTermini,
                TerminalCapNoteKind::UncleavedSp,
            ),
            (
                NDefectKind::CapOrStructured,
                CDefectKind::None,
                TerminalCapDefectLocus::NTerminus,
                TerminalCapNoteKind::GenericCapOrOverhang,
            ),
            (
                NDefectKind::CapOrStructured,
                CDefectKind::ProlineOverhang,
                TerminalCapDefectLocus::BothTermini,
                TerminalCapNoteKind::CProlineOverhang,
            ),
            (
                NDefectKind::CapOrStructured,
                CDefectKind::CapOrHydrophobic,
                TerminalCapDefectLocus::BothTermini,
                TerminalCapNoteKind::GenericCapOrOverhang,
            ),
        ];
        for (n_defect, c_defect, exp_locus, exp_note) in cases {
            let flags = CapDefectFlags { n_defect, c_defect };
            assert_eq!(flags.defect_locus(), exp_locus);
            assert_eq!(flags.note_kind(), exp_note);
            assert_eq!(flags.has_n_defect(), n_defect != NDefectKind::None);
            assert_eq!(flags.has_c_defect(), c_defect != CDefectKind::None);
        }
    }
}
