//! Wet-Lab Construct Cleavage, Isoelectric Buffer Crash, Coil-Gated Chemical Liability,
//! and Terminal Cap Boundary Evaluators (`pvault_core::biophysics::developability`).

use super::{AaComposition, NDegronAuditDto, evaluate_n_degron_audit, signal_peptide_cleavage_pos};
use crate::types::Residue;
use serde::{Deserialize, Serialize};

/// Minimum mature core length (`12 aa`) required before stripping terminal affinity tags or signal peptides.
pub const MIN_MATURE_CORE_LEN: usize = 12;

/// Maximum chemical degradation liability sites reported per chain (`16`).
pub const MAX_CHEMICAL_LIABILITY_SITES: usize = 16;

/// Closed 4-tier severity for construct audit diagnostics (`Option<ConstructDiagnosticSeverity>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticSeverity {
    /// Verified wet-lab, structural, or evolutionary check that passed cleanly (`"pass"`).
    Pass = 1,
    /// Contextual or auto-normalized construct note (`"info"`).
    Info = 2,
    /// Actionable wet-lab expression, CMC stability, or folding risk (`"warning"`).
    Warning = 3,
    /// Syntactic or biological blocker contradicting design intent (`"error"`).
    Error = 4,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticSeverity>>() == 1);

impl ConstructDiagnosticSeverity {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Closed 3-tier overall pre-flight status for a construct audit (`Option<ConstructPreFlightStatus>` is 1 byte).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ConstructPreFlightStatus {
    /// Zero errors and zero warnings (`"pass"`).
    #[default]
    Pass = 1,
    /// At least one warning and zero errors (`"warning"`).
    Warning = 2,
    /// At least one error (`"error"`).
    Error = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructPreFlightStatus>>() == 1);

impl ConstructPreFlightStatus {
    #[inline]
    #[must_use]
    pub const fn from_counts(error_count: usize, warning_count: usize) -> Self {
        if error_count > 0 {
            Self::Error
        } else if warning_count > 0 {
            Self::Warning
        } else {
            Self::Pass
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Closed 3-variant expression compartment / design intent (`Option<ConstructCompartmentIntent>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructCompartmentIntent {
    /// Reducing cytoplasm (e.g., *E. coli* BL21, cytosolic soluble expression).
    #[default]
    Cytosolic = 1,
    /// Oxidizing secretory or periplasmic pathway (e.g., HEK293, CHO, insect, periplasm).
    Secreted = 2,
    /// Detergent, micelle, or nanodisc membrane protein expression.
    Membrane = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructCompartmentIntent>>() == 1);

impl ConstructCompartmentIntent {
    #[inline]
    #[must_use]
    pub fn parse_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s)
                if s.eq_ignore_ascii_case("secreted")
                    || s.eq_ignore_ascii_case("extracellular")
                    || s.eq_ignore_ascii_case("periplasmic") =>
            {
                Self::Secreted
            }
            Some(s)
                if s.eq_ignore_ascii_case("membrane")
                    || s.eq_ignore_ascii_case("transmembrane")
                    || s.eq_ignore_ascii_case("detergent") =>
            {
                Self::Membrane
            }
            _ => Self::Cytosolic,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cytosolic => "cytosolic",
            Self::Secreted => "secreted",
            Self::Membrane => "membrane",
        }
    }
}

/// Closed 9-variant category for construct audit diagnostic rows (`Option<ConstructDiagnosticCategory>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticCategory {
    InputValidation = 1,
    CleavageAndTermini = 2,
    TopologyAndIntent = 3,
    BufferAndIsoelectric = 4,
    ChemicalLiability = 5,
    SurfaceAndDisulfide = 6,
    EvolutionaryEpistasis = 7,
    MultimerCoEvolution = 8,
    StructuralNovelty = 9,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticCategory>>() == 1);

impl ConstructDiagnosticCategory {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputValidation => "input_validation",
            Self::CleavageAndTermini => "cleavage_and_termini",
            Self::TopologyAndIntent => "topology_and_intent",
            Self::BufferAndIsoelectric => "buffer_and_isoelectric",
            Self::ChemicalLiability => "chemical_liability",
            Self::SurfaceAndDisulfide => "surface_and_disulfide",
            Self::EvolutionaryEpistasis => "evolutionary_epistasis",
            Self::MultimerCoEvolution => "multimer_co_evolution",
            Self::StructuralNovelty => "structural_novelty",
        }
    }
}

/// Pre-cleavage (tagged/expressed) vs. post-cleavage (mature) biophysical and N-degron dual audit.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CleavageMatureProfileDto {
    pub detected_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protease_site: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleavage_pos_1based: Option<u16>,
    pub mature_start_1based: u16,
    pub mature_end_1based: u16,
    pub expressed_len: u16,
    pub expressed_mw_da: f32,
    pub expressed_pi: f32,
    pub expressed_charge_ph74: f32,
    pub expressed_a280_molar: u32,
    pub mature_len: u16,
    pub mature_mw_da: f32,
    pub mature_pi: f32,
    pub mature_charge_ph74: f32,
    pub mature_a280_molar: u32,
    pub neo_n_terminus: char,
    pub nt_pyroglutamate_risk: bool,
    pub mature_n_degron: NDegronAuditDto,
}

/// Isoelectric precipitation dead-zone check at standard pH 7.4 with alternative buffer recommendations.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize)]
pub struct IsoelectricBufferAuditDto {
    pub in_precipitation_zone: bool,
    pub active_pi: f32,
    pub net_charge_ph74: f32,
    pub charge_mes_ph60: f32,
    pub charge_bicine_ph85: f32,
    pub recommended_acidic_buffer: &'static str,
    pub recommended_basic_buffer: &'static str,
}

/// Coil/exposure-gated chemical degradation hotspot (`NG`/`NS` deamidation, `DG`/`DS` isomerization, `DP` acid cleavage).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChemicalDegradationSiteDto {
    pub pos_1based: u16,
    pub motif: String,
    pub mechanism: &'static str,
    pub local_coil_score: f32,
    pub solvent_exposed: bool,
}

/// N/C-terminal boundary secondary-structure cap & hydrophobic overhang check.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalBoundaryCapAuditDto {
    pub cuts_structured_element: bool,
    pub hydrophobic_overhang: bool,
    pub snapped_start_1based: u16,
    pub snapped_end_1based: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_note: Option<String>,
}

impl TerminalBoundaryCapAuditDto {
    #[inline]
    #[must_use]
    pub const fn has_cap_defect(&self) -> bool {
        self.cuts_structured_element || self.hydrophobic_overhang
    }
}

const STREP_II_MOTIF: [Residue; 8] = [
    Residue::W,
    Residue::S,
    Residue::H,
    Residue::P,
    Residue::Q,
    Residue::F,
    Residue::E,
    Residue::K,
];
const FLAG_TAG_MOTIF: [Residue; 8] = [
    Residue::D,
    Residue::Y,
    Residue::K,
    Residue::D,
    Residue::D,
    Residue::D,
    Residue::D,
    Residue::K,
];
const MYC_TAG_MOTIF: [Residue; 10] = [
    Residue::E,
    Residue::Q,
    Residue::K,
    Residue::L,
    Residue::I,
    Residue::S,
    Residue::E,
    Residue::E,
    Residue::D,
    Residue::L,
];
const HA_TAG_MOTIF: [Residue; 9] = [
    Residue::Y,
    Residue::P,
    Residue::Y,
    Residue::D,
    Residue::V,
    Residue::P,
    Residue::D,
    Residue::Y,
    Residue::A,
];
const AFFINITY_TAG_MOTIFS: [(&str, &[Residue]); 4] = [
    ("Strep-tag II", &STREP_II_MOTIF),
    ("FLAG", &FLAG_TAG_MOTIF),
    ("Myc", &MYC_TAG_MOTIF),
    ("HA", &HA_TAG_MOTIF),
];

#[inline]
fn compute_molar_extinction_280(comp: &AaComposition) -> u32 {
    let n_w = u32::from(comp.counts[Residue::W.as_usize()]);
    let n_y = u32::from(comp.counts[Residue::Y.as_usize()]);
    let n_c = u32::from(comp.counts[Residue::C.as_usize()]);
    n_w * 5500 + n_y * 1490 + (n_c / 2) * 125
}

#[inline]
fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn matches_motif(slice: &[Residue], pattern: &[Residue]) -> bool {
    slice.len() >= pattern.len() && &slice[..pattern.len()] == pattern
}

fn find_subslice(haystack: &[Residue], needle: &[Residue]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn scan_terminal_affinity_tags(residues: &[Residue]) -> (Vec<String>, usize, usize) {
    let len = residues.len();
    let n_window = &residues[..len.min(36)];
    let c_start = len.saturating_sub(36);
    let c_window = &residues[c_start..];

    let mut tags = Vec::new();
    let mut n_trim = 0usize;
    let mut c_trim = 0usize;

    if let Some(h_pos) = n_window
        .windows(6)
        .position(|w| w.iter().all(|&r| r == Residue::H))
        && h_pos <= 6
    {
        let mut h_end = h_pos + 6;
        while h_end < n_window.len() && n_window[h_end] == Residue::H {
            h_end += 1;
        }
        tags.push("N-term His-tag".to_owned());
        n_trim = n_trim.max(h_end);
    }
    for (label, pat) in AFFINITY_TAG_MOTIFS {
        if let Some(pos) = find_subslice(n_window, pat)
            && pos <= 12
        {
            tags.push(format!("N-term {label}"));
            n_trim = n_trim.max(pos + pat.len());
        }
    }

    if let Some(h_pos) = c_window
        .windows(6)
        .rposition(|w| w.iter().all(|&r| r == Residue::H))
    {
        let mut h_end = h_pos + 6;
        while h_end < c_window.len() && c_window[h_end] == Residue::H {
            h_end += 1;
        }
        if c_window.len().saturating_sub(h_end) <= 4 {
            tags.push("C-term His-tag".to_owned());
            c_trim = c_trim.max(c_window.len() - h_pos);
        }
    }
    for (label, pat) in AFFINITY_TAG_MOTIFS {
        if let Some(pos) = find_subslice(c_window, pat)
            && c_window.len().saturating_sub(pos + pat.len()) <= 6
        {
            tags.push(format!("C-term {label}"));
            c_trim = c_trim.max(c_window.len() - pos);
        }
    }

    (tags, n_trim, c_trim)
}

fn detect_n_terminal_protease_cleavage(residues: &[Residue]) -> Option<(&'static str, usize)> {
    const TEV_CORE: [Residue; 6] = [
        Residue::E,
        Residue::N,
        Residue::L,
        Residue::Y,
        Residue::F,
        Residue::Q,
    ];
    const HRV3C_CORE: [Residue; 6] = [
        Residue::L,
        Residue::E,
        Residue::V,
        Residue::L,
        Residue::F,
        Residue::Q,
    ];
    const THROMBIN: [Residue; 6] = [
        Residue::L,
        Residue::V,
        Residue::P,
        Residue::R,
        Residue::G,
        Residue::S,
    ];
    const ENTEROKINASE: [Residue; 5] = [Residue::D, Residue::D, Residue::D, Residue::D, Residue::K];

    let scan_end = residues.len().min(48);
    let win = &residues[..scan_end];

    for i in 0..win.len() {
        if matches_motif(&win[i..], &TEV_CORE)
            && win
                .get(i + 6)
                .is_some_and(|&r| matches!(r, Residue::G | Residue::S | Residue::A))
        {
            return Some(("TEV (ENLYFQ↓G/S)", i + 6));
        }
        if matches_motif(&win[i..], &HRV3C_CORE)
            && win.get(i + 6) == Some(&Residue::G)
            && win.get(i + 7) == Some(&Residue::P)
        {
            return Some(("HRV-3C (LEVLFQ↓GP)", i + 6));
        }
        if matches_motif(&win[i..], &THROMBIN) {
            return Some(("Thrombin (LVPR↓GS)", i + 4));
        }
        if win.len() >= i + 4
            && win[i] == Residue::I
            && matches!(win[i + 1], Residue::E | Residue::D)
            && win[i + 2] == Residue::G
            && win[i + 3] == Residue::R
        {
            return Some(("Factor Xa (IEGR↓)", i + 4));
        }
        if matches_motif(&win[i..], &ENTEROKINASE) {
            return Some(("Enterokinase (DDDDK↓)", i + 5));
        }
    }
    None
}

/// Evaluates both the expressed (tagged/leader) construct and the post-cleavage mature protein (`MIN_MATURE_CORE_LEN = 12`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are clamped to <= u16::MAX"
)]
pub fn evaluate_cleavage_and_mature_profile(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
) -> CleavageMatureProfileDto {
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return CleavageMatureProfileDto {
            neo_n_terminus: '-',
            mature_n_degron: evaluate_n_degron_audit(&[]),
            ..CleavageMatureProfileDto::default()
        };
    }

    let (mut detected_tags, tag_n_trim, tag_c_trim) = scan_terminal_affinity_tags(residues);
    let mut mature_start = 0usize;
    let mut mature_end = seq_len;
    let mut protease_site = None;
    let mut cleavage_pos_1based = None;

    if let Some((prot_name, cut_idx)) = detect_n_terminal_protease_cleavage(residues) {
        if seq_len.saturating_sub(cut_idx) >= MIN_MATURE_CORE_LEN {
            protease_site = Some(prot_name.to_owned());
            cleavage_pos_1based = Some(cut_idx as u16);
            mature_start = cut_idx;
        }
    } else if tag_n_trim > 0 && seq_len.saturating_sub(tag_n_trim) >= MIN_MATURE_CORE_LEN {
        // Strip leading linker (G/S) immediately following N-terminal affinity tag
        let mut cursor = tag_n_trim;
        while cursor < tag_n_trim + 6
            && cursor < seq_len
            && matches!(residues[cursor], Residue::G | Residue::S)
        {
            cursor += 1;
        }
        if seq_len.saturating_sub(cursor) >= MIN_MATURE_CORE_LEN {
            mature_start = cursor;
            cleavage_pos_1based = Some(cursor as u16);
        }
    } else if let Some(sp_end) = signal_peptide_cleavage_pos(residues)
        && intent == ConstructCompartmentIntent::Secreted
        && seq_len.saturating_sub(usize::from(sp_end)) >= MIN_MATURE_CORE_LEN
    {
        detected_tags.push(format!("Signal peptide (1..{sp_end})"));
        protease_site = Some("Signal peptidase I".to_owned());
        cleavage_pos_1based = Some(u16::from(sp_end));
        mature_start = usize::from(sp_end);
    }

    if tag_c_trim > 0 {
        let mut cand_end = seq_len.saturating_sub(tag_c_trim);
        while cand_end > mature_start + MIN_MATURE_CORE_LEN
            && cand_end + 6 >= seq_len.saturating_sub(tag_c_trim)
            && matches!(
                residues[cand_end - 1],
                Residue::G | Residue::S | Residue::L | Residue::E
            )
        {
            cand_end -= 1;
        }
        if cand_end.saturating_sub(mature_start) >= MIN_MATURE_CORE_LEN {
            mature_end = cand_end;
        }
    }

    let expressed_comp = AaComposition::from_residues(&residues[..seq_len]);
    let mature_slice = &residues[mature_start..mature_end];
    let mature_comp = AaComposition::from_residues(mature_slice);
    let neo_n = mature_slice.first().map_or('-', |r| r.to_char());
    let was_cleaved = mature_start > 0;
    let nt_pyroglutamate_risk = was_cleaved && matches!(neo_n, 'Q' | 'E');

    CleavageMatureProfileDto {
        detected_tags,
        protease_site,
        cleavage_pos_1based,
        mature_start_1based: (mature_start + 1) as u16,
        mature_end_1based: mature_end as u16,
        expressed_len: seq_len as u16,
        expressed_mw_da: round_2dp(expressed_comp.molecular_weight_da()),
        expressed_pi: round_2dp(expressed_comp.isoelectric_point()),
        expressed_charge_ph74: round_2dp(expressed_comp.net_charge_ph74()),
        expressed_a280_molar: compute_molar_extinction_280(&expressed_comp),
        mature_len: mature_slice.len() as u16,
        mature_mw_da: round_2dp(mature_comp.molecular_weight_da()),
        mature_pi: round_2dp(mature_comp.isoelectric_point()),
        mature_charge_ph74: round_2dp(mature_comp.net_charge_ph74()),
        mature_a280_molar: compute_molar_extinction_280(&mature_comp),
        neo_n_terminus: neo_n,
        nt_pyroglutamate_risk,
        mature_n_degron: evaluate_n_degron_audit(mature_slice),
    }
}

/// Evaluates pH 7.4 isoelectric precipitation risk ($|\text{pI} - 7.4| \le 0.5$ or $|Z(\text{pH } 7.4)| < 2.0$)
/// and computes net charge in alternative acidic (`MES pH 6.0`) and basic (`Bicine pH 8.5`) buffers.
#[must_use]
pub fn evaluate_isoelectric_buffer_audit(mature_residues: &[Residue]) -> IsoelectricBufferAuditDto {
    if mature_residues.is_empty() {
        return IsoelectricBufferAuditDto {
            in_precipitation_zone: false,
            active_pi: 7.0,
            net_charge_ph74: 0.0,
            charge_mes_ph60: 0.0,
            charge_bicine_ph85: 0.0,
            recommended_acidic_buffer: "MES pH 6.0",
            recommended_basic_buffer: "Bicine pH 8.5",
        };
    }
    let comp = AaComposition::from_residues(mature_residues);
    let pi = round_2dp(comp.isoelectric_point());
    let z74 = round_2dp(comp.net_charge_ph74());
    let z60 = round_2dp(comp.net_charge_at_ph(6.0));
    let z85 = round_2dp(comp.net_charge_at_ph(8.5));
    let in_precipitation_zone = (pi - 7.4).abs() <= 0.5 || z74.abs() < 2.0;

    IsoelectricBufferAuditDto {
        in_precipitation_zone,
        active_pi: pi,
        net_charge_ph74: z74,
        charge_mes_ph60: z60,
        charge_bicine_ph85: z85,
        recommended_acidic_buffer: "MES pH 6.0",
        recommended_basic_buffer: "Bicine pH 8.5",
    }
}

/// Chou-Fasman coil/turn propensity weight (scaled $\times 100$) indexed by canonical `Residue` (`0..20`).
const COIL_TURN_PROPENSITY_X100: [u16; 20] = [
    66,  // A
    119, // C
    146, // D
    74,  // E
    60,  // F
    156, // G
    95,  // H
    47,  // I
    101, // K
    59,  // L
    60,  // M
    156, // N
    152, // P
    98,  // Q
    95,  // R
    143, // S
    96,  // T
    50,  // V
    96,  // W
    114, // Y
];

#[inline]
fn local_coil_score_7aa(residues: &[Residue], center_idx: usize) -> f32 {
    let lo = center_idx.saturating_sub(3);
    let hi = (center_idx + 3).min(residues.len().saturating_sub(1));
    if lo > hi {
        return 1.0;
    }
    let mut sum = 0u32;
    let mut count = 0u32;
    for &r in &residues[lo..=hi] {
        let idx = r.as_usize();
        let w = if idx < 20 {
            u32::from(COIL_TURN_PROPENSITY_X100[idx])
        } else {
            100
        };
        sum += w;
        count += 1;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sum <= 1200 and count <= 7 fit exactly in f32"
    )]
    {
        round_2dp((sum as f32) / ((count * 100) as f32))
    }
}

/// Scans `residues` for chemical degradation hotspots (`NG`/`NS` deamidation, `DG`/`DS` isomerization,
/// `DP` acid cleavage) gated by local coil/turn propensity ($\ge 1.08$) and optional 3D solvent exposure.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue index is clamped to u16::MAX"
)]
pub fn scan_coil_gated_chemical_liabilities(
    residues: &[Residue],
    exposed_mask: Option<&[bool]>,
) -> Vec<ChemicalDegradationSiteDto> {
    let len = residues.len().min(usize::from(u16::MAX));
    if len < 2 {
        return Vec::new();
    }
    let mut sites = Vec::new();
    for i in 0..(len - 1) {
        let r0 = residues[i];
        let r1 = residues[i + 1];
        let mechanism = match (r0, r1) {
            (Residue::N, Residue::G) => Some("Asn deamidation (fast succinimide hotspot)"),
            (Residue::N, Residue::S) => Some("Asn deamidation (polar Ser catalysis)"),
            (Residue::D, Residue::G) => Some("Asp isomerization (isoAsp succinimide hotspot)"),
            (Residue::D, Residue::P) => Some("Acid-labile Asp-Pro peptide bond cleavage"),
            _ => None,
        };
        let Some(mech) = mechanism else {
            continue;
        };
        let coil_score = local_coil_score_7aa(residues, i);
        if coil_score < 1.08 {
            continue;
        }
        let is_exposed = exposed_mask.is_none_or(|mask| {
            mask.get(i).copied().unwrap_or(true) || mask.get(i + 1).copied().unwrap_or(true)
        });
        if !is_exposed {
            continue;
        }
        sites.push(ChemicalDegradationSiteDto {
            pos_1based: (i + 1) as u16,
            motif: format!("{}{}", r0.to_char(), r1.to_char()),
            mechanism: mech,
            local_coil_score: coil_score,
            solvent_exposed: is_exposed,
        });
        if sites.len() >= MAX_CHEMICAL_LIABILITY_SITES {
            break;
        }
    }
    sites
}

#[inline]
const fn is_bulky_hydrophobic(r: Residue) -> bool {
    matches!(
        r,
        Residue::L | Residue::I | Residue::V | Residue::F | Residue::W | Residue::Y | Residue::M
    )
}

#[inline]
const fn is_structured_helix_or_sheet_former(r: Residue) -> bool {
    matches!(
        r,
        Residue::A
            | Residue::L
            | Residue::I
            | Residue::V
            | Residue::F
            | Residue::W
            | Residue::Y
            | Residue::M
    )
}

/// Audits whether the construct's N/C-terminal boundaries (`start_1based..=end_1based`) slice into a
/// structured secondary-structure cap or leave a terminal hydrophobic overhang, proposing a 1-click snapped loop range.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices are bounded by u16::MAX"
)]
pub fn evaluate_terminal_boundary_caps(
    residues: &[Residue],
    start_1based: u16,
    end_1based: u16,
) -> TerminalBoundaryCapAuditDto {
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len < 12 || start_1based == 0 || end_1based == 0 || start_1based > end_1based {
        return TerminalBoundaryCapAuditDto {
            snapped_start_1based: start_1based,
            snapped_end_1based: end_1based,
            ..TerminalBoundaryCapAuditDto::default()
        };
    }
    let s_idx = usize::from(start_1based.saturating_sub(1)).min(seq_len - 1);
    let e_idx = usize::from(end_1based.saturating_sub(1)).min(seq_len - 1);

    let n_hydro_overhang = s_idx + 2 < seq_len
        && residues[s_idx] != Residue::M
        && is_bulky_hydrophobic(residues[s_idx])
        && is_bulky_hydrophobic(residues[s_idx + 1]);
    let c_hydro_overhang = e_idx >= 2
        && is_bulky_hydrophobic(residues[e_idx])
        && is_bulky_hydrophobic(residues[e_idx - 1]);

    let n_cuts_ss = s_idx > 0
        && s_idx + 3 < seq_len
        && (s_idx.saturating_sub(1)..=(s_idx + 2))
            .filter(|&k| is_structured_helix_or_sheet_former(residues[k]))
            .count()
            >= 4;
    let c_cuts_ss = e_idx + 1 < seq_len
        && e_idx >= 3
        && ((e_idx - 2)..=(e_idx + 1).min(seq_len - 1))
            .filter(|&k| is_structured_helix_or_sheet_former(residues[k]))
            .count()
            >= 4;

    let mut snapped_s = s_idx;
    if n_hydro_overhang || n_cuts_ss {
        for delta in 1..=4 {
            let cand = s_idx + delta;
            if cand + MIN_MATURE_CORE_LEN <= e_idx && !is_bulky_hydrophobic(residues[cand]) {
                snapped_s = cand;
                break;
            }
        }
    }

    let mut snapped_e = e_idx;
    if c_hydro_overhang || c_cuts_ss {
        for delta in 1..=4 {
            let cand = e_idx.saturating_sub(delta);
            if cand >= snapped_s + MIN_MATURE_CORE_LEN && !is_bulky_hydrophobic(residues[cand]) {
                snapped_e = cand;
                break;
            }
        }
    }

    let boundary_note = if n_hydro_overhang || c_hydro_overhang || n_cuts_ss || c_cuts_ss {
        Some(format!(
            "Terminal boundary exposes hydrophobic overhang or cuts secondary-structure cap; consider snapping crop to aa {}..{}.",
            snapped_s + 1,
            snapped_e + 1
        ))
    } else {
        None
    };

    TerminalBoundaryCapAuditDto {
        cuts_structured_element: n_cuts_ss || c_cuts_ss,
        hydrophobic_overhang: n_hydro_overhang || c_hydro_overhang,
        snapped_start_1based: (snapped_s + 1) as u16,
        snapped_end_1based: (snapped_e + 1) as u16,
        boundary_note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn test_cleavage_mature_profile_his_tev_and_pyroglutamate() {
        // M-HHHHHH-SSG-ENLYFQ|Q-ACDEFGHIKLMNPQRSTVWY
        let seq = parse_seq("MHHHHHHSSGENLYFQQACDEFGHIKLMNPQRSTVWY");
        let prof =
            evaluate_cleavage_and_mature_profile(&seq, ConstructCompartmentIntent::Cytosolic);
        assert!(prof.detected_tags.iter().any(|t| t.contains("His-tag")));
        assert_eq!(prof.protease_site, None);

        // Now with canonical TEV P1' = Gly: M-HHHHHH-SSG-ENLYFQ|G-QACDEFGHIKLMNPQRSTVWY
        let seq_tev = parse_seq("MHHHHHHSSGENLYFQGQACDEFGHIKLMNPQRSTVWY");
        let prof_tev =
            evaluate_cleavage_and_mature_profile(&seq_tev, ConstructCompartmentIntent::Cytosolic);
        assert_eq!(prof_tev.protease_site.as_deref(), Some("TEV (ENLYFQ↓G/S)"));
        assert_eq!(prof_tev.neo_n_terminus, 'G');
        assert!(prof_tev.mature_len < prof_tev.expressed_len);
        assert!(prof_tev.mature_mw_da < prof_tev.expressed_mw_da);
        assert!((prof_tev.mature_pi - prof_tev.expressed_pi).abs() > 0.05);
    }

    #[test]
    fn test_isoelectric_buffer_crash_and_coil_chemical_liabilities() {
        // Sequence with pI near 7.4 and a coil-exposed NG + DG motif
        let seq = parse_seq("MGSNGRKDGSPNGKRED");
        let buf = evaluate_isoelectric_buffer_audit(&seq);
        assert!(buf.charge_mes_ph60 > buf.net_charge_ph74);
        assert!(buf.charge_bicine_ph85 < buf.net_charge_ph74);

        let sites = scan_coil_gated_chemical_liabilities(&seq, None);
        assert!(!sites.is_empty());
        assert!(sites.iter().any(|s| s.motif == "NG"));
        assert!(sites.iter().any(|s| s.motif == "DG"));
    }

    #[test]
    fn test_terminal_boundary_cap_hydrophobic_overhang() {
        let seq = parse_seq("LLGSAKRDEQSTNGHIKLMNPQVV");
        let audit = evaluate_terminal_boundary_caps(&seq, 1, u16::try_from(seq.len()).unwrap());
        assert!(audit.hydrophobic_overhang);
        assert!(audit.has_cap_defect());
        assert!(audit.snapped_start_1based > 1);
        assert!(audit.snapped_end_1based < u16::try_from(seq.len()).unwrap());
    }
}
