//! Wet-Lab Construct Cleavage, Isoelectric Buffer Crash, Coil-Gated Chemical Liability,
//! and Terminal Cap Boundary Evaluators (`pvault_core::biophysics::developability`).

use super::{
    AaComposition, NDegronAuditDto, evaluate_n_degron_audit, scan_terminal_engineering_cassettes,
};
use crate::types::{ConstructPos1, ConstructSpan1};
use serde::{Deserialize, Serialize};

/// Minimum mature core length (`12 aa`) required before stripping terminal affinity tags or signal peptides.
pub const MIN_MATURE_CORE_LEN: usize = 12;

/// Maximum chemical degradation liability sites reported per chain (`16`).
pub const MAX_CHEMICAL_LIABILITY_SITES: usize = 16;

/// Closed 5-tier severity for construct audit diagnostics (`Option<ConstructDiagnosticSeverity>` is 1 byte,
/// `INV-AUDIT-5TIER-SEVERITY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticSeverity {
    /// Applicable wet-lab, structural, or evolutionary check that was bypassed because its precondition was not met (`"skipped"`).
    Skipped = 1,
    /// Verified wet-lab, structural, or evolutionary check that passed cleanly (`"pass"`).
    Pass = 2,
    /// Non-blocking biophysical telemetry, buffer hygiene, template availability, or optional upgrade (`"info"`).
    Info = 3,
    /// Actionable wet-lab expression, CMC stability, or folding risk (`"warning"`).
    Warning = 4,
    /// Syntactic or biological blocker contradicting design intent (`"error"`).
    Error = 5,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticSeverity>>() == 1);

impl ConstructDiagnosticSeverity {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skipped => "skipped",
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
    pub cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_core_span: Option<ConstructSpan1>,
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

mod isoelectric_buffer;
mod liabilities_linkers;
mod terminal_caps;

pub use self::isoelectric_buffer::*;
pub use self::liabilities_linkers::*;
pub use self::terminal_caps::*;

#[inline]
fn compute_molar_extinction_280(comp: &AaComposition, intent: ConstructCompartmentIntent) -> u32 {
    if intent == ConstructCompartmentIntent::Cytosolic {
        comp.extinction_coeff_280_reduced()
    } else {
        comp.extinction_coeff_280_oxidized()
    }
}

#[inline]
pub(super) fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn format_combined_protease_site(
    n_prot: Option<&'static str>,
    c_prot: Option<&'static str>,
) -> Option<String> {
    match (n_prot, c_prot) {
        (Some(n), Some(c)) => Some(format!("{n} + C-term {c}")),
        (Some(n), None) => Some(n.to_owned()),
        (None, Some(c)) => Some(format!("C-term {c}")),
        (None, None) => None,
    }
}

/// Evaluates the expressed construct (`1..=expressed_len`), the physically produced mature
/// polypeptide (`mature_span`), and the tag-free biological target
/// insert (`target_core_span`, `MIN_MATURE_CORE_LEN = 12`).
#[must_use]
pub fn evaluate_cleavage_and_mature_profile(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
) -> CleavageMatureProfileDto {
    evaluate_cleavage_and_mature_profile_with_sp(
        polypeptide,
        intent,
        super::SignalPeptideOverride::Predicted,
    )
}

/// Evaluates [`CleavageMatureProfileDto`] honoring an explicit [`super::SignalPeptideOverride`]
/// (`INV-SP-CURATED-HYDRATION-PARITY`) with zero non-titratable cysteines masked.
#[must_use]
pub fn evaluate_cleavage_and_mature_profile_with_sp(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    sp_override: super::SignalPeptideOverride,
) -> CleavageMatureProfileDto {
    evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys(polypeptide, intent, sp_override, 0)
}

/// Evaluates [`CleavageMatureProfileDto`] honoring an explicit [`super::SignalPeptideOverride`]
/// and excluding `non_titratable_cys_masked` verified disulfide-bonded or metal-coordinated
/// cysteines strictly from Bjellqvist pI and pH 7.40 charge calculations while preserving full
/// molecular weight and $A_{280}$ extinction (`INV-PI-BINARY-CYS-MASK-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices/lengths are clamped to <= u16::MAX and bounded polypeptide net charge fits finite IEEE-754 f32"
)]
pub fn evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    sp_override: super::SignalPeptideOverride,
    non_titratable_cys_masked: u16,
) -> CleavageMatureProfileDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return CleavageMatureProfileDto {
            neo_n_terminus: '-',
            mature_n_degron: evaluate_n_degron_audit(&[]),
            ..CleavageMatureProfileDto::default()
        };
    }

    let slice = &residues[..seq_len];
    let outer_sp = polypeptide.subslice(0..seq_len).and_then(|sub| {
        let resolved = super::resolve_signal_peptide_residues(sub, sp_override);
        (resolved.cleavage_end > 0).then_some(resolved.cleavage_end)
    });
    let cassette = scan_terminal_engineering_cassettes(slice, outer_sp);
    let mut detected_tags = cassette.detected_tags;

    let secreted_sp = outer_sp.filter(|&sp| {
        matches!(
            intent,
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
        ) && seq_len.saturating_sub(usize::from(sp)) >= MIN_MATURE_CORE_LEN
    });
    if let Some(sp_end) = secreted_sp {
        detected_tags.insert(0, format!("Signal peptide (1..{sp_end})"));
    }

    let (mature_start, cleavage_pos_1based, n_prot_label) = match (cassette.n_protease, secreted_sp)
    {
        (Some(np), sp_opt) if sp_opt.is_none_or(|sp| np.scissile_cut >= usize::from(sp)) => (
            np.scissile_cut,
            Some(np.scissile_cut as u16),
            Some(np.label),
        ),
        (_, Some(sp_end)) => (
            usize::from(sp_end),
            Some(sp_end),
            Some("Signal peptidase I"),
        ),
        _ => (0usize, None, None),
    };

    let (mature_end, c_cleavage_pos_1based, c_prot_label) = if let Some(cp) = cassette.c_protease
        && cp.scissile_cut >= mature_start + MIN_MATURE_CORE_LEN
        && cp.scissile_cut < seq_len
    {
        (
            cp.scissile_cut,
            Some(cp.scissile_cut as u16),
            Some(cp.label),
        )
    } else {
        (seq_len, None, None)
    };

    let protease_site = format_combined_protease_site(n_prot_label, c_prot_label);

    let mut core_s0 = cassette.n_synthetic_end.max(mature_start);
    let mut core_e0 = cassette.c_synthetic_start.min(mature_end);
    let min_core = MIN_MATURE_CORE_LEN.min(mature_end.saturating_sub(mature_start));
    if core_e0.saturating_sub(core_s0) < min_core {
        core_s0 = mature_start;
        core_e0 = mature_end;
    }

    let expressed_comp = AaComposition::from_residues(slice);
    let (expressed_titratable, _) =
        expressed_comp.without_titratable_cys(non_titratable_cys_masked);
    let mature_slice = &slice[mature_start..mature_end];
    let mature_comp = AaComposition::from_residues(mature_slice);
    let (mature_titratable, _) = mature_comp.without_titratable_cys(non_titratable_cys_masked);
    let neo_n = mature_slice.first().map_or('-', |r| r.to_char());
    let was_n_cleaved = cleavage_pos_1based.is_some();
    let nt_pyroglutamate_risk = was_n_cleaved && matches!(neo_n, 'Q' | 'E');

    CleavageMatureProfileDto {
        detected_tags,
        protease_site,
        cleavage_pos: cleavage_pos_1based.and_then(ConstructPos1::new),
        c_cleavage_pos: c_cleavage_pos_1based.and_then(ConstructPos1::new),
        mature_span: ConstructSpan1::from_raw_1based((mature_start + 1) as u16, mature_end as u16),
        target_core_span: ConstructSpan1::from_raw_1based((core_s0 + 1) as u16, core_e0 as u16),
        expressed_len: seq_len as u16,
        expressed_mw_da: round_2dp(expressed_comp.molecular_weight_da()),
        expressed_pi: round_2dp(expressed_titratable.isoelectric_point()),
        expressed_charge_ph74: round_2dp(expressed_titratable.net_charge_at_ph_f64(7.40) as f32),
        expressed_a280_molar: compute_molar_extinction_280(&expressed_comp, intent),
        mature_len: mature_slice.len() as u16,
        mature_mw_da: round_2dp(mature_comp.molecular_weight_da()),
        mature_pi: round_2dp(mature_titratable.isoelectric_point()),
        mature_charge_ph74: round_2dp(mature_titratable.net_charge_at_ph_f64(7.40) as f32),
        mature_a280_molar: compute_molar_extinction_280(&mature_comp, intent),
        neo_n_terminus: neo_n,
        nt_pyroglutamate_risk,
        mature_n_degron: evaluate_n_degron_audit(mature_slice),
    }
}

#[cfg(test)]
mod tests;
