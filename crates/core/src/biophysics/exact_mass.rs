//! Exact IEEE-754 `f64` Neutral Monoisotopic/Average Mass, Hill Elemental Formula,
//! and LC-MS Proteoform State Deltas (`RM-136` / `E28`, `INV-EXACT-MASS-HILL-1`).
//!
//! Computes exact neutral polypeptide stoichiometry in $O(22)$ integer multiply-adds from
//! [`AaComposition`] (covering all 20 canonical amino acids plus Selenocysteine `U` and
//! Pyrrolysine `O`) with fail-closed `None` abstention on empty or ambiguous (`B/Z/J/X`)
//! sequences.
//!
//! Canonical atomic weight authorities:
//! - Monoisotopic nuclide masses: AME2020 (Wang et al., *Chinese Phys. C* 2021) / IUPAC 2021
//!   ($^{12}\text{C}$, $^{1}\text{H}$, $^{14}\text{N}$, $^{16}\text{O}$, $^{32}\text{S}$,
//!   $^{80}\text{Se}$).
//! - Standard average atomic weights: IUPAC / `ExPASy` `ProtParam` conventional weights
//!   ($\text{C} = 12.011$, $\text{H} = 1.00794$, $\text{N} = 14.0067$, $\text{O} = 15.9994$,
//!   $\text{S} = 32.06$, $\text{Se} = 78.971$), matching `RESIDUE_AVERAGE_MASS_DA` and
//!   `TERMINAL_WATER_MASS_DA` (`18.01528 Da`) with zero internal split-brain drift.
//! - Elemental formula formatting: Hill (1900) notation (`C`, `H`, then `N`, `O`, `S`, `Se`
//!   alphabetically, omitting zero counts and omitting the numeral `1`).

use super::AaComposition;
use super::n_degron::MapExcisionOutcome;
use crate::types::Residue;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// AME2020 / IUPAC 2021 exact monoisotopic atomic masses in Daltons.
pub const ATOMIC_MONO_C_DA: f64 = 12.000_000_0;
pub const ATOMIC_MONO_H_DA: f64 = 1.007_825_032_23;
pub const ATOMIC_MONO_N_DA: f64 = 14.003_074_004_43;
pub const ATOMIC_MONO_O_DA: f64 = 15.994_914_619_57;
pub const ATOMIC_MONO_S_DA: f64 = 31.972_071_174_4;
/// Most abundant Selenium isotope ($^{80}\text{Se}$, 49.61%, Unimod / `ExPASy` convention).
pub const ATOMIC_MONO_SE_DA: f64 = 79.916_521_8;

/// IUPAC / `ExPASy` `ProtParam` conventional standard average atomic weights in Daltons.
pub const ATOMIC_AVG_C_DA: f64 = 12.011;
pub const ATOMIC_AVG_H_DA: f64 = 1.007_94;
pub const ATOMIC_AVG_N_DA: f64 = 14.006_7;
pub const ATOMIC_AVG_O_DA: f64 = 15.999_4;
pub const ATOMIC_AVG_S_DA: f64 = 32.06;
pub const ATOMIC_AVG_SE_DA: f64 = 78.971;

/// Exact monoisotopic H2 mass delta (`2 * ATOMIC_MONO_H_DA = 2.01565006446 Da`) lost per oxidized
/// intra-chain disulfide bond (`2 Cys-SH -> Cys-S-S-Cys + 2H`) and restored upon bond breakage
/// (`INV-W8-3`).
pub const DISULFIDE_BOND_H2_MONO_DA: f64 = 2.0 * ATOMIC_MONO_H_DA;

/// Exact IUPAC/`ExPASy` average H2 mass delta (`2 * ATOMIC_AVG_H_DA = 2.01588 Da`) lost per
/// oxidized intra-chain disulfide bond (`INV-W8-3`).
pub const DISULFIDE_BOND_H2_AVERAGE_DA: f64 = 2.0 * ATOMIC_AVG_H_DA;

/// Dehydrated residue elemental counts `[C, H, N, O, S]` for the 20 canonical amino acids (`A..=Y`).
const CANONICAL_RESIDUE_ATOMS: [[u32; 5]; 20] = [
    [3, 5, 1, 1, 0],   // A (Ala): C3H5NO
    [3, 5, 1, 1, 1],   // C (Cys): C3H5NOS
    [4, 5, 1, 3, 0],   // D (Asp): C4H5NO3
    [5, 7, 1, 3, 0],   // E (Glu): C5H7NO3
    [9, 9, 1, 1, 0],   // F (Phe): C9H9NO
    [2, 3, 1, 1, 0],   // G (Gly): C2H3NO
    [6, 7, 3, 1, 0],   // H (His): C6H7N3O
    [6, 11, 1, 1, 0],  // I (Ile): C6H11NO
    [6, 12, 2, 1, 0],  // K (Lys): C6H12N2O
    [6, 11, 1, 1, 0],  // L (Leu): C6H11NO
    [5, 9, 1, 1, 1],   // M (Met): C5H9NOS
    [4, 6, 2, 2, 0],   // N (Asn): C4H6N2O2
    [5, 7, 1, 1, 0],   // P (Pro): C5H7NO
    [5, 8, 2, 2, 0],   // Q (Gln): C5H8N2O2
    [6, 12, 4, 1, 0],  // R (Arg): C6H12N4O
    [3, 5, 1, 2, 0],   // S (Ser): C3H5NO2
    [4, 7, 1, 2, 0],   // T (Thr): C4H7NO2
    [5, 9, 1, 1, 0],   // V (Val): C5H9NO
    [11, 10, 2, 1, 0], // W (Trp): C11H10N2O
    [9, 9, 1, 2, 0],   // Y (Tyr): C9H9NO2
];

/// Dehydrated Selenocysteine (`U`) stoichiometry: `C3H5NOSe`.
const SEC_RESIDUE_ATOMS: [u32; 6] = [3, 5, 1, 1, 0, 1];
/// Dehydrated Pyrrolysine (`O`) stoichiometry: `C12H19N3O2`.
const PYL_RESIDUE_ATOMS: [u32; 6] = [12, 19, 3, 2, 0, 0];

/// Compile-time exact IUPAC/ExPASy average residue mass (`f64`, Daltons) from `[C, H, N, O, S, Se]`
/// stoichiometry (`INV-W7-6` single source of truth).
#[inline]
#[must_use]
pub(super) const fn residue_avg_mass_f64_from_atoms(atoms: [u32; 6]) -> f64 {
    (atoms[0] as f64) * ATOMIC_AVG_C_DA
        + (atoms[1] as f64) * ATOMIC_AVG_H_DA
        + (atoms[2] as f64) * ATOMIC_AVG_N_DA
        + (atoms[3] as f64) * ATOMIC_AVG_O_DA
        + (atoms[4] as f64) * ATOMIC_AVG_S_DA
        + (atoms[5] as f64) * ATOMIC_AVG_SE_DA
}

/// Exact IUPAC/ExPASy average residue masses (`f64`, Daltons) for the 20 canonical amino acids
/// (`A..=Y`), derived directly from [`CANONICAL_RESIDUE_ATOMS`] (`INV-W7-6`).
pub(super) const CANONICAL_RESIDUE_AVERAGE_MASS_F64: [f64; 20] = {
    let mut out = [0.0_f64; 20];
    let mut i = 0usize;
    while i < 20 {
        let a = CANONICAL_RESIDUE_ATOMS[i];
        out[i] = residue_avg_mass_f64_from_atoms([a[0], a[1], a[2], a[3], a[4], 0]);
        i += 1;
    }
    out
};

/// Exact IUPAC/ExPASy average residue mass (`f64`, Daltons) for Selenocysteine (`U`, `C3H5NOSe`).
pub(super) const SELENOCYSTEINE_AVERAGE_MASS_F64: f64 =
    residue_avg_mass_f64_from_atoms(SEC_RESIDUE_ATOMS);
/// Exact IUPAC/ExPASy average residue mass (`f64`, Daltons) for Pyrrolysine (`O`, `C12H19N3O2`).
pub(super) const PYRROLYSINE_AVERAGE_MASS_F64: f64 =
    residue_avg_mass_f64_from_atoms(PYL_RESIDUE_ATOMS);
/// Exact IUPAC/ExPASy average mass (`f64`, Daltons) of terminal water (`H2O`).
pub(super) const TERMINAL_WATER_AVERAGE_MASS_F64: f64 =
    residue_avg_mass_f64_from_atoms([0, 2, 0, 1, 0, 0]);
/// Terminal water (`H2O`) stoichiometry added once per polypeptide chain.
const WATER_ATOMS: ElementalFormula = ElementalFormula {
    c: 0,
    h: 2,
    n: 0,
    o: 1,
    s: 0,
    se: 0,
};

use crate::wire::serde_skip::is_zero_u16;

/// Rounds a finite neutral mass in Daltons to `1e-4 Da` (`0.1 mDa`), normalizing `-0.0` to `+0.0`.
#[inline]
#[must_use]
pub fn round_mass_da_4dp(da: f64) -> f64 {
    let rounded = (da * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Stack-allocated (`24 B`) neutral elemental formula for an unambiguous polypeptide
/// (`C`, `H`, `N`, `O`, `S`, `Se`; `INV-EXACT-MASS-HILL-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ElementalFormula {
    pub c: u32,
    pub h: u32,
    pub n: u32,
    pub o: u32,
    pub s: u32,
    pub se: u32,
}

const _: () = assert!(core::mem::size_of::<ElementalFormula>() == 24);

impl ElementalFormula {
    /// Exact neutral elemental formula of a single water molecule ($\text{H}_2\text{O}$).
    pub const WATER: Self = WATER_ATOMS;

    /// Derives the neutral reduced elemental formula in $O(22)$ integer ops from `comp`.
    /// Returns `None` fail-closed if `comp` is empty or contains ambiguous residues (`B/Z/J/X`).
    #[must_use]
    pub fn from_composition(comp: &AaComposition) -> Option<Self> {
        if comp.non_canonical > 0 || comp.total_len() == 0 {
            return None;
        }
        let mut carbon = 0u32;
        let mut hydrogen = WATER_ATOMS.h;
        let mut nitrogen = 0u32;
        let mut oxygen = WATER_ATOMS.o;
        let mut sulfur = 0u32;
        let mut selenium = 0u32;

        for (idx, &cnt_u16) in comp.counts.iter().enumerate() {
            let cnt = u32::from(cnt_u16);
            if cnt == 0 {
                continue;
            }
            let atoms = CANONICAL_RESIDUE_ATOMS[idx];
            carbon = carbon.checked_add(cnt.checked_mul(atoms[0])?)?;
            hydrogen = hydrogen.checked_add(cnt.checked_mul(atoms[1])?)?;
            nitrogen = nitrogen.checked_add(cnt.checked_mul(atoms[2])?)?;
            oxygen = oxygen.checked_add(cnt.checked_mul(atoms[3])?)?;
            sulfur = sulfur.checked_add(cnt.checked_mul(atoms[4])?)?;
        }
        if comp.sec_count > 0 {
            let cnt = u32::from(comp.sec_count);
            carbon = carbon.checked_add(cnt.checked_mul(SEC_RESIDUE_ATOMS[0])?)?;
            hydrogen = hydrogen.checked_add(cnt.checked_mul(SEC_RESIDUE_ATOMS[1])?)?;
            nitrogen = nitrogen.checked_add(cnt.checked_mul(SEC_RESIDUE_ATOMS[2])?)?;
            oxygen = oxygen.checked_add(cnt.checked_mul(SEC_RESIDUE_ATOMS[3])?)?;
            selenium = selenium.checked_add(cnt.checked_mul(SEC_RESIDUE_ATOMS[5])?)?;
        }
        if comp.pyl_count > 0 {
            let cnt = u32::from(comp.pyl_count);
            carbon = carbon.checked_add(cnt.checked_mul(PYL_RESIDUE_ATOMS[0])?)?;
            hydrogen = hydrogen.checked_add(cnt.checked_mul(PYL_RESIDUE_ATOMS[1])?)?;
            nitrogen = nitrogen.checked_add(cnt.checked_mul(PYL_RESIDUE_ATOMS[2])?)?;
            oxygen = oxygen.checked_add(cnt.checked_mul(PYL_RESIDUE_ATOMS[3])?)?;
        }
        Some(Self {
            c: carbon,
            h: hydrogen,
            n: nitrogen,
            o: oxygen,
            s: sulfur,
            se: selenium,
        })
    }

    /// Derives the neutral reduced elemental formula directly from a residue slice.
    #[inline]
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Option<Self> {
        if residues.is_empty() {
            return None;
        }
        let comp = AaComposition::from_residues(residues);
        Self::from_composition(&comp)
    }

    /// Applies `n_ss` oxidized disulfide bonds (`-2H` each), validating `2 * n_ss <= cys_count`
    /// and failing closed on underflow (`INV-EXACT-MASS-HILL-1`).
    #[inline]
    #[must_use]
    pub fn with_disulfide_bonds(self, n_ss: u16, cys_count: u16) -> Option<Self> {
        if usize::from(n_ss).saturating_mul(2) > usize::from(cys_count) {
            return None;
        }
        let h_loss = u32::from(n_ss).checked_mul(2)?;
        Some(Self {
            h: self.h.checked_sub(h_loss)?,
            ..self
        })
    }

    /// Applies co-translational `MAP` initiator `-Met1` excision (`-C5H9NOS`).
    /// Fails closed (`None`) if the remaining formula has `c == 0` (rejecting 1-aa `"M"` -> water).
    #[inline]
    #[must_use]
    pub fn with_met1_excised(self) -> Option<Self> {
        let met = CANONICAL_RESIDUE_ATOMS[Residue::M.as_usize()];
        let c = self.c.checked_sub(met[0])?;
        if c == 0 {
            return None;
        }
        Some(Self {
            c,
            h: self.h.checked_sub(met[1])?,
            n: self.n.checked_sub(met[2])?,
            o: self.o.checked_sub(met[3])?,
            s: self.s.checked_sub(met[4])?,
            se: self.se,
        })
    }

    /// Applies N-terminal pyroglutamate cyclization (`Q => -NH3`, `E => -H2O`), returning `None`
    /// for all other residues or if `c == 0`.
    #[inline]
    #[must_use]
    pub fn with_pyroglutamate_from(self, n_term: Residue) -> Option<Self> {
        if self.c == 0 {
            return None;
        }
        match n_term {
            Residue::Q => Some(Self {
                h: self.h.checked_sub(3)?,
                n: self.n.checked_sub(1)?,
                ..self
            }),
            Residue::E => Some(Self {
                h: self.h.checked_sub(2)?,
                o: self.o.checked_sub(1)?,
                ..self
            }),
            _ => None,
        }
    }

    /// Exact neutral monoisotopic mass in IEEE-754 `f64` Daltons (AME2020 / IUPAC 2021).
    #[inline]
    #[must_use]
    pub fn monoisotopic_mass_da(self) -> f64 {
        f64::from(self.c) * ATOMIC_MONO_C_DA
            + f64::from(self.h) * ATOMIC_MONO_H_DA
            + f64::from(self.n) * ATOMIC_MONO_N_DA
            + f64::from(self.o) * ATOMIC_MONO_O_DA
            + f64::from(self.s) * ATOMIC_MONO_S_DA
            + f64::from(self.se) * ATOMIC_MONO_SE_DA
    }

    /// Exact neutral standard average mass in IEEE-754 `f64` Daltons (IUPAC / `ExPASy` `ProtParam`).
    #[inline]
    #[must_use]
    pub fn average_mass_da(self) -> f64 {
        f64::from(self.c) * ATOMIC_AVG_C_DA
            + f64::from(self.h) * ATOMIC_AVG_H_DA
            + f64::from(self.n) * ATOMIC_AVG_N_DA
            + f64::from(self.o) * ATOMIC_AVG_O_DA
            + f64::from(self.s) * ATOMIC_AVG_S_DA
            + f64::from(self.se) * ATOMIC_AVG_SE_DA
    }

    /// Formats this formula in canonical Hill (1900) notation (`C`, `H`, then `N`, `O`, `S`, `Se`),
    /// omitting zero counts and omitting the numeral `1` when count is `1`.
    #[must_use]
    pub fn to_hill_string(self) -> String {
        let mut out = String::with_capacity(32);
        for (sym, count) in [
            ("C", self.c),
            ("H", self.h),
            ("N", self.n),
            ("O", self.o),
            ("S", self.s),
            ("Se", self.se),
        ] {
            if count > 0 {
                out.push_str(sym);
                if count > 1 {
                    let _ = write!(out, "{count}");
                }
            }
        }
        out
    }

    /// Converts this formula into a wire-ready [`ExactMassSummaryDto`] (`1e-4 Da` rounded).
    #[must_use]
    pub fn to_summary_dto(self) -> ExactMassSummaryDto {
        ExactMassSummaryDto {
            monoisotopic_da: round_mass_da_4dp(self.monoisotopic_mass_da()),
            average_da: round_mass_da_4dp(self.average_mass_da()),
            formula: self.to_hill_string(),
        }
    }
}

/// Wire-ready exact neutral mass and Hill elemental formula summary (`RM-136`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExactMassSummaryDto {
    pub monoisotopic_da: f64,
    pub average_da: f64,
    pub formula: String,
}

/// Exact neutral LC-MS mass profile across expressed, mature reduced, 3D-oxidized,
/// nascent `-Met1`, and pyroglutamate proteoform states (`RM-136`, `INV-EXACT-MASS-HILL-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructExactMassProfileDto {
    pub expressed: ExactMassSummaryDto,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_reduced: Option<ExactMassSummaryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_oxidized: Option<ExactMassSummaryDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub disulfide_bonds: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub met1_excised_mono_da: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub met1_excised_avg_da: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pyroglu_mono_da: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pyroglu_avg_da: Option<f64>,
    /// Concise caveat note populated strictly when 3D structural auditing detects `>= 1`
    /// inter-chain disulfide cysteine on this chain, stating that per-chain `exact_mass` and
    /// `A280` reflect intra-chain disulfides only and exclude inter-chain covalent cross-links.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interchain_disulfide_mass_note: Option<String>,
}

/// Cohesive inputs for constructing a [`ConstructExactMassProfileDto`] (`INV-EXACT-MASS-HILL-1`).
#[derive(Copy, Clone, Debug)]
pub struct ConstructExactMassInput<'a> {
    pub expressed_residues: &'a [Residue],
    /// Post-cleavage mature slice when distinct from `expressed_residues`.
    pub mature_residues: Option<&'a [Residue]>,
    /// True iff N-terminal cleavage (protease or signal peptide) occurred, disabling co-translational
    /// `MAP` `-Met1` excision on the post-cleavage chain.
    pub has_n_cleavage: bool,
    /// Reconciled 3D-verified intra-chain disulfide pair count strictly scoped to the active mature/expressed span.
    pub active_disulfide_bonds: u16,
    /// Count of 3D-verified inter-chain disulfide cysteines detected on this chain (`0` when absent).
    pub interchain_disulfide_cysteines_count: u16,
    /// Co-translational `MAP` outcome on the nascent chain (ignored when `has_n_cleavage`).
    pub map_outcome: Option<MapExcisionOutcome>,
    /// True iff N-terminal `Q`/`E` pyroglutamate cyclization risk is active on the active polypeptide.
    pub nt_pyroglutamate_risk: bool,
}

/// Computes a [`ConstructExactMassProfileDto`] from `input`, returning `None` fail-closed if the
/// expressed sequence is empty or contains ambiguous residues (`B/Z/J/X`).
///
/// Both `met1_excised_*` and `pyroglu_*` report neutral masses relative to the active intact
/// baseline: `mature_oxidized` when `disulfide_bonds > 0` (matching intact oxidized LC-MS),
/// otherwise the reduced active mature/expressed baseline.
#[must_use]
pub fn compute_construct_exact_mass_profile(
    input: ConstructExactMassInput<'_>,
) -> Option<ConstructExactMassProfileDto> {
    let expressed_comp = AaComposition::from_residues(input.expressed_residues);
    let expressed_formula = ElementalFormula::from_composition(&expressed_comp)?;

    let (active_comp, active_formula, mature_reduced) = match input.mature_residues {
        Some(mature_res) if mature_res != input.expressed_residues && !mature_res.is_empty() => {
            let m_comp = AaComposition::from_residues(mature_res);
            let m_formula = ElementalFormula::from_composition(&m_comp)?;
            (m_comp, m_formula, Some(m_formula.to_summary_dto()))
        }
        _ => (expressed_comp, expressed_formula, None),
    };

    let active_cys = active_comp.counts[Residue::C.as_usize()];
    let disulfide_bonds = input.active_disulfide_bonds.min(active_cys / 2);
    let oxidized_formula = if disulfide_bonds > 0 {
        active_formula.with_disulfide_bonds(disulfide_bonds, active_cys)
    } else {
        None
    };
    let mature_oxidized = oxidized_formula.map(ElementalFormula::to_summary_dto);
    let intact_formula = oxidized_formula.unwrap_or(active_formula);

    let (met1_excised_mono_da, met1_excised_avg_da) = if !input.has_n_cleavage
        && active_comp.total_len() > 1
        && active_comp.n_term == Some(Residue::M)
        && matches!(
            input.map_outcome,
            Some(MapExcisionOutcome::Cleaved | MapExcisionOutcome::Partial)
        ) {
        if let Some(f) = intact_formula.with_met1_excised() {
            (
                Some(round_mass_da_4dp(f.monoisotopic_mass_da())),
                Some(round_mass_da_4dp(f.average_mass_da())),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let (pyroglu_mono_da, pyroglu_avg_da) = if input.nt_pyroglutamate_risk
        && let Some(n_term) = active_comp.n_term
        && let Some(f) = intact_formula.with_pyroglutamate_from(n_term)
    {
        (
            Some(round_mass_da_4dp(f.monoisotopic_mass_da())),
            Some(round_mass_da_4dp(f.average_mass_da())),
        )
    } else {
        (None, None)
    };

    let effective_disulfide_bonds = if mature_oxidized.is_some() {
        disulfide_bonds
    } else {
        0
    };
    let interchain_disulfide_mass_note = (input.interchain_disulfide_cysteines_count > 0).then(|| {
        let n = input.interchain_disulfide_cysteines_count;
        format!(
            "Per-chain exact_mass and A280 reflect intra-chain disulfides only and exclude {n} detected inter-chain disulfide Cys (-1.008 Da / +62.5 M^-1 cm^-1 per half-cystine in the intact covalent complex)."
        )
    });
    Some(ConstructExactMassProfileDto {
        expressed: expressed_formula.to_summary_dto(),
        mature_reduced,
        mature_oxidized,
        disulfide_bonds: effective_disulfide_bonds,
        met1_excised_mono_da,
        met1_excised_avg_da,
        pyroglu_mono_da,
        pyroglu_avg_da,
        interchain_disulfide_mass_note,
    })
}

/// Computes exact `f64` neutral monoisotopic mass delta (`cand - parent`) rounded to `1e-4 Da`,
/// normalizing `-0.0` to `+0.0`. Returns `None` if either sequence is empty or ambiguous.
#[inline]
#[must_use]
pub fn monoisotopic_mass_delta_da(cand: &[Residue], parent: &[Residue]) -> Option<f64> {
    let cand_f = ElementalFormula::from_residues(cand)?;
    let parent_f = ElementalFormula::from_residues(parent)?;
    Some(round_mass_da_4dp(
        cand_f.monoisotopic_mass_da() - parent_f.monoisotopic_mass_da(),
    ))
}

/// Reconciles 3D disulfide pair counts scoped to an optional 1-based inclusive mature span
/// `(start1, end1)` without silently truncating at the 16-entry inline `disulfide_pairs` DTO cap
/// (`INV-EXACT-MASS-HILL-1`).
#[must_use]
pub fn reconcile_active_span_disulfide_bonds(
    shown_pairs_1based: &[(u16, u16)],
    disulfide_pairs_total_count: u16,
    active_span_1based: Option<(u16, u16)>,
    expressed_cys_count: u16,
    active_cys_count: u16,
) -> u16 {
    let max_possible = active_cys_count / 2;
    if disulfide_pairs_total_count == 0 || max_possible == 0 {
        return 0;
    }
    let Some((s1, e1)) = active_span_1based else {
        return disulfide_pairs_total_count.min(max_possible);
    };
    let in_span = |pos1: u16| pos1 >= s1 && pos1 <= e1;
    let mut in_span_shown = 0u16;
    let mut cleaved_cys_used_in_shown = 0u16;
    for &(a, b) in shown_pairs_1based {
        let a_in = in_span(a);
        let b_in = in_span(b);
        if a_in && b_in {
            in_span_shown = in_span_shown.saturating_add(1);
        } else {
            if !a_in {
                cleaved_cys_used_in_shown = cleaved_cys_used_in_shown.saturating_add(1);
            }
            if !b_in {
                cleaved_cys_used_in_shown = cleaved_cys_used_in_shown.saturating_add(1);
            }
        }
    }
    let shown_len = u16::try_from(shown_pairs_1based.len()).unwrap_or(u16::MAX);
    let unshown_overflow = disulfide_pairs_total_count.saturating_sub(shown_len);
    let unaccounted_cleaved_cys = expressed_cys_count
        .saturating_sub(active_cys_count)
        .saturating_sub(cleaved_cys_used_in_shown);
    let reconciled =
        in_span_shown.saturating_add(unshown_overflow.saturating_sub(unaccounted_cleaved_cys));
    reconciled.min(max_possible)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    use crate::test_helpers::parse_seq;

    fn parse_hill_formula(s: &str) -> Option<ElementalFormula> {
        let bytes = s.as_bytes();
        let mut i = 0usize;
        let mut f = ElementalFormula::default();
        while i < bytes.len() {
            let sym_start = i;
            if !bytes[i].is_ascii_uppercase() {
                return None;
            }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            let sym = std::str::from_utf8(&bytes[sym_start..i]).ok()?;
            let num_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let count: u32 = if num_start == i {
                1
            } else {
                std::str::from_utf8(&bytes[num_start..i])
                    .ok()?
                    .parse()
                    .ok()?
            };
            match sym {
                "C" => f.c = count,
                "H" => f.h = count,
                "N" => f.n = count,
                "O" => f.o = count,
                "S" => f.s = count,
                "Se" => f.se = count,
                _ => return None,
            }
        }
        Some(f)
    }

    #[test]
    fn exact_mass_reference_proteins_match_expasy_and_stoichiometry() {
        // 1. Human Ubiquitin (P0CG48, 76 aa): C378H629N105O118S, ExPASy ProtParam avg = 8564.84 Da
        let ubiq = parse_seq(
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        );
        let uf = ElementalFormula::from_residues(&ubiq).expect("ubiq formula");
        assert_eq!(uf.to_hill_string(), "C378H629N105O118S");
        assert!((uf.average_mass_da() - 8564.84).abs() < 0.05);
        assert!(
            (uf.average_mass_da()
                - f64::from(AaComposition::from_residues(&ubiq).molecular_weight_da()))
            .abs()
                < 0.01
        );
        // Analytical monoisotopic mass: 378*12 + 629*1.00782503223 + 105*14.00307400443 + 118*15.99491461957 + 31.9720711744
        assert!((uf.monoisotopic_mass_da() - 8559.6167).abs() < 1e-3);

        // 2. BPTI (P00974 mature, 58 aa, 3 disulfides): ExPASy avg reduced = 6517.52 Da, oxidized = 6511.47 Da
        let bpti = parse_seq("RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA");
        let bf = ElementalFormula::from_residues(&bpti).expect("bpti formula");
        assert!((bf.average_mass_da() - 6517.52).abs() < 0.05);
        let bf_ox = bf.with_disulfide_bonds(3, 6).expect("3 disulfides");
        assert_eq!(bf_ox.h, bf.h - 6);
        assert!(
            ((bf.monoisotopic_mass_da() - bf_ox.monoisotopic_mass_da()) - 6.0 * ATOMIC_MONO_H_DA)
                .abs()
                < 1e-9
        );
        assert!(bf.with_disulfide_bonds(4, 6).is_none());

        // 3. GFP (P42212, 238 aa): matches ExPASy ProtParam & RESIDUE_AVERAGE_MASS_DA within < 0.01 Da
        let gfp = parse_seq(
            "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
        );
        let gf = ElementalFormula::from_residues(&gfp).expect("gfp formula");
        let gfp_mw32 = f64::from(AaComposition::from_residues(&gfp).molecular_weight_da());
        assert!(
            (gf.average_mass_da() - gfp_mw32).abs() < 0.01,
            "GFP exact avg {} vs mw_da {}",
            gf.average_mass_da(),
            gfp_mw32
        );

        // 4. Lysozyme C (P00698, 129 aa)
        let lyso = parse_seq(
            "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
        );
        let lf = ElementalFormula::from_residues(&lyso).expect("lyso formula");
        let lyso_mw32 = f64::from(AaComposition::from_residues(&lyso).molecular_weight_da());
        assert!((lf.average_mass_da() - lyso_mw32).abs() < 0.01);
    }

    #[test]
    fn exact_mass_sec_pyl_isobaric_deltas_and_fail_closed_preconditions() {
        // Free Sec (U): C3H7NO2Se; Free Pyl (O): C12H21N3O3
        let sec = ElementalFormula::from_residues(&[Residue::U]).expect("sec");
        assert_eq!(sec.to_hill_string(), "C3H7NO2Se");
        let pyl = ElementalFormula::from_residues(&[Residue::O]).expect("pyl");
        assert_eq!(pyl.to_hill_string(), "C12H21N3O3");

        // Isobaric I <-> L (0.0 Da, normalized +0.0), K <-> Q (~0.03639 Da), N <-> D (~0.98402 Da)
        let d_il = monoisotopic_mass_delta_da(&[Residue::A, Residue::I], &[Residue::A, Residue::L])
            .expect("I/L");
        assert_eq!(d_il.to_bits(), 0.0_f64.to_bits());
        let d_kq = monoisotopic_mass_delta_da(&[Residue::K], &[Residue::Q]).expect("K/Q");
        assert!((d_kq - 0.0364).abs() < 1e-4);
        let d_dn = monoisotopic_mass_delta_da(&[Residue::D], &[Residue::N]).expect("D/N");
        assert!((d_dn - 0.9840).abs() < 1e-4);

        // Empty and ambiguous B/Z/J/X abstain cleanly
        assert!(ElementalFormula::from_residues(&[]).is_none());
        for amb in [Residue::B, Residue::Z, Residue::J, Residue::X] {
            assert!(ElementalFormula::from_residues(&[Residue::M, Residue::A, amb]).is_none());
        }

        // 1-aa "M" fails closed on Met1 excision (never returns bare water C0H2O1)
        let single_m = ElementalFormula::from_residues(&[Residue::M]).expect("single M");
        assert!(single_m.with_met1_excised().is_none());

        // Pyroglutamate strictly Q (-NH3) or E (-H2O), None otherwise
        let q_pep = ElementalFormula::from_residues(&[Residue::Q, Residue::A]).expect("QA");
        let q_pyro = q_pep.with_pyroglutamate_from(Residue::Q).expect("Q pyro");
        assert!(
            ((q_pep.monoisotopic_mass_da() - q_pyro.monoisotopic_mass_da()) - 17.026_549).abs()
                < 1e-5
        );
        let e_pep = ElementalFormula::from_residues(&[Residue::E, Residue::A]).expect("EA");
        let e_pyro = e_pep.with_pyroglutamate_from(Residue::E).expect("E pyro");
        assert!(
            ((e_pep.monoisotopic_mass_da() - e_pyro.monoisotopic_mass_da()) - 18.010_565).abs()
                < 1e-5
        );
        assert!(e_pep.with_pyroglutamate_from(Residue::A).is_none());

        // Post-cleavage MAP suppression: when has_n_cleavage == true, met1_excised_* MUST be None
        let ma = parse_seq("MGSSHHHHHHSSGENLYFQSMAAKVL");
        let mature_ma = &ma[20..];
        let prof = compute_construct_exact_mass_profile(ConstructExactMassInput {
            expressed_residues: &ma,
            mature_residues: Some(mature_ma),
            has_n_cleavage: true,
            active_disulfide_bonds: 0,
            interchain_disulfide_cysteines_count: 0,
            map_outcome: Some(MapExcisionOutcome::Cleaved),
            nt_pyroglutamate_risk: false,
        })
        .expect("profile");
        assert!(prof.mature_reduced.is_some());
        assert!(prof.met1_excised_mono_da.is_none());
        assert!(prof.met1_excised_avg_da.is_none());
        assert!(prof.interchain_disulfide_mass_note.is_none());
    }

    #[test]
    fn exact_mass_pyroglu_and_met1_use_oxidized_baseline_and_emit_interchain_note() {
        // Fab-HC-like secreted mature chain: N-term Glu ('E') + 4 Cys forming 2 intra-chain SS
        // plus 1 inter-chain Cys. Previously pyroglu_avg_da came from reduced formula (+4.03 Da off).
        let fab_hc_mature = parse_seq(
            "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGTTVTDYWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHT",
        );
        let prof = compute_construct_exact_mass_profile(ConstructExactMassInput {
            expressed_residues: &fab_hc_mature,
            mature_residues: None,
            has_n_cleavage: true,
            active_disulfide_bonds: 2,
            interchain_disulfide_cysteines_count: 1,
            map_outcome: None,
            nt_pyroglutamate_risk: true,
        })
        .expect("fab hc profile");
        assert_eq!(prof.disulfide_bonds, 2);
        let ox = prof.mature_oxidized.as_ref().expect("oxidized baseline");
        let h2o_mono = ElementalFormula::WATER.monoisotopic_mass_da();
        let h2o_avg = ElementalFormula::WATER.average_mass_da();
        let pyro_mono = prof.pyroglu_mono_da.expect("pyroglu_mono_da");
        let pyro_avg = prof.pyroglu_avg_da.expect("pyroglu_avg_da");
        assert!(
            ((ox.monoisotopic_da - pyro_mono) - h2o_mono).abs() < 2e-4,
            "pyroglu_mono_da must subtract H2O from mature_oxidized: ox={} pyro={}",
            ox.monoisotopic_da,
            pyro_mono
        );
        assert!(
            ((ox.average_da - pyro_avg) - h2o_avg).abs() < 2e-4,
            "pyroglu_avg_da must subtract H2O from mature_oxidized (no +4.03 Da offset): ox={} pyro={}",
            ox.average_da,
            pyro_avg
        );
        let note = prof
            .interchain_disulfide_mass_note
            .as_deref()
            .expect("inter-chain disulfide caveat note");
        assert!(note.contains("intra-chain disulfides only"));
        assert!(note.contains("1 detected inter-chain disulfide Cys"));
        assert!(note.contains("-1.008 Da"));
        assert!(note.contains("+62.5 M^-1 cm^-1"));

        // Oxidized intact protein starting with Met1-Ala2 (e.g., mature periplasmic/refolded scFv)
        // derives met1_excised_* from oxidized formula as well.
        let met_ox = parse_seq("MAQVQLVESGGGLVQPGGSLRLSCAASGFTFSCAK");
        let prof_m1 = compute_construct_exact_mass_profile(ConstructExactMassInput {
            expressed_residues: &met_ox,
            mature_residues: None,
            has_n_cleavage: false,
            active_disulfide_bonds: 1,
            interchain_disulfide_cysteines_count: 0,
            map_outcome: Some(MapExcisionOutcome::Cleaved),
            nt_pyroglutamate_risk: false,
        })
        .expect("met_ox profile");
        let f_ox = ElementalFormula::from_residues(&met_ox)
            .expect("f")
            .with_disulfide_bonds(1, 2)
            .expect("1 ss");
        let f_ox_m1 = f_ox.with_met1_excised().expect("-Met1");
        assert_eq!(
            prof_m1.met1_excised_mono_da,
            Some(round_mass_da_4dp(f_ox_m1.monoisotopic_mass_da()))
        );
        assert_eq!(
            prof_m1.met1_excised_avg_da,
            Some(round_mass_da_4dp(f_ox_m1.average_mass_da()))
        );
        assert!(prof_m1.interchain_disulfide_mass_note.is_none());
    }

    #[test]
    fn reconcile_disulfide_bonds_preserves_counts_above_16_cap() {
        // Albumin-like 17-SS protein with 24-aa SP containing 0 Cys; DTO holds 16 shown pairs + 1 unshown
        let shown: Vec<(u16, u16)> = (0..16u16).map(|i| (25 + i * 2, 26 + i * 2)).collect();
        let count_17 = reconcile_active_span_disulfide_bonds(&shown, 17, Some((25, 609)), 35, 35);
        assert_eq!(count_17, 17);

        // RCA2-like 18-SS protein without cleavage
        let count_18 = reconcile_active_span_disulfide_bonds(&shown, 18, None, 36, 36);
        assert_eq!(count_18, 18);

        // LDLR-like 30-SS protein with 2 Cys in cleaved tag (1 shown cleaved pair + 0 unaccounted cleaved Cys)
        let mut shown_with_tag = shown.clone();
        shown_with_tag[0] = (3, 9); // both in cleaved SP (1..=24)
        let count_ldlr =
            reconcile_active_span_disulfide_bonds(&shown_with_tag, 30, Some((25, 860)), 62, 60);
        assert_eq!(count_ldlr, 29);
    }

    const UNAMBIGUOUS_AAS: [Residue; 22] = [
        Residue::A,
        Residue::C,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
        Residue::U,
        Residue::O,
    ];

    fn arb_unambiguous_seq(min_len: usize, max_len: usize) -> impl Strategy<Value = Vec<Residue>> {
        prop::collection::vec(0usize..UNAMBIGUOUS_AAS.len(), min_len..=max_len)
            .prop_map(|idxs| idxs.into_iter().map(|i| UNAMBIGUOUS_AAS[i]).collect())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// Suite 7 (`RM-136`): Stoichiometric concatenation conservation, permutation invariance,
        /// Hill formula bijection, redox/cleavage exactness, `mw_da` analytical agreement, and
        /// fail-closed ambiguity abstention across `1..=500` aa including `U` and `O`.
        #[test]
        fn prop_exact_mass_stoichiometry_conservation_and_hill_bijection(
            seq_a in arb_unambiguous_seq(1, 250),
            seq_b in arb_unambiguous_seq(1, 250),
            amb_idx in 0usize..4,
        ) {
            let fa = ElementalFormula::from_residues(&seq_a).expect("fa");
            let fb = ElementalFormula::from_residues(&seq_b).expect("fb");
            let mut ab = Vec::with_capacity(seq_a.len() + seq_b.len());
            ab.extend_from_slice(&seq_a);
            ab.extend_from_slice(&seq_b);
            let fab = ElementalFormula::from_residues(&ab).expect("fab");

            // 1. Exact stoichiometric & mass concatenation conservation: A || B = A + B - H2O
            prop_assert_eq!(fab.c, fa.c + fb.c);
            prop_assert_eq!(fab.h, fa.h + fb.h - 2);
            prop_assert_eq!(fab.n, fa.n + fb.n);
            prop_assert_eq!(fab.o, fa.o + fb.o - 1);
            prop_assert_eq!(fab.s, fa.s + fb.s);
            prop_assert_eq!(fab.se, fa.se + fb.se);
            let water_mono = ElementalFormula::WATER.monoisotopic_mass_da();
            let water_avg = ElementalFormula::WATER.average_mass_da();
            prop_assert!((fab.monoisotopic_mass_da() - (fa.monoisotopic_mass_da() + fb.monoisotopic_mass_da() - water_mono)).abs() < 1e-9);
            prop_assert!((fab.average_mass_da() - (fa.average_mass_da() + fb.average_mass_da() - water_avg)).abs() < 1e-9);

            // 2. Permutation invariance (reverse)
            let mut rev = ab.clone();
            rev.reverse();
            let frev = ElementalFormula::from_residues(&rev).expect("frev");
            prop_assert_eq!(frev, fab);
            prop_assert_eq!(frev.to_hill_string(), fab.to_hill_string());

            // 3. Hill notation round-trip bijection
            let hill = fab.to_hill_string();
            prop_assert_eq!(parse_hill_formula(&hill), Some(fab));

            // 4. Analytical composition-aware agreement with `AaComposition::molecular_weight_da`
            let comp = AaComposition::from_residues(&ab);
            let n_canon = f64::from(comp.canonical_len());
            let n_sec = f64::from(comp.sec_count());
            let n_pyl = f64::from(comp.pyl_count());
            let bound = 5e-5 * n_canon + 0.015 * n_sec + 0.004 * n_pyl + 1e-2;
            let diff = (fab.average_mass_da() - f64::from(comp.molecular_weight_da())).abs();
            prop_assert!(diff <= bound, "diff={diff} > bound={bound}");

            // 5. Disulfide oxidation validity & exact -2H*n_ss shift
            let cys_count = comp.counts[Residue::C.as_usize()];
            let max_ss = cys_count / 2;
            if max_ss > 0 {
                let ox = fab.with_disulfide_bonds(max_ss, cys_count).expect("valid ss");
                prop_assert_eq!(ox.h, fab.h - u32::from(max_ss) * 2);
                prop_assert!(((fab.monoisotopic_mass_da() - ox.monoisotopic_mass_da()) - f64::from(max_ss) * 2.0 * ATOMIC_MONO_H_DA).abs() < 1e-9);
            }
            prop_assert!(fab.with_disulfide_bonds(max_ss.saturating_add(1), cys_count).is_none());

            // 6. Ambiguity fail-closed abstention
            let amb = [Residue::B, Residue::Z, Residue::J, Residue::X][amb_idx];
            let mut with_amb = seq_a;
            with_amb.push(amb);
            prop_assert!(ElementalFormula::from_residues(&with_amb).is_none());
        }
    }
}
