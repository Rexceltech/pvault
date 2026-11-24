//! Unified 1D N-Degron & Methionine Aminopeptidase (`MAP`) Excision Evaluator (`E19`).
//!
//! Models co-translational N-terminal `Met1` excision by Methionine Aminopeptidase (`MAP`,
//! Hirel et al., *PNAS* 1989) alongside bacterial (*E. coli* `ClpS`/`ClpAP`/`Aat`, Tobias et al.,
//! *Science* 1991) and eukaryotic (`UBR1/2` `Arg/N-degron`, `ADO` $\text{O}_2$/NO Cys oxidation +
//! `ATE1` arginylation, `NTAN1`/`NTAQ1` N-terminal amidases, `NatA/B/C` `Ac/N-degron`, `GID4`
//! `Pro/N-degron` at `P1' = Pro` and `P2' = Pro`, and `CRL2^{ZYG11B/ZER1}` `Gly/N-degron`,
//! Chen et al. *Science* 2017; Masson et al. *Science* 2019; Varshavsky *PNAS* 2019 & 2024)
//! proteolytic stability tiers across both direct `Met1`-initiated expression and post-tag protease
//! cleavage (`SUMO` flush cleavage vs. `TEV` `ENLYFQ↓G/S` scar rescue; noting that `HRV-3C`
//! `LEVLFQ↓GP` leaves a `Gly-Pro` scar which is itself a eukaryotic `GID4 Pro/N-degron`).

use crate::types::Residue;
use serde::{Deserialize, Serialize};

/// Co-translational Methionine Aminopeptidase (`MAP`) excision outcome for initiator `Met1`
/// as a function of the penultimate (`P1'`) side-chain radius of gyration (Hirel et al., 1989).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MapExcisionOutcome {
    /// Penultimate side chain has small radius of gyration (`Rg <= 1.29 A`: `G, A, S, C, P`);
    /// initiator `Met1` is efficiently excised (`>= 85%`).
    #[default]
    Cleaved,
    /// Intermediate penultimate side chain (`T, V`); partial `Met1` excision (`75-80%`).
    Partial,
    /// Bulky or charged penultimate side chain (`Rg > 1.54 A`); `Met1` is retained (`<= 15%`).
    Retained,
    /// Sequence does not begin with initiator `Met1` (e.g., pre-cropped mature domain construct).
    NotMetInitiated,
}

/// Proteolytic half-life stability tier under the N-degron pathway.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NDegronStabilityTier {
    /// Stabilizing N-terminal residue ($t_{1/2} > 10\text{ h}$ in *E. coli*; $> 20\text{ h}$ in yeast/mammalian).
    #[default]
    Stabilizing,
    /// Context-dependent acetylated (`Ac/N-degron` / `NatA`/`NatC`) or `CRL2` `GASTC` N-terminus;
    /// stable when sterically shielded by a folded N-terminal helix/partner, ubiquitylated if disordered.
    ContextDependentAcOrGastc,
    /// `GID4` `Pro/N-degron` (`P1' = Pro` or `P2' = Pro` gluconeogenic/CSR target).
    Gid4ProlineDegron,
    /// Tertiary destabilizing residue (`Asn`, `Gln` via `NTAN1`/`NTAQ1` amidases; or N-terminal
    /// `Cys` via `ADO` $\text{O}_2$/NO oxidation + `ATE1` arginylation, $t_{1/2} \approx 10\text{--}60\text{ min}$).
    DestabilizingTertiary,
    /// Secondary destabilizing residue (`Asp`, `Glu` in eukaryotes; `Arg`, `Lys` in *E. coli* via `Aat`
    /// Leu/Phe-transferase; arginylated by `ATE1` in eukaryotes, $t_{1/2} \approx 3\text{--}15\text{ min}$).
    DestabilizingSecondary,
    /// Primary destabilizing residue directly bound by `ClpS` (*E. coli* `L, F, W, Y`) or eukaryotic
    /// `UBR1`/`UBR2` Type-1 basic (`R, K, H`) / Type-2 bulky hydrophobic (`L, F, W, Y, I` and unacetylated
    /// `Met-Φ`, $t_{1/2} \approx 2\text{--}5\text{ min}$).
    DestabilizingPrimary,
}

impl NDegronStabilityTier {
    /// Returns `true` if this tier represents an active primary, secondary, or tertiary N-degron.
    #[inline]
    #[must_use]
    pub const fn is_destabilizing(self) -> bool {
        matches!(
            self,
            Self::DestabilizingPrimary
                | Self::DestabilizingSecondary
                | Self::DestabilizingTertiary
                | Self::Gid4ProlineDegron
        )
    }

    /// Returns `true` iff this tier is a primary or secondary Varshavsky Arg/N-end rule degron
    /// (`DestabilizingPrimary | DestabilizingSecondary`), excluding tertiary (`N`/`Q`/`C`) and
    /// `GID4` proline (`P`) degrons.
    #[inline]
    #[must_use]
    pub const fn is_primary_or_secondary(self) -> bool {
        matches!(
            self,
            Self::DestabilizingPrimary | Self::DestabilizingSecondary
        )
    }
}

/// Specific molecular recognition branch of the N-degron pathway.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NDegronPathway {
    /// Non-degron stabilizing N-terminus.
    #[default]
    Stable,
    /// Bacterial `ClpS` adaptor + `ClpAP` AAA+ protease recognizing bulky hydrophobic `L, F, W, Y`.
    EcoliClpSPrimary,
    /// Bacterial `Aat` Leu/Phe-tRNA-protein transferase conjugating `Leu`/`Phe` onto N-terminal `R, K`.
    EcoliAatSecondary,
    /// Eukaryotic `UBR1`/`UBR2` Type-1 basic binding pocket (`R, K, H`).
    EukUbrType1Basic,
    /// Eukaryotic `UBR1`/`UBR2` Type-2 bulky hydrophobic pocket (`L, F, W, Y, I` or unacetylated `Met-Φ`).
    EukUbrType2Hydrophobic,
    /// Eukaryotic `ATE1` arginyl-tRNA-protein transferase on `D, E`.
    EukAte1Secondary,
    /// Eukaryotic `NTAN1`/`NTAQ1` N-terminal amidases converting `N, Q` to `D, E` prior to `ATE1`.
    EukNtAmidaseTertiary,
    /// Eukaryotic `ADO` ($\text{O}_2$/NO cysteamine dioxygenase) oxidizing N-terminal `C` to
    /// Cys-sulfinic acid prior to `ATE1` arginylation (Masson et al., *Science* 2019).
    EukAdoCysOxidationTertiary,
    /// Eukaryotic `NatA`/`NatB`/`NatC` `Ac/N-degron` (`Doa10`/`MARCH6` E3 ligase when N-terminus is unstructured).
    EukAcNDegron,
    /// Eukaryotic `CTL-H`/`GID4` `Pro/N-degron` E3 ligase recognizing `P1' = Pro` or `P2' = Pro`.
    EukGid4Proline,
    /// Eukaryotic `CRL2^{ZYG11B/ZER1}` `Gly/N-degron` recognizing exposed unacetylated N-terminal `Gly`.
    EukCrl2Glycine,
}

/// Host-specific N-terminal stability classification (`tier`, `pathway`, and estimated half-life).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct HostNDegronOutcomeDto {
    pub exposed_n_terminus: char,
    pub tier: NDegronStabilityTier,
    pub pathway: NDegronPathway,
    pub estimated_half_life: &'static str,
}

impl Default for HostNDegronOutcomeDto {
    #[inline]
    fn default() -> Self {
        Self {
            exposed_n_terminus: '-',
            tier: NDegronStabilityTier::default(),
            pathway: NDegronPathway::default(),
            estimated_half_life: "",
        }
    }
}

/// Complete side-by-side 1D N-Degron & `MAP` excision audit (`E19`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NDegronAuditDto {
    /// First residue of the evaluated construct (`'M'` if initiator methionine is present).
    pub first_residue: char,
    /// Second residue (`P1'` penultimate position) of the evaluated construct.
    pub penultimate_residue: char,
    /// Co-translational `MAP` cleavage probability (`0..=100%`) when `first_residue == 'M'`.
    pub map_excision_probability_pct: u8,
    /// Categorical `MAP` cleavage outcome (`Cleaved`, `Partial`, `Retained`, `NotMetInitiated`).
    pub map_outcome: MapExcisionOutcome,
    /// Predicted *E. coli* stability for direct cytoplasmic expression of the construct as given.
    pub ecoli_direct: HostNDegronOutcomeDto,
    /// Predicted eukaryotic (yeast/HEK293/insect) stability for direct expression of the construct.
    pub eukaryotic_direct: HostNDegronOutcomeDto,
    /// Predicted *E. coli* stability after flush tag cleavage (e.g., `His6-SUMO` + `Ulp1` exposing the mature N-terminus).
    pub ecoli_post_sumo_flush: HostNDegronOutcomeDto,
    /// Predicted eukaryotic stability after flush tag cleavage (`SUMO` + `Ulp1`/`SENP`).
    pub eukaryotic_post_sumo_flush: HostNDegronOutcomeDto,
    /// `true` if switching from flush cleavage (`SUMO`) or direct expression to a `TEV` protease
    /// site (`ENLYFQ↓G/S`, or a 2-aa `Gly-Ser` spacer when `P1' = Pro`) rescues a destabilizing
    /// N-terminus. Note: `HRV-3C` (`LEVLFQ↓GP`) leaves a `Gly-Pro` (`P2' = Pro`) scar which is
    /// itself a eukaryotic `GID4 Pro/N-degron` and must NOT be used for eukaryotic rescue.
    /// (Field name retained for cross-surface JSON/TS contract compatibility.)
    pub tev_3c_gly_ser_scar_rescues: bool,
    /// Actionable wet-lab construct design recommendation.
    pub recommendation: String,
}

impl NDegronAuditDto {
    /// Returns `true` iff this construct exposes a eukaryotic `GID4` `P1' = Pro` degron directly
    /// (uninitiated `'P'` or `MAP`-cleaved `Met-Pro`).
    #[inline]
    #[must_use]
    pub const fn is_p1_prime_proline_degron(&self) -> bool {
        self.eukaryotic_direct.pathway as u8 == NDegronPathway::EukGid4Proline as u8
            && (self.first_residue == 'P'
                || (self.first_residue == 'M' && self.penultimate_residue == 'P'))
    }

    /// Returns `true` iff this construct exposes a eukaryotic `GID4` `P2' = Pro` degron (i.e.,
    /// `EukGid4Proline` without `P1' = Pro`, such as `Gly-Pro` after `HRV-3C` cleavage).
    #[inline]
    #[must_use]
    pub const fn is_p2_prime_proline_degron(&self) -> bool {
        self.eukaryotic_direct.pathway as u8 == NDegronPathway::EukGid4Proline as u8
            && !self.is_p1_prime_proline_degron()
    }

    /// Formats the single-source diagnostic message for an uninitiated (`missing_met`) construct
    /// carrying a destabilizing N-terminus, guaranteeing 100% consistency with [`Self::recommendation`]
    /// (never recommending `HRV-3C`, `Met-Gly`, or a 1-aa spacer for `P1' = Pro`).
    #[must_use]
    pub fn format_uninitiated_risk_message(&self) -> String {
        let ecoli_t = self.ecoli_direct.estimated_half_life;
        let euk_t = self.eukaryotic_direct.estimated_half_life;
        let ch = self.first_residue;
        let pen = self.penultimate_residue;
        if self.is_p1_prime_proline_degron() {
            format!(
                "Uninitiated cropped insert begins with eukaryotic GID4 P1'=Pro degron '{ch}{pen}' (E. coli t1/2: {ecoli_t}, Eukaryotic t1/2: {euk_t}); avoid HRV-3C, flush Ulp1/SUMO cleavage, 1-aa scars, or Met-Gly (all leave P1'/P2'=Pro), and instead use a TEV site with a 2-aa Gly-Ser spacer (ENLYFQ|GS) or prepend Met-Ala-Ala."
            )
        } else if self.is_p2_prime_proline_degron() {
            format!(
                "Uninitiated cropped insert begins with eukaryotic GID4 P2'=Pro degron '{ch}{pen}' (E. coli t1/2: {ecoli_t}, Eukaryotic t1/2: {euk_t}); avoid HRV-3C or flush Ulp1/SUMO cleavage, and instead use a TEV protease site (ENLYFQ|G or ENLYFQ|S) to shift Pro to P3' or prepend Met-Ala."
            )
        } else {
            format!(
                "Uninitiated cropped insert begins with destabilizing residue '{ch}{pen}' (E. coli t1/2: {ecoli_t}, Eukaryotic t1/2: {euk_t}); avoid flush Ulp1/SUMO cleavage that would expose '{ch}' directly, and instead prepend Met-Ala/Met-Gly or use a TEV protease site (ENLYFQ|G or ENLYFQ|S; avoid HRV-3C in eukaryotes)."
            )
        }
    }

    /// Formats the single-source remediation for an engineered post-cleavage neo-N-terminus,
    /// requiring a 2-aa `Gly-Ser` spacer (`ENLYFQ|GS`) for `P1' = Pro`, switching off `HRV-3C`
    /// for `P2' = Pro`, and recommending a 1-aa `Gly, Ser, or Ala` spacer for `Arg/N-end` / tertiary
    /// degrons (never recommending `HRV-3C`).
    #[must_use]
    pub fn format_cleaved_neo_nterm_remediation(&self, protease_site: Option<&str>) -> String {
        let site_label = protease_site
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || "the N-terminal protease cleavage site".to_owned(),
                |p| format!("the detected {p} cleavage site"),
            );
        if self.is_p1_prime_proline_degron() {
            format!(
                "Insert a 2-aa Gly-Ser spacer (e.g., ENLYFQ|GS) immediately after {site_label} (or prepend Met-Ala-Ala) so Pro shifts to P3' and avoids eukaryotic GID4 Pro/N-degron recognition; a 1-aa G/S/A spacer still leaves P2'=Pro, and avoid HRV-3C (which leaves a Gly-Pro GID4 degron)."
            )
        } else if self.is_p2_prime_proline_degron() {
            format!(
                "Use a TEV protease site (ENLYFQ|G or ENLYFQ|S) or insert a stabilizing Gly, Ser, or Ala spacer immediately after {site_label} to shift Pro from P2' to P3' (avoid HRV-3C, whose LEVLFQ|GP cleavage leaves a Gly-Pro GID4 Pro/N-degron)."
            )
        } else {
            format!(
                "Insert a stabilizing Gly, Ser, or Ala spacer residue immediately after {site_label} (P1' position) so post-cleavage processing exposes a stabilizing neo-N-terminus instead of '{}' (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
                self.first_residue
            )
        }
    }
}

impl Default for NDegronAuditDto {
    #[inline]
    fn default() -> Self {
        Self {
            first_residue: '-',
            penultimate_residue: '-',
            map_excision_probability_pct: 0,
            map_outcome: MapExcisionOutcome::NotMetInitiated,
            ecoli_direct: HostNDegronOutcomeDto::default(),
            eukaryotic_direct: HostNDegronOutcomeDto::default(),
            ecoli_post_sumo_flush: HostNDegronOutcomeDto::default(),
            eukaryotic_post_sumo_flush: HostNDegronOutcomeDto::default(),
            tev_3c_gly_ser_scar_rescues: false,
            recommendation: String::new(),
        }
    }
}

/// Returns `(map_probability_pct, MapExcisionOutcome)` for a penultimate (`P1'`) residue
/// following initiator `Met1` based on Hirel et al. (*PNAS* 1989) empirical cleavage efficiency.
#[inline]
#[must_use]
pub const fn map_excision_for_penultimate(p1_prime: Residue) -> (u8, MapExcisionOutcome) {
    match p1_prime {
        Residue::G => (97, MapExcisionOutcome::Cleaved),
        Residue::A => (96, MapExcisionOutcome::Cleaved),
        Residue::S => (88, MapExcisionOutcome::Cleaved),
        Residue::C | Residue::P => (85, MapExcisionOutcome::Cleaved),
        Residue::T => (80, MapExcisionOutcome::Partial),
        Residue::V => (75, MapExcisionOutcome::Partial),
        Residue::D => (12, MapExcisionOutcome::Retained),
        Residue::N => (10, MapExcisionOutcome::Retained),
        Residue::L => (8, MapExcisionOutcome::Retained),
        Residue::I => (5, MapExcisionOutcome::Retained),
        Residue::M => (2, MapExcisionOutcome::Retained),
        _ => (0, MapExcisionOutcome::Retained),
    }
}

/// Evaluates *E. coli* (`ClpS`/`Aat`) stability when `exposed` is the neo-N-terminal residue
/// (e.g., after `MAP` cleavage or after flush `SUMO` protease cleavage).
#[inline]
#[must_use]
pub const fn classify_ecoli_exposed_n_terminus(exposed: Residue) -> HostNDegronOutcomeDto {
    let ch = exposed.to_char();
    match exposed {
        Residue::L | Residue::F | Residue::W | Residue::Y => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingPrimary,
            pathway: NDegronPathway::EcoliClpSPrimary,
            estimated_half_life: "~2 min",
        },
        Residue::R | Residue::K => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingSecondary,
            pathway: NDegronPathway::EcoliAatSecondary,
            estimated_half_life: "~2 min",
        },
        _ => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::Stabilizing,
            pathway: NDegronPathway::Stable,
            estimated_half_life: "> 10 h",
        },
    }
}

/// Evaluates eukaryotic (`UBR1/2`, `ATE1`, `NTAN1/NTAQ1`, `ADO`, `GID4`, `CRL2`, `NatA/C`)
/// stability when `exposed` is the mature position-1 (`P1'`) neo-N-terminal residue and
/// `mature_p2` is the optional mature position-2 (`P2'`) residue (Chen et al., *Science* 2017;
/// Masson et al., *Science* 2019; Varshavsky, *PNAS* 2024).
#[inline]
#[must_use]
pub const fn classify_eukaryotic_exposed_n_terminus_with_p2(
    exposed: Residue,
    mature_p2: Option<Residue>,
) -> HostNDegronOutcomeDto {
    let ch = exposed.to_char();
    match exposed {
        Residue::R | Residue::K | Residue::H => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingPrimary,
            pathway: NDegronPathway::EukUbrType1Basic,
            estimated_half_life: "2-10 min",
        },
        Residue::L | Residue::F | Residue::W | Residue::Y | Residue::I => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingPrimary,
            pathway: NDegronPathway::EukUbrType2Hydrophobic,
            estimated_half_life: "2-30 min",
        },
        Residue::D | Residue::E => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingSecondary,
            pathway: NDegronPathway::EukAte1Secondary,
            estimated_half_life: "3-45 min",
        },
        Residue::N | Residue::Q => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingTertiary,
            pathway: NDegronPathway::EukNtAmidaseTertiary,
            estimated_half_life: "10-60 min",
        },
        Residue::C => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::DestabilizingTertiary,
            pathway: NDegronPathway::EukAdoCysOxidationTertiary,
            estimated_half_life: "10-60 min (ADO/ATE1)",
        },
        Residue::P => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::Gid4ProlineDegron,
            pathway: NDegronPathway::EukGid4Proline,
            estimated_half_life: "15-120 min (GID4 P1'=Pro)",
        },
        _ if matches!(mature_p2, Some(Residue::P)) => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::Gid4ProlineDegron,
            pathway: NDegronPathway::EukGid4Proline,
            estimated_half_life: "15-120 min (GID4 P2'=Pro)",
        },
        Residue::G => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::ContextDependentAcOrGastc,
            pathway: NDegronPathway::EukCrl2Glycine,
            estimated_half_life: "> 20 h (CRL2-guarded)",
        },
        Residue::A | Residue::S | Residue::T | Residue::V => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::ContextDependentAcOrGastc,
            pathway: NDegronPathway::EukAcNDegron,
            estimated_half_life: "> 20 h (Ac-shielded)",
        },
        _ => HostNDegronOutcomeDto {
            exposed_n_terminus: ch,
            tier: NDegronStabilityTier::Stabilizing,
            pathway: NDegronPathway::Stable,
            estimated_half_life: "> 20 h",
        },
    }
}

/// Evaluates eukaryotic (`UBR1/2`, `ATE1`, `NTAN1/NTAQ1`, `ADO`, `GID4`, `CRL2`, `NatA/C`)
/// stability from a single exposed position-1 residue without `P2'` context.
#[inline]
#[must_use]
pub const fn classify_eukaryotic_exposed_n_terminus(exposed: Residue) -> HostNDegronOutcomeDto {
    classify_eukaryotic_exposed_n_terminus_with_p2(exposed, None)
}

fn evaluate_single_residue_n_degron(r0: Residue) -> NDegronAuditDto {
    let first_ch = r0.to_char();
    let ecoli = classify_ecoli_exposed_n_terminus(r0);
    let euk = classify_eukaryotic_exposed_n_terminus(r0);
    let (map_outcome, scar_rescues, recommendation) = if r0 == Residue::M {
        (
            MapExcisionOutcome::Retained,
            false,
            "Single-residue sequence 'M' has no P1' penultimate residue for MAP cleavage; N-terminus is stable across hosts.".to_owned(),
        )
    } else {
        let destabilizing = ecoli.tier.is_destabilizing() || euk.tier.is_destabilizing();
        let rec = if destabilizing {
            format!(
                "Single-residue N-terminus '{first_ch}' is destabilizing (E. coli: {}, Euk: {}); no P1' penultimate residue is present.",
                ecoli.estimated_half_life, euk.estimated_half_life
            )
        } else {
            format!(
                "Single-residue N-terminus '{first_ch}' is stable across hosts (E. coli: {}, Euk: {}); no P1' penultimate residue is present.",
                ecoli.estimated_half_life, euk.estimated_half_life
            )
        };
        (MapExcisionOutcome::NotMetInitiated, destabilizing, rec)
    };
    NDegronAuditDto {
        first_residue: first_ch,
        penultimate_residue: '-',
        map_excision_probability_pct: 0,
        map_outcome,
        ecoli_direct: ecoli,
        eukaryotic_direct: euk,
        ecoli_post_sumo_flush: ecoli,
        eukaryotic_post_sumo_flush: euk,
        tev_3c_gly_ser_scar_rescues: scar_rescues,
        recommendation,
    }
}

/// Evaluates the complete 1D N-Degron & `MAP` excision audit (`E19`) for `residues` in $O(1)$.
#[must_use]
pub fn evaluate_n_degron_audit(residues: &[Residue]) -> NDegronAuditDto {
    let Some(&r0) = residues.first() else {
        return NDegronAuditDto {
            first_residue: '-',
            penultimate_residue: '-',
            map_excision_probability_pct: 0,
            map_outcome: MapExcisionOutcome::NotMetInitiated,
            ecoli_direct: HostNDegronOutcomeDto::default(),
            eukaryotic_direct: HostNDegronOutcomeDto::default(),
            ecoli_post_sumo_flush: HostNDegronOutcomeDto::default(),
            eukaryotic_post_sumo_flush: HostNDegronOutcomeDto::default(),
            tev_3c_gly_ser_scar_rescues: false,
            recommendation: "Empty construct sequence.".to_owned(),
        };
    };
    let Some(&r1) = residues.get(1) else {
        return evaluate_single_residue_n_degron(r0);
    };
    let first_ch = r0.to_char();
    let second_ch = r1.to_char();

    if r0 == Residue::M {
        let mature_p2 = residues.get(2).copied();
        let (map_prob, map_outcome) = map_excision_for_penultimate(r1);
        let (ecoli_direct, euk_direct) = match map_outcome {
            MapExcisionOutcome::Cleaved | MapExcisionOutcome::Partial => (
                classify_ecoli_exposed_n_terminus(r1),
                classify_eukaryotic_exposed_n_terminus_with_p2(r1, mature_p2),
            ),
            MapExcisionOutcome::Retained | MapExcisionOutcome::NotMetInitiated => {
                // When Met1 is retained in E. coli, N-terminal Met shields P1' from ClpS.
                let ecoli_retained = HostNDegronOutcomeDto {
                    exposed_n_terminus: 'M',
                    tier: NDegronStabilityTier::Stabilizing,
                    pathway: NDegronPathway::Stable,
                    estimated_half_life: "> 10 h (Met1 retained)",
                };
                // In eukaryotes, retained Met1 followed by a bulky hydrophobic residue (Met-Phi: L, F, W, Y, I)
                // is recognized by UBR1/2 (unacetylated Met-Phi Arg/N-degron) and NatC (Ac-Met-Phi).
                let euk_retained = if matches!(
                    r1,
                    Residue::L | Residue::F | Residue::W | Residue::Y | Residue::I
                ) {
                    HostNDegronOutcomeDto {
                        exposed_n_terminus: 'M',
                        tier: NDegronStabilityTier::DestabilizingPrimary,
                        pathway: NDegronPathway::EukUbrType2Hydrophobic,
                        estimated_half_life: "5-30 min (Met-Phi)",
                    }
                } else {
                    HostNDegronOutcomeDto {
                        exposed_n_terminus: 'M',
                        tier: NDegronStabilityTier::ContextDependentAcOrGastc,
                        pathway: NDegronPathway::EukAcNDegron,
                        estimated_half_life: "> 20 h (NatB/C Met1)",
                    }
                };
                (ecoli_retained, euk_retained)
            }
        };

        // If expressed as a SUMO fusion where Met1 is omitted or cleaved flush at P1' (`r1`):
        let ecoli_sumo = classify_ecoli_exposed_n_terminus(r1);
        let euk_sumo = classify_eukaryotic_exposed_n_terminus_with_p2(r1, mature_p2);
        let scar_rescues = ecoli_sumo.tier.is_destabilizing()
            || euk_sumo.tier.is_destabilizing()
            || euk_direct.tier.is_destabilizing();

        let mut audit = NDegronAuditDto {
            first_residue: first_ch,
            penultimate_residue: second_ch,
            map_excision_probability_pct: map_prob,
            map_outcome,
            ecoli_direct,
            eukaryotic_direct: euk_direct,
            ecoli_post_sumo_flush: ecoli_sumo,
            eukaryotic_post_sumo_flush: euk_sumo,
            tev_3c_gly_ser_scar_rescues: scar_rescues,
            recommendation: String::new(),
        };
        audit.recommendation = format_n_degron_recommendation(&audit, true);
        audit
    } else {
        // Construct does not start with Met1 (e.g., cropped domain or post-protease neo-N-terminus).
        let ecoli_flush = classify_ecoli_exposed_n_terminus(r0);
        let euk_flush = classify_eukaryotic_exposed_n_terminus_with_p2(r0, Some(r1));
        let scar_rescues = ecoli_flush.tier.is_destabilizing() || euk_flush.tier.is_destabilizing();
        let mut audit = NDegronAuditDto {
            first_residue: first_ch,
            penultimate_residue: second_ch,
            map_excision_probability_pct: 0,
            map_outcome: MapExcisionOutcome::NotMetInitiated,
            ecoli_direct: ecoli_flush,
            eukaryotic_direct: euk_flush,
            ecoli_post_sumo_flush: ecoli_flush,
            eukaryotic_post_sumo_flush: euk_flush,
            tev_3c_gly_ser_scar_rescues: scar_rescues,
            recommendation: String::new(),
        };
        audit.recommendation = format_n_degron_recommendation(&audit, false);
        audit
    }
}

fn format_n_degron_recommendation(audit: &NDegronAuditDto, met_initiated: bool) -> String {
    if !met_initiated {
        return format_non_met_n_degron_recommendation(audit);
    }
    match audit.map_outcome {
        MapExcisionOutcome::Cleaved | MapExcisionOutcome::Partial => {
            format_map_cleaved_recommendation(audit)
        }
        MapExcisionOutcome::Retained | MapExcisionOutcome::NotMetInitiated => {
            format_map_retained_recommendation(audit)
        }
    }
}

fn format_non_met_n_degron_recommendation(audit: &NDegronAuditDto) -> String {
    let ch = audit.first_residue;
    if audit.eukaryotic_post_sumo_flush.tier == NDegronStabilityTier::Gid4ProlineDegron {
        if ch == 'P' {
            return "Mature N-terminus 'P' is a eukaryotic GID4 Pro/N-degron (stable in E. coli); avoid flush SUMO or single-residue scars (which leave P2'=Pro)—use a TEV site with a 2-aa Gly-Ser spacer (ENLYFQ|GS) or prepend Met-Ala-Ala (avoid HRV-3C, which leaves a Gly-Pro GID4 degron).".to_owned();
        }
        return format!(
            "Mature N-terminus '{ch}-P' (P2'=Pro) is a eukaryotic GID4 Pro/N-degron (stable in E. coli); use a TEV protease site (ENLYFQ|G or ENLYFQ|S) to shift Pro to P3' or prepend Met-Ala (avoid HRV-3C, which leaves a Gly-Pro GID4 degron)."
        );
    }
    if audit.ecoli_post_sumo_flush.tier.is_destabilizing()
        || audit.eukaryotic_post_sumo_flush.tier.is_destabilizing()
    {
        return format!(
            "Mature N-terminus '{ch}' is a destabilizing N-degron (E. coli: {}, Euk: {}); avoid flush SUMO cleavage—use a TEV protease site (ENLYFQ|G or ENLYFQ|S) leaving a stabilizing Gly/Ser scar or prepend Met-Gly/Ala (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        );
    }
    format!(
        "Mature N-terminus '{ch}' is proteolytically stable after tag cleavage (E. coli: {}, Euk: {}); prepend Met1 for untagged translation.",
        audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
    )
}

fn format_map_cleaved_recommendation(audit: &NDegronAuditDto) -> String {
    let p1_ch = audit.penultimate_residue;
    let map_prob = audit.map_excision_probability_pct;
    let ecoli_destab = audit.ecoli_direct.tier.is_destabilizing();
    let euk_destab = audit.eukaryotic_direct.tier.is_destabilizing();
    if audit.eukaryotic_direct.tier == NDegronStabilityTier::Gid4ProlineDegron {
        if p1_ch == 'P' {
            format!(
                "MAP excises Met1 ({map_prob}%) before P1'='P', exposing N-terminal Pro (stable in E. coli, GID4 Pro/N-degron target in eukaryotes); for eukaryotic rescue use a TEV site with a 2-aa Gly-Ser spacer (ENLYFQ|GS) or insert Ala-Ala (a 1-aa scar leaves P2'=Pro, and HRV-3C leaves Gly-Pro)."
            )
        } else {
            format!(
                "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}' with P2'=Pro, exposing Nt-'{p1_ch}'-Pro (stable in E. coli, GID4 Pro/N-degron target in eukaryotes); for eukaryotic rescue use TEV (ENLYFQ|G or ENLYFQ|S) to shift Pro to P3' or insert Ala at position 2 (avoid HRV-3C, which leaves Gly-Pro)."
            )
        }
    } else if ecoli_destab && euk_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing destabilizing '{p1_ch}' in both E. coli ({}) and eukaryotes ({}); use TEV (ENLYFQ|G/S scar) or insert Ala/Gly at position 2 (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if euk_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing N-terminal '{p1_ch}' (stable in E. coli: {}, destabilizing in eukaryotes: {}); consider TEV (ENLYFQ|G/S scar) or position-2 Ala/Gly for eukaryotic expression (avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if ecoli_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing N-terminal '{p1_ch}' (destabilizing in E. coli: {}, stable in eukaryotes: {}); consider TEV (ENLYFQ|G/S scar) for bacterial expression.",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing stabilizing '{p1_ch}' in both E. coli ({}) and eukaryotes ({}).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    }
}

fn format_map_retained_recommendation(audit: &NDegronAuditDto) -> String {
    let p1_ch = audit.penultimate_residue;
    let map_prob = audit.map_excision_probability_pct;
    let euk_direct_destab = audit.eukaryotic_direct.tier.is_destabilizing();
    let ecoli_flush_destab = audit.ecoli_post_sumo_flush.tier.is_destabilizing();
    let euk_flush_destab = audit.eukaryotic_post_sumo_flush.tier.is_destabilizing();
    if euk_direct_destab && ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before bulky/hydrophobic P1'='{p1_ch}': Met-'{p1_ch}' triggers eukaryotic UBR/NatC degradation ({}) and flush SUMO cleavage exposes destabilizing '{p1_ch}' (E. coli: {}, Euk: {}); use TEV (ENLYFQ|G/S scar) or insert Ala/Ser at position 2 (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_direct_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before bulky/hydrophobic P1'='{p1_ch}': Met-'{p1_ch}' triggers eukaryotic UBR/NatC degradation ({}; stable in E. coli: {}); insert Ala/Ser at position 2 or use TEV (ENLYFQ|G/S scar) for eukaryotic expression (avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.eukaryotic_direct.estimated_half_life, audit.ecoli_direct.estimated_half_life
        )
    } else if ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}' (direct expression stable — E. coli: {}, Euk: {}), but flush SUMO cleavage would expose destabilizing '{p1_ch}' (E. coli: {}, Euk: {}); prefer TEV (ENLYFQ|G/S scar) if affinity-tagged (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life,
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}' (stable for direct expression), but flush SUMO cleavage would expose destabilizing '{p1_ch}' in eukaryotes ({}); prefer TEV (ENLYFQ|G/S scar) if affinity-tagged (avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}'; N-terminus is stable across hosts."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e19_n_degron_map_excision_and_tag_cleavage_all_branches() {
        // 1. Met-Gly (stabilizing small P1' -> MAP cleaved 97%, CRL2-guarded in eukaryotes)
        let mg = evaluate_n_degron_audit(&[Residue::M, Residue::G, Residue::A, Residue::L]);
        assert_eq!(mg.first_residue, 'M');
        assert_eq!(mg.penultimate_residue, 'G');
        assert_eq!(mg.map_excision_probability_pct, 97);
        assert_eq!(mg.map_outcome, MapExcisionOutcome::Cleaved);
        assert_eq!(mg.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            mg.eukaryotic_direct.tier,
            NDegronStabilityTier::ContextDependentAcOrGastc
        );
        assert!(!mg.tev_3c_gly_ser_scar_rescues);

        // 2. Met-Pro (MAP cleaved 88% -> exposes Pro -> GID4 Pro/N-degron in eukaryotes)
        let mp = evaluate_n_degron_audit(&[Residue::M, Residue::P, Residue::A, Residue::L]);
        assert_eq!(mp.map_outcome, MapExcisionOutcome::Cleaved);
        assert_eq!(mp.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            mp.eukaryotic_direct.tier,
            NDegronStabilityTier::Gid4ProlineDegron
        );

        // 3. Met-Leu (MAP retained 8% -> Ac-Met-Leu NatC/UBR1 primary hydrophobic in eukaryotes,
        // and flush SUMO cleavage exposes Leu = ClpS primary in E. coli + UBR1 in eukaryotes)
        let ml = evaluate_n_degron_audit(&[Residue::M, Residue::L, Residue::A, Residue::G]);
        assert_eq!(ml.map_excision_probability_pct, 8);
        assert_eq!(ml.map_outcome, MapExcisionOutcome::Retained);
        assert_eq!(ml.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            ml.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingPrimary
        );
        assert_eq!(
            ml.ecoli_post_sumo_flush.tier,
            NDegronStabilityTier::DestabilizingPrimary
        );
        assert_eq!(
            ml.eukaryotic_post_sumo_flush.tier,
            NDegronStabilityTier::DestabilizingPrimary
        );
        assert!(ml.tev_3c_gly_ser_scar_rescues);

        // 4. Cropped domain starting with Arg (NotMetInitiated -> Secondary Aat in E. coli,
        // Primary Type-1 basic in eukaryotes, rescued by TEV/3C Gly-Ser scar)
        let r_crop = evaluate_n_degron_audit(&[Residue::R, Residue::A, Residue::L]);
        assert_eq!(r_crop.map_outcome, MapExcisionOutcome::NotMetInitiated);
        assert_eq!(
            r_crop.ecoli_direct.tier,
            NDegronStabilityTier::DestabilizingSecondary
        );
        assert_eq!(
            r_crop.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingPrimary
        );
        assert!(r_crop.tev_3c_gly_ser_scar_rescues);

        // 5. Cropped domain starting with Gln (Tertiary Ntan1/Ntaq1 deamidation in eukaryotes)
        let q_crop = evaluate_n_degron_audit(&[Residue::Q, Residue::A, Residue::L]);
        assert_eq!(
            q_crop.eukaryotic_post_sumo_flush.tier,
            NDegronStabilityTier::DestabilizingTertiary
        );
        assert!(q_crop.tev_3c_gly_ser_scar_rescues);
    }

    #[test]
    fn test_single_residue_and_met_cys_n_degron_audit() {
        // 1-aa Met must NOT fabricate Met-Met penultimate_residue = 'M'
        let single_m = evaluate_n_degron_audit(&[Residue::M]);
        assert_eq!(single_m.first_residue, 'M');
        assert_eq!(single_m.penultimate_residue, '-');
        assert_eq!(single_m.map_excision_probability_pct, 0);
        assert_eq!(single_m.map_outcome, MapExcisionOutcome::Retained);
        assert_eq!(
            single_m.ecoli_direct.tier,
            NDegronStabilityTier::Stabilizing
        );
        assert_eq!(
            single_m.eukaryotic_direct.tier,
            NDegronStabilityTier::Stabilizing
        );
        assert!(!single_m.tev_3c_gly_ser_scar_rescues);

        // 1-aa Arg must report penultimate_residue = '-' while retaining Arg N-degron risk
        let single_r = evaluate_n_degron_audit(&[Residue::R]);
        assert_eq!(single_r.first_residue, 'R');
        assert_eq!(single_r.penultimate_residue, '-');
        assert_eq!(single_r.map_outcome, MapExcisionOutcome::NotMetInitiated);
        assert!(single_r.tev_3c_gly_ser_scar_rescues);

        // Met-Cys: MAP cleaved (85%), stable in E. coli, tertiary ADO Cys-oxidation + ATE1 in eukaryotes
        let mc = evaluate_n_degron_audit(&[Residue::M, Residue::C, Residue::A, Residue::L]);
        assert_eq!(mc.map_outcome, MapExcisionOutcome::Cleaved);
        assert_eq!(mc.map_excision_probability_pct, 85);
        assert_eq!(mc.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            mc.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingTertiary
        );
        assert_eq!(
            mc.eukaryotic_direct.pathway,
            NDegronPathway::EukAdoCysOxidationTertiary
        );
        assert!(mc.tev_3c_gly_ser_scar_rescues);
        assert!(
            mc.recommendation.contains("destabilizing in eukaryotes"),
            "unexpected Met-Cys recommendation: {}",
            mc.recommendation
        );
        assert!(!mc.recommendation.contains("stabilizing 'C' in both"));
        assert!(!mc.recommendation.contains("TEV/3C"));

        // Asn / Gln use NTAN1/NTAQ1 amidase pathway (distinct from ADO Cys oxidation)
        let mn = evaluate_n_degron_audit(&[Residue::N, Residue::A, Residue::L]);
        assert_eq!(
            mn.eukaryotic_direct.pathway,
            NDegronPathway::EukNtAmidaseTertiary
        );
        let mq = evaluate_n_degron_audit(&[Residue::Q, Residue::A, Residue::L]);
        assert_eq!(
            mq.eukaryotic_direct.pathway,
            NDegronPathway::EukNtAmidaseTertiary
        );

        // P2'=Pro GID4 Pro/N-degron after MAP excision (Met-Ser-Pro -> Nt-Ser-Pro)
        for p1 in [Residue::G, Residue::A, Residue::S, Residue::T, Residue::V] {
            let m_x_p = evaluate_n_degron_audit(&[Residue::M, p1, Residue::P, Residue::A]);
            assert_eq!(
                m_x_p.eukaryotic_direct.tier,
                NDegronStabilityTier::Gid4ProlineDegron,
                "Met-{p1:?}-Pro must classify as GID4 Pro/N-degron",
            );
            assert_eq!(
                m_x_p.eukaryotic_direct.pathway,
                NDegronPathway::EukGid4Proline
            );
            assert_eq!(
                m_x_p.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::Gid4ProlineDegron
            );
            assert!(m_x_p.tev_3c_gly_ser_scar_rescues);
            assert!(!m_x_p.recommendation.contains("TEV/3C"));
        }

        // Post-HRV-3C neo-N-terminus (LEVLFQ↓GP -> Gly-Pro-Ala) is itself a GID4 Pro/N-degron!
        let gp_scar = evaluate_n_degron_audit(&[Residue::G, Residue::P, Residue::A, Residue::L]);
        assert_eq!(gp_scar.map_outcome, MapExcisionOutcome::NotMetInitiated);
        assert_eq!(gp_scar.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            gp_scar.eukaryotic_direct.tier,
            NDegronStabilityTier::Gid4ProlineDegron
        );
        assert_eq!(
            gp_scar.eukaryotic_direct.pathway,
            NDegronPathway::EukGid4Proline
        );
        assert!(!gp_scar.recommendation.contains("TEV/3C"));

        // Precedence: Met-Cys-Pro -> exposed Nt-Cys (ADO/ATE1 tertiary) takes precedence over P2'=Pro
        let mcp = evaluate_n_degron_audit(&[Residue::M, Residue::C, Residue::P, Residue::A]);
        assert_eq!(
            mcp.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingTertiary
        );
        assert_eq!(
            mcp.eukaryotic_direct.pathway,
            NDegronPathway::EukAdoCysOxidationTertiary
        );

        // 2-aa Met-Ser has no residues[2], so it must NOT trigger GID4 P2'=Pro
        let ms_short = evaluate_n_degron_audit(&[Residue::M, Residue::S]);
        assert_eq!(
            ms_short.eukaryotic_direct.tier,
            NDegronStabilityTier::ContextDependentAcOrGastc
        );
    }

    #[test]
    fn test_retained_met_basic_does_not_contradict_euk_direct_stability() {
        // Met-Arg / Met-Lys: MAP retained, direct expression is stable (> 20 h) in BOTH hosts,
        // while flush SUMO cleavage exposes destabilizing Arg/Lys (~2 min in E. coli).
        for (p1, p1_ch) in [(Residue::R, 'R'), (Residue::K, 'K')] {
            let audit = evaluate_n_degron_audit(&[Residue::M, p1, Residue::A, Residue::L]);
            assert_eq!(audit.map_outcome, MapExcisionOutcome::Retained);
            assert!(!audit.eukaryotic_direct.tier.is_destabilizing());
            assert!(audit.ecoli_post_sumo_flush.tier.is_destabilizing());
            assert!(
                !audit
                    .recommendation
                    .contains("triggers eukaryotic UBR/NatC degradation"),
                "Met-{p1_ch} must NOT claim eukaryotic UBR/NatC degradation when eukaryotic_direct is stable: {}",
                audit.recommendation
            );
            assert!(
                audit.recommendation.contains("direct expression stable")
                    && audit.recommendation.contains("flush SUMO cleavage"),
                "Met-{p1_ch} should clearly distinguish stable direct expression from flush SUMO risk: {}",
                audit.recommendation
            );
        }

        // Met-Ile: MAP retained, eukaryotic_direct is destabilizing (UBR/NatC Met-Φ), while
        // ecoli_post_sumo_flush is stabilizing (> 10 h) — must NOT claim flush SUMO is destabilizing in E. coli.
        let mi = evaluate_n_degron_audit(&[Residue::M, Residue::I, Residue::A, Residue::L]);
        assert_eq!(mi.map_outcome, MapExcisionOutcome::Retained);
        assert!(mi.eukaryotic_direct.tier.is_destabilizing());
        assert!(!mi.ecoli_post_sumo_flush.tier.is_destabilizing());
        assert!(
            mi.recommendation
                .contains("triggers eukaryotic UBR/NatC degradation")
        );
        assert!(
            !mi.recommendation
                .contains("flush SUMO cleavage exposes destabilizing")
        );
    }

    #[test]
    fn default_dtos_and_empty_audit_serialize_zero_nul_bytes() {
        let host = HostNDegronOutcomeDto::default();
        assert_eq!(host.exposed_n_terminus, '-');
        assert_eq!(host.estimated_half_life, "");

        let audit_default = NDegronAuditDto::default();
        assert_eq!(audit_default.first_residue, '-');
        assert_eq!(audit_default.penultimate_residue, '-');
        assert_eq!(
            audit_default.map_outcome,
            MapExcisionOutcome::NotMetInitiated
        );
        for outcome in [
            audit_default.ecoli_direct,
            audit_default.eukaryotic_direct,
            audit_default.ecoli_post_sumo_flush,
            audit_default.eukaryotic_post_sumo_flush,
        ] {
            assert_eq!(outcome.exposed_n_terminus, '-');
            assert_eq!(outcome.estimated_half_life, "");
        }

        let empty_audit = evaluate_n_degron_audit(&[]);
        for json in [
            serde_json::to_string(&host).expect("serialize HostNDegronOutcomeDto"),
            serde_json::to_string(&audit_default).expect("serialize NDegronAuditDto::default"),
            serde_json::to_string(&empty_audit).expect("serialize evaluate_n_degron_audit(&[])"),
        ] {
            assert!(
                !json.contains("\\u0000") && !json.contains('\0'),
                "serialized N-degron DTO must contain zero NUL bytes: {json}"
            );
        }
    }

    #[test]
    fn single_source_prose_forbids_hrv3c_and_1aa_spacer_on_proline_degrons() {
        // 1. P1'=Pro (P*50 uninitiated & post-cleavage)
        let p_audit = evaluate_n_degron_audit(&[Residue::P, Residue::P, Residue::A, Residue::L]);
        assert!(p_audit.is_p1_prime_proline_degron());
        assert!(!p_audit.is_p2_prime_proline_degron());
        let p_msg = p_audit.format_uninitiated_risk_message();
        assert!(
            p_msg.contains("ENLYFQ|GS") && p_msg.contains("Met-Ala-Ala"),
            "P1'=Pro uninitiated message must recommend 2-aa GS or Met-Ala-Ala: {p_msg}"
        );
        assert!(
            !p_msg.contains("use TEV/HRV-3C") && p_msg.contains("avoid"),
            "P1'=Pro uninitiated message must not recommend HRV-3C: {p_msg}"
        );
        let p_rem = p_audit.format_cleaved_neo_nterm_remediation(Some("WELQut (WELQ↓X)"));
        assert!(
            p_rem.contains("2-aa Gly-Ser spacer") && p_rem.contains("ENLYFQ|GS"),
            "P1'=Pro cleaved remediation must require 2-aa Gly-Ser spacer: {p_rem}"
        );
        assert!(
            !p_rem.contains("Insert a stabilizing Gly, Ser, or Ala spacer"),
            "P1'=Pro cleaved remediation must NOT suggest 1-aa G/S/A spacer: {p_rem}"
        );

        // 2. P2'=Pro (G-P post-HRV-3C scar)
        let gp_audit = evaluate_n_degron_audit(&[Residue::G, Residue::P, Residue::A, Residue::L]);
        assert!(!gp_audit.is_p1_prime_proline_degron());
        assert!(gp_audit.is_p2_prime_proline_degron());
        let gp_msg = gp_audit.format_uninitiated_risk_message();
        assert!(gp_msg.contains("P2'=Pro") && gp_msg.contains("P3'"));
        let gp_rem = gp_audit.format_cleaved_neo_nterm_remediation(Some("HRV-3C (LEVLFQ↓GP)"));
        assert!(
            gp_rem.contains("TEV") && gp_rem.contains("avoid HRV-3C"),
            "P2'=Pro cleaved remediation must advise TEV and avoiding HRV-3C: {gp_rem}"
        );

        // 3. Arg/N-end primary (F-A-L)
        let f_audit = evaluate_n_degron_audit(&[Residue::F, Residue::A, Residue::L]);
        assert!(!f_audit.is_p1_prime_proline_degron());
        assert!(!f_audit.is_p2_prime_proline_degron());
        let f_msg = f_audit.format_uninitiated_risk_message();
        assert!(
            f_msg.contains("avoid HRV-3C") && !f_msg.contains("use TEV/HRV-3C"),
            "Arg/N-end uninitiated message must not recommend HRV-3C: {f_msg}"
        );
        let f_rem = f_audit.format_cleaved_neo_nterm_remediation(Some("TEV (ENLYFQ↓X)"));
        assert!(
            f_rem.contains("Gly, Ser, or Ala spacer")
                && f_rem.contains("TEV")
                && f_rem.contains("avoid HRV-3C"),
            "Arg/N-end cleaved remediation must keep 1-aa G/S/A spacer and avoid HRV-3C: {f_rem}"
        );
    }
}
