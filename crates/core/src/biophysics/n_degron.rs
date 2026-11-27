//! Unified 1D N-Degron & Methionine Aminopeptidase (`MAP`) Excision Evaluator (`E19`).
//!
//! Models co-translational N-terminal `Met1` excision by Methionine Aminopeptidase (`MAP`,
//! Hirel et al., *PNAS* 1989; `P2' = Pro` inhibition per Frottin et al., *Mol. Cell. Proteomics*
//! 2006) alongside bacterial (*E. coli* `ClpS`/`ClpAP`/`Aat`, Tobias et al., *Science* 1991) and
//! eukaryotic (`UBR1/2` `Arg/N-degron`, `ADO` $\text{O}_2$/NO Cys oxidation + `ATE1` arginylation,
//! `NTAN1`/`NTAQ1` N-terminal amidases, `NatA/B/C` acetylation per Aksnes et al. (*Trends Biochem. Sci.* 2016),
//! `GID4` `Pro/N-degron` per Chen et al. *Science* 2017 & Dong et al. *Nat. Chem. Biol.* 2018,
//! `CRL2^{ZYG11B/ZER1}` `Gly/N-degron` & acidic `P2'` shielding per Timms et al. *Science* 2019 &
//! Yan et al. *Mol. Cell* 2021, and Varshavsky *PNAS* 2024) proteolytic stability tiers across
//! both direct `Met1`-initiated expression and post-tag protease cleavage (`SUMO` flush cleavage
//! vs. `TEV` `ENLYFQ↓S/A` scar rescue, or `ENLYFQ↓SA` for `P1' = Pro`; noting that `ENLYFQ↓G`
//! exposes a eukaryotic `CRL2^{ZYG11B/ZER1}` `Gly/N-degron` and `HRV-3C` `LEVLFQ↓GP` leaves a
//! `Gly-Pro` scar which is a eukaryotic `GID4 Pro/N-degron`).

use super::developability::EffectiveExpressionHost;
use crate::types::Residue;
use serde::{Deserialize, Serialize};

/// Co-translational Methionine Aminopeptidase (`MAP`) excision outcome for initiator `Met1`
/// as a function of `P1'` side-chain radius of gyration (Hirel et al., 1989) and `P2' = Pro`
/// steric inhibition (Frottin et al., 2006).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MapExcisionOutcome {
    /// Penultimate side chain has small radius of gyration (`Rg <= 1.29 A`: `G, A, S, C, P`
    /// without `P2' = Pro` inhibition); initiator `Met1` is efficiently excised (`>= 85%`).
    #[default]
    Cleaved,
    /// Intermediate penultimate side chain (`T, V`) or `P2' = Pro`-dampened small `P1'` (`G, A, S, C, P`);
    /// partial `Met1` excision (`55-80%`).
    Partial,
    /// Bulky/charged penultimate side chain (`Rg > 1.54 A`) or Frottin (2006) `P2' = Pro`-inhibited
    /// `Met-Val-Pro` / `Met-Thr-Pro`; `Met1` is retained (`<= 15%`).
    Retained,
    /// Sequence does not begin with initiator `Met1` (e.g., pre-cropped mature domain construct).
    NotMetInitiated,
}

/// Cohesive `P1'` / `P2'` substrate context for co-translational `MAP` cleavage evaluation
/// (Hirel et al., 1989; Frottin et al., *Mol. Cell. Proteomics* 2006).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MapCleavageContext {
    pub p1_prime: Residue,
    pub p2_prime: Option<Residue>,
}

/// Evaluation regime governing eukaryotic `GID4` `Pro/N-degron` pocket specificity
/// (`size_of::<Option<Gid4ContextMode>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Gid4ContextMode {
    /// Co-translational `Met1`-initiated expression (and full-context `len >= 4` post-SUMO flush
    /// of `Met1`-initiated constructs): human `GID4` S2/S3 pocket per Dong et al. (*Nat. Chem.
    /// Biol.* 2018, `PMC5910212`) + Chen et al. (2017) `P2' = Pro`.
    NativeMetInitiatedHumanDong2018 = 1,
    /// Engineered post-cleavage or uninitiated neo-N-terminus (`r0 != M`, truncated `len < 4`
    /// flush cleavage, or single-residue uncontextualized query): conservative broad eukaryotic
    /// `GID4` `P1'/P2' = Pro` recognition per Chen et al. (*Science* 2017).
    EngineeredNeoNTermBroadChen2017 = 2,
}

const _: () = assert!(core::mem::size_of::<Gid4ContextMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Gid4ContextMode>>() == 1);

/// Closed result of evaluating an exposed mature N-terminus against the `GID4` `Pro/N-degron`
/// recognition pocket (`size_of::<Option<Gid4ProlineMotifMatch>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Gid4ProlineMotifMatch {
    None = 1,
    P1PrimePro = 2,
    P2PrimePro = 3,
}

const _: () = assert!(core::mem::size_of::<Gid4ProlineMotifMatch>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Gid4ProlineMotifMatch>>() == 1);

/// Closed peer-reviewed eukaryotic N-degron recognition rule taxonomy
/// (`size_of::<Option<NDegronRecognitionRule>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NDegronRecognitionRule {
    /// Exposed basic `R, K, H` recognized by `UBR1/2` Type-1 pocket (Varshavsky 2024).
    UbrType1Basic = 1,
    /// Exposed bulky hydrophobic `L, F, W, Y, I` or retained `Met-Phi` recognized by `UBR1/2` Type-2 / `NatC`.
    UbrType2Hydrophobic = 2,
    /// Exposed `D, E` arginylated by `ATE1` (Varshavsky 2024).
    Ate1Secondary = 3,
    /// Exposed `N, Q` deamidated by `NTAN1`/`NTAQ1` prior to `ATE1` (Varshavsky 2024).
    NtAmidaseTertiary = 4,
    /// Exposed `C` oxidized by `ADO` ($\text{O}_2$/NO) prior to `ATE1` (Masson et al., *Science* 2019).
    AdoCysOxidationTertiary = 5,
    /// Exposed `P1' = Pro` matching `GID4` (Chen et al., 2017; Dong et al., 2018).
    Gid4ProlineP1Prime = 6,
    /// Exposed `P2' = Pro` matching `GID4` (Chen et al., 2017).
    Gid4ProlineP2Prime = 7,
    /// Exposed unacetylated `Nt-Gly` (`P2' != D, E`) recognized by `CRL2^{ZYG11B/ZER1}` (Timms et al., *Science* 2019).
    Crl2GlycineDegron = 8,
    /// Exposed `Nt-Gly` shielded by acidic `P2' in {D, E}` electrostatically repelling `ZYG11B/ZER1` (Yan et al., *Mol. Cell* 2021).
    Crl2GlycineAcidicShielded = 9,
    /// Retained unacetylated `Met-[R, K]` escaping `NatB/C` acetylation (Timms et al., *Science* 2019; Aksnes et al., 2016).
    RetainedMetBasicUnacetylated = 10,
    /// Retained `Met-[D, E, N, Q]` ~99% co-translationally acetylated by `NatB` (Aksnes et al., 2016; Timms et al., 2019).
    NatBStabilizedMet = 11,
    /// MAP-cleaved `Ala/Ser` ~95% co-translationally acetylated by `NatA` (Aksnes et al., 2016).
    NatAHighEfficiencyStabilized = 12,
    /// Partially acetylated `NatA` (`T, V`), retained `Met-[H, M]`, or Frottin-inhibited `Met-[T, V]-Pro`.
    NatAPartialOrContextDependent = 13,
    /// Non-GID4 `Met-Pro` under Dong (2018) human `GID4` rules, or non-canonical/unrecognized residue.
    StableUnrecognized = 14,
}

const _: () = assert!(core::mem::size_of::<NDegronRecognitionRule>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NDegronRecognitionRule>>() == 1);

impl NDegronRecognitionRule {
    #[inline]
    #[must_use]
    pub const fn to_outcome(self, exposed_n_terminus: char) -> HostNDegronOutcomeDto {
        match self {
            Self::UbrType1Basic => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingPrimary,
                pathway: NDegronPathway::EukUbrType1Basic,
                estimated_half_life: "2-10 min",
            },
            Self::UbrType2Hydrophobic => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingPrimary,
                pathway: NDegronPathway::EukUbrType2Hydrophobic,
                estimated_half_life: if exposed_n_terminus == 'M' {
                    "5-30 min (Met-Phi)"
                } else {
                    "2-30 min"
                },
            },
            Self::Ate1Secondary => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingSecondary,
                pathway: NDegronPathway::EukAte1Secondary,
                estimated_half_life: "3-45 min",
            },
            Self::NtAmidaseTertiary => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingTertiary,
                pathway: NDegronPathway::EukNtAmidaseTertiary,
                estimated_half_life: "10-60 min",
            },
            Self::AdoCysOxidationTertiary => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingTertiary,
                pathway: NDegronPathway::EukAdoCysOxidationTertiary,
                estimated_half_life: "10-60 min (ADO/ATE1)",
            },
            Self::Gid4ProlineP1Prime => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::Gid4ProlineDegron,
                pathway: NDegronPathway::EukGid4Proline,
                estimated_half_life: "15-120 min (GID4 P1'=Pro)",
            },
            Self::Gid4ProlineP2Prime => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::Gid4ProlineDegron,
                pathway: NDegronPathway::EukGid4Proline,
                estimated_half_life: "15-120 min (GID4 P2'=Pro)",
            },
            Self::Crl2GlycineDegron => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingTertiary,
                pathway: NDegronPathway::EukCrl2Glycine,
                estimated_half_life: "30-120 min (CRL2^ZYG11B/ZER1)",
            },
            Self::Crl2GlycineAcidicShielded => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::Stabilizing,
                pathway: NDegronPathway::EukCrl2Glycine,
                estimated_half_life: "> 20 h (acidic P2' CRL2-shielded)",
            },
            Self::RetainedMetBasicUnacetylated => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::DestabilizingTertiary,
                pathway: NDegronPathway::EukUbrType1Basic,
                estimated_half_life: "30-120 min (unacetylated Met-basic)",
            },
            Self::NatBStabilizedMet => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::Stabilizing,
                pathway: NDegronPathway::Stable,
                estimated_half_life: "> 20 h (NatB-acetylated Met1)",
            },
            Self::NatAHighEfficiencyStabilized => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::Stabilizing,
                pathway: NDegronPathway::EukAcNDegron,
                estimated_half_life: "> 20 h (NatA-acetylated)",
            },
            Self::NatAPartialOrContextDependent => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::ContextDependentAcOrGastc,
                pathway: NDegronPathway::EukAcNDegron,
                estimated_half_life: if exposed_n_terminus == 'M' {
                    "> 20 h (retained Met1)"
                } else {
                    "> 20 h (NatA-partial)"
                },
            },
            Self::StableUnrecognized => HostNDegronOutcomeDto {
                exposed_n_terminus,
                tier: NDegronStabilityTier::Stabilizing,
                pathway: NDegronPathway::Stable,
                estimated_half_life: "> 20 h",
            },
        }
    }
}

/// Proteolytic half-life stability tier under the N-degron pathway.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NDegronStabilityTier {
    /// Stabilizing N-terminal residue ($t_{1/2} > 10\text{ h}$ in *E. coli*; $> 20\text{ h}$ in yeast/mammalian).
    #[default]
    Stabilizing,
    /// Context-dependent partially acetylated (`NatA` `T/V` or retained `Met-[H, M]` / Frottin-inhibited `Met-[T, V]-Pro`);
    /// stable when sterically shielded by a folded N-terminal helix/partner, ubiquitylated if disordered.
    ContextDependentAcOrGastc,
    /// `GID4` `Pro/N-degron` (`P1' = Pro` or `P2' = Pro` gluconeogenic/CSR target).
    Gid4ProlineDegron,
    /// Tertiary or non-canonical destabilizing residue (`Asn`, `Gln` via `NTAN1`/`NTAQ1` amidases;
    /// N-terminal `Cys` via `ADO` $\text{O}_2$/NO oxidation + `ATE1`; exposed `Nt-Gly` via
    /// `CRL2^{ZYG11B/ZER1}`; or retained unacetylated `Met-[R, K]`, $t_{1/2} \approx 10\text{--}120\text{ min}$).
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
    /// Returns `true` if this tier represents an active primary, secondary, tertiary, or proline N-degron.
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
    /// (`DestabilizingPrimary | DestabilizingSecondary`), excluding tertiary (`N`/`Q`/`C`/`G`/retained `Met-[R, K]`)
    /// and `GID4` proline (`P`) degrons.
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
    /// Eukaryotic `UBR1`/`UBR2` Type-1 basic binding pocket (`R, K, H`) or unacetylated `Met-[R, K]`.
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
    /// site (`ENLYFQ↓S` / `ENLYFQ↓A`, or a 2-aa `Ser-Ala` spacer `ENLYFQ↓SA` when `P1' = Pro`)
    /// rescues a destabilizing N-terminus. Note: `HRV-3C` (`LEVLFQ↓GP`) leaves a `Gly-Pro`
    /// (`P2' = Pro`) scar which is itself a eukaryotic `GID4 Pro/N-degron`, and `ENLYFQ↓G` /
    /// `ENLYFQ↓GS` leaves an unacetylated `Nt-Gly` (`CRL2^{ZYG11B/ZER1}` `Gly/N-degron`) in
    /// eukaryotes and must NOT be recommended for eukaryotic rescue.
    /// (Field name retained for cross-surface JSON/TS contract compatibility.)
    pub tev_3c_gly_ser_scar_rescues: bool,
    /// Actionable wet-lab construct design recommendation (omitted when empty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommendation: Option<String>,
}

impl NDegronAuditDto {
    /// Returns `true` iff direct expression exposes a destabilizing N-degron in either *E. coli*
    /// or eukaryotic hosts.
    #[inline]
    #[must_use]
    pub const fn is_direct_destabilizing(&self) -> bool {
        self.ecoli_direct.tier.is_destabilizing() || self.eukaryotic_direct.tier.is_destabilizing()
    }

    /// Returns `true` iff direct expression exposes a destabilizing N-degron in `host`
    /// (`EColi` -> bacterial `ClpS/Aat` only; eukaryotic hosts -> `UBR/ATE1/GID4/CRL2` only;
    /// `Unspecified` -> union of both).
    #[inline]
    #[must_use]
    pub const fn is_direct_destabilizing_for_host(&self, host: EffectiveExpressionHost) -> bool {
        match host {
            EffectiveExpressionHost::EColi => self.ecoli_direct.tier.is_destabilizing(),
            EffectiveExpressionHost::Mammalian
            | EffectiveExpressionHost::Insect
            | EffectiveExpressionHost::Yeast => self.eukaryotic_direct.tier.is_destabilizing(),
            EffectiveExpressionHost::Unspecified => self.is_direct_destabilizing(),
        }
    }

    /// Returns `true` iff direct expression exposes a primary or secondary Varshavsky N-end rule
    /// degron in `host`.
    #[inline]
    #[must_use]
    pub const fn is_primary_or_secondary_for_host(&self, host: EffectiveExpressionHost) -> bool {
        match host {
            EffectiveExpressionHost::EColi => self.ecoli_direct.tier.is_primary_or_secondary(),
            EffectiveExpressionHost::Mammalian
            | EffectiveExpressionHost::Insect
            | EffectiveExpressionHost::Yeast => {
                self.eukaryotic_direct.tier.is_primary_or_secondary()
            }
            EffectiveExpressionHost::Unspecified => {
                self.ecoli_direct.tier.is_primary_or_secondary()
                    || self.eukaryotic_direct.tier.is_primary_or_secondary()
            }
        }
    }

    /// Formats a compact single-token N-degron summary (e.g. `"M->A:stable"`, `"M:stable"`,
    /// `"R:destabilizing"`) for normalized `Standard` wire output (`INV-AUDIT-WIRE-NORM-1`).
    #[must_use]
    pub fn compact_summary_token(&self) -> String {
        self.compact_summary_token_for_host(EffectiveExpressionHost::Unspecified)
    }

    /// Formats a host-conditioned compact N-degron summary token (`INV-HOST-SCI-3`), never
    /// emitting cross-host `"destabilizing_euk"` under `EColi` or `"destabilizing_ecoli"` under
    /// eukaryotic hosts.
    #[must_use]
    pub fn compact_summary_token_for_host(&self, host: EffectiveExpressionHost) -> String {
        let exposed = match self.map_outcome {
            MapExcisionOutcome::Cleaved | MapExcisionOutcome::Partial => {
                format!("{}->{}", self.first_residue, self.penultimate_residue)
            }
            MapExcisionOutcome::Retained | MapExcisionOutcome::NotMetInitiated => {
                self.first_residue.to_string()
            }
        };
        let status = match host {
            EffectiveExpressionHost::EColi => {
                if self.ecoli_direct.tier.is_destabilizing() {
                    "destabilizing"
                } else {
                    "stable"
                }
            }
            EffectiveExpressionHost::Mammalian
            | EffectiveExpressionHost::Insect
            | EffectiveExpressionHost::Yeast => {
                if self.eukaryotic_direct.tier.is_destabilizing() {
                    "destabilizing"
                } else {
                    "stable"
                }
            }
            EffectiveExpressionHost::Unspecified => match (
                self.ecoli_direct.tier.is_destabilizing(),
                self.eukaryotic_direct.tier.is_destabilizing(),
            ) {
                (false, false) => "stable",
                (true, true) => "destabilizing",
                (true, false) => "destabilizing_ecoli",
                (false, true) => "destabilizing_euk",
            },
        };
        format!("{exposed}:{status}")
    }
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

    /// Returns `true` iff this construct exposes an active destabilizing eukaryotic
    /// `CRL2^{ZYG11B/ZER1}` `Gly/N-degron` directly (not shielded by acidic `P2' in {D, E}`).
    #[inline]
    #[must_use]
    pub const fn is_glycine_n_degron(&self) -> bool {
        self.eukaryotic_direct.pathway as u8 == NDegronPathway::EukCrl2Glycine as u8
            && self.eukaryotic_direct.tier.is_destabilizing()
    }

    /// Formats the single-source diagnostic message for an uninitiated (`missing_met`) construct
    /// carrying a destabilizing N-terminus, guaranteeing 100% consistency with [`Self::recommendation`]
    /// (never recommending `HRV-3C`, never recommending `Gly`/`Met-Gly`/`ENLYFQ|G` to rescue `'G'`,
    /// and never recommending a 1-aa spacer for `P1' = Pro`).
    #[must_use]
    pub fn format_uninitiated_risk_message(&self) -> String {
        self.format_uninitiated_risk_message_for_host(EffectiveExpressionHost::Unspecified)
    }

    /// Host-conditioned uninitiated (`missing_met`) N-degron diagnostic message (`INV-HOST-SCI-3`).
    #[must_use]
    pub fn format_uninitiated_risk_message_for_host(
        &self,
        host: EffectiveExpressionHost,
    ) -> String {
        let ecoli_t = self.ecoli_direct.estimated_half_life;
        let euk_t = self.eukaryotic_direct.estimated_half_life;
        let ch = self.first_residue;
        let pen = self.penultimate_residue;
        if host.is_ecoli() {
            return format!(
                "Uninitiated cropped insert begins with bacterial ClpS/Aat destabilizing residue '{ch}{pen}' (E. coli t1/2: {ecoli_t}); avoid flush Ulp1/SUMO cleavage that would expose '{ch}' directly, and instead prepend Met-Ala/Met-Ser or use a TEV protease site (ENLYFQ|S or ENLYFQ|G)."
            );
        }
        let hl_clause = if host.is_eukaryotic() {
            format!("{} eukaryotic t1/2: {euk_t}", host.display_label())
        } else {
            format!("E. coli t1/2: {ecoli_t}, Eukaryotic t1/2: {euk_t}")
        };
        if self.is_p1_prime_proline_degron() {
            format!(
                "Uninitiated cropped insert begins with eukaryotic GID4 P1'=Pro degron '{ch}{pen}' ({hl_clause}); avoid HRV-3C, flush Ulp1/SUMO cleavage, 1-aa scars, or Met-Gly (all leave P1'/P2'=Pro or CRL2 Gly/N-degron), and instead use a TEV site with a 2-aa Ser-Ala spacer (ENLYFQ|SA) or prepend Met-Ala-Ala."
            )
        } else if self.is_p2_prime_proline_degron() {
            format!(
                "Uninitiated cropped insert begins with eukaryotic GID4 P2'=Pro degron '{ch}{pen}' ({hl_clause}); avoid HRV-3C or flush Ulp1/SUMO cleavage, and instead use a TEV protease site (ENLYFQ|S or ENLYFQ|A) to shift Pro to P3' or prepend Met-Ala."
            )
        } else if self.is_glycine_n_degron() {
            format!(
                "Uninitiated cropped insert begins with eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron '{ch}{pen}' ({hl_clause}); avoid flush Ulp1/SUMO cleavage or HRV-3C, and instead prepend NatA-acetylated Met-Ala/Met-Ser, use a Ser/Ala-scar TEV site (ENLYFQ|S or ENLYFQ|A), or introduce acidic P2' (Asp/Glu) shielding."
            )
        } else {
            format!(
                "Uninitiated cropped insert begins with destabilizing residue '{ch}{pen}' ({hl_clause}); avoid flush Ulp1/SUMO cleavage that would expose '{ch}' directly, and instead prepend Met-Ala/Met-Ser or use a TEV protease site (ENLYFQ|S or ENLYFQ|A; avoid HRV-3C and ENLYFQ|G in eukaryotes)."
            )
        }
    }

    /// Formats the single-source remediation for an engineered post-cleavage neo-N-terminus,
    /// requiring a 2-aa `Ser-Ala` spacer (`ENLYFQ|SA`) for `P1' = Pro`, switching off `HRV-3C`
    /// for `P2' = Pro`, recommending `Ser`/`Ala` (`ENLYFQ|S` / `ENLYFQ|A`) or acidic `P2'` shielding
    /// for `Gly/N-degron` (`'G'`), and recommending a 1-aa `Ser` or `Ala` spacer in eukaryotes
    /// (or `Gly, Ser, or Ala` strictly in *E. coli*) for `Arg/N-end` degrons (never recommending `HRV-3C`).
    #[must_use]
    pub fn format_cleaved_neo_nterm_remediation(&self, protease_site: Option<&str>) -> String {
        self.format_cleaved_neo_nterm_remediation_for_host(
            protease_site,
            EffectiveExpressionHost::Unspecified,
        )
    }

    /// Host-conditioned post-cleavage neo-N-terminus remediation (`INV-HOST-SCI-3`).
    #[must_use]
    pub fn format_cleaved_neo_nterm_remediation_for_host(
        &self,
        protease_site: Option<&str>,
        host: EffectiveExpressionHost,
    ) -> String {
        let site_label = protease_site
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || "the N-terminal protease cleavage site".to_owned(),
                |p| format!("the detected {p} cleavage site"),
            );
        if host.is_ecoli() {
            return format!(
                "Insert a stabilizing Gly, Ser, or Ala spacer residue immediately after {site_label} (P1' position, e.g., TEV ENLYFQ|S or ENLYFQ|G) so post-cleavage processing exposes a ClpS/Aat-stable neo-N-terminus instead of '{}'.",
                self.first_residue
            );
        }
        if self.is_p1_prime_proline_degron() {
            format!(
                "Insert a 2-aa Ser-Ala spacer (e.g., ENLYFQ|SA) immediately after {site_label} (or prepend Met-Ala-Ala) so Pro shifts to P3' and avoids eukaryotic GID4 Pro/N-degron and CRL2 Gly/N-degron recognition; a 1-aa S/A spacer still leaves P2'=Pro, and avoid HRV-3C (which leaves a Gly-Pro GID4 degron)."
            )
        } else if self.is_p2_prime_proline_degron() {
            format!(
                "Use a TEV protease site (ENLYFQ|S or ENLYFQ|A) or insert a stabilizing Ser or Ala spacer immediately after {site_label} to shift Pro from P2' to P3' (avoid HRV-3C, whose LEVLFQ|GP cleavage leaves a Gly-Pro GID4 Pro/N-degron, and avoid ENLYFQ|G in eukaryotes)."
            )
        } else if self.is_glycine_n_degron() {
            format!(
                "Replace the post-cleavage N-terminal 'G' after {site_label} with a NatA-acetylated Ser or Ala spacer (e.g., TEV ENLYFQ|S or ENLYFQ|A) or introduce acidic P2' (Asp/Glu) shielding to avoid eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron recognition (avoid HRV-3C, whose LEVLFQ|GP cleavage leaves a Gly-Pro GID4 Pro/N-degron)."
            )
        } else {
            format!(
                "Insert a stabilizing Ser or Ala spacer residue immediately after {site_label} (P1' position, e.g., TEV ENLYFQ|S or ENLYFQ|A) so post-cleavage processing exposes a stabilizing neo-N-terminus instead of '{}' (avoid HRV-3C and ENLYFQ|G in eukaryotes, which trigger GID4 Pro/N-degron or CRL2 Gly/N-degron turnover).",
                self.first_residue
            )
        }
    }

    /// Host-conditioned remediation for non-cleaved (`missing_met` or intact `Met1`) N-degron
    /// diagnostics (`INV-HOST-SCI-3`), preventing dual-host `recommendation` text from leaking
    /// eukaryotic guidance under `EColi` or *E. coli* guidance under eukaryotic hosts.
    #[must_use]
    pub fn format_non_cleaved_remediation_for_host(
        &self,
        host: EffectiveExpressionHost,
    ) -> Option<String> {
        if host.is_unspecified() {
            return self.recommendation.clone();
        }
        let ch = self.first_residue;
        let p1_ch = self.penultimate_residue;
        if host.is_ecoli() {
            let ecoli_t = self.ecoli_direct.estimated_half_life;
            return Some(format!(
                "Exposed bacterial N-terminus '{}' triggers E. coli ClpS/Aat turnover ({ecoli_t}); prepend Met-Ala/Met-Ser for direct translation or use a TEV protease site (ENLYFQ|S or ENLYFQ|G) rather than flush SUMO cleavage.",
                self.ecoli_direct.exposed_n_terminus
            ));
        }
        let host_lbl = host.display_label();
        let euk_t = self.eukaryotic_direct.estimated_half_life;
        if self.is_p1_prime_proline_degron() {
            Some(format!(
                "Exposed P1'=Pro triggers {host_lbl} eukaryotic GID4 Pro/N-degron turnover ({euk_t}); avoid flush SUMO, 1-aa scars, or HRV-3C—use a TEV site with a 2-aa Ser-Ala spacer (ENLYFQ|SA) or prepend Met-Ala-Ala."
            ))
        } else if self.is_p2_prime_proline_degron() {
            Some(format!(
                "Exposed P2'=Pro triggers {host_lbl} eukaryotic GID4 Pro/N-degron turnover ({euk_t}); avoid HRV-3C or flush SUMO—use a TEV protease site (ENLYFQ|S or ENLYFQ|A) to shift Pro to P3' or prepend Met-Ala."
            ))
        } else if self.is_glycine_n_degron() {
            Some(format!(
                "Exposed N-terminal Gly triggers {host_lbl} eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron turnover ({euk_t}); prepend NatA-acetylated Met-Ala/Met-Ser, use a Ser/Ala-scar TEV site (ENLYFQ|S or ENLYFQ|A), or introduce acidic P2' (Asp/Glu) shielding (avoid HRV-3C)."
            ))
        } else if ch == 'M' && self.map_outcome == MapExcisionOutcome::Retained {
            Some(format!(
                "Retained Met-'{p1_ch}' triggers {host_lbl} eukaryotic N-degron turnover ({euk_t}); insert NatA-acetylated Ala/Ser at position 2 or use a TEV protease site (ENLYFQ|S or ENLYFQ|A scar; avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron)."
            ))
        } else {
            Some(format!(
                "Exposed N-terminus '{}' triggers {host_lbl} eukaryotic UBR/ATE1 N-degron turnover ({euk_t}); prepend NatA-acetylated Met-Ala/Met-Ser or use a TEV protease site (ENLYFQ|S or ENLYFQ|A; avoid HRV-3C and ENLYFQ|G in eukaryotes).",
                self.eukaryotic_direct.exposed_n_terminus
            ))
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
            recommendation: None,
        }
    }
}

/// Returns `(map_probability_pct, MapExcisionOutcome)` for a penultimate (`P1'`) residue
/// following initiator `Met1` based on Hirel et al. (*PNAS* 1989) empirical cleavage efficiency
/// without `P2'` context.
#[inline]
#[must_use]
pub const fn map_excision_for_penultimate(p1_prime: Residue) -> (u8, MapExcisionOutcome) {
    map_excision_for_context(MapCleavageContext {
        p1_prime,
        p2_prime: None,
    })
}

/// Returns `(map_probability_pct, MapExcisionOutcome)` for initiator `Met1` given both `P1'`
/// (Hirel et al., *PNAS* 1989) and optional `P2'` steric context (Frottin et al., *Mol. Cell.
/// Proteomics* 2006 `P2' = Pro` `MetAP` inhibition of `Met-Val-Pro` / `Met-Thr-Pro` and dampening
/// of `Met-[G, A, S, C, P]-Pro`).
#[inline]
#[must_use]
pub const fn map_excision_for_context(ctx: MapCleavageContext) -> (u8, MapExcisionOutcome) {
    if matches!(ctx.p2_prime, Some(Residue::P)) {
        return match ctx.p1_prime {
            Residue::G => (75, MapExcisionOutcome::Partial),
            Residue::A => (70, MapExcisionOutcome::Partial),
            Residue::S => (60, MapExcisionOutcome::Partial),
            Residue::C | Residue::P => (55, MapExcisionOutcome::Partial),
            Residue::D => (12, MapExcisionOutcome::Retained),
            Residue::T | Residue::V | Residue::N => (10, MapExcisionOutcome::Retained),
            Residue::L => (8, MapExcisionOutcome::Retained),
            Residue::I => (5, MapExcisionOutcome::Retained),
            Residue::M => (2, MapExcisionOutcome::Retained),
            _ => (0, MapExcisionOutcome::Retained),
        };
    }
    match ctx.p1_prime {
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

/// Evaluates whether an exposed mature N-terminal `(exposed, mature_p2, mature_p3)` triplet
/// matches `GID4` `Pro/N-degron` recognition under `mode` (Chen et al., *Science* 2017;
/// Dong et al., *Nat. Chem. Biol.* 2018 `PMC5910212`).
#[inline]
#[must_use]
pub const fn match_gid4_proline_motif(
    exposed: Residue,
    mature_p2: Option<Residue>,
    mature_p3: Option<Residue>,
    mode: Gid4ContextMode,
) -> Gid4ProlineMotifMatch {
    if matches!(
        exposed,
        Residue::R
            | Residue::K
            | Residue::H
            | Residue::L
            | Residue::F
            | Residue::W
            | Residue::Y
            | Residue::I
            | Residue::D
            | Residue::E
            | Residue::N
            | Residue::Q
            | Residue::C
    ) {
        return Gid4ProlineMotifMatch::None;
    }

    match mode {
        Gid4ContextMode::NativeMetInitiatedHumanDong2018 => {
            // Chen et al. (2017) P2' = Pro recognition on exposed small/aliphatic/Pro P1'
            // (including Met-Pro-Pro via P2'=Pro; Frottin-inhibited Met-[T, V]-Pro retain Met1
            // on direct expression and only enter this branch on flush SUMO cleavage).
            if matches!(mature_p2, Some(Residue::P)) {
                return Gid4ProlineMotifMatch::P2PrimePro;
            }
            if matches!(exposed, Residue::P) {
                // Dong et al. (2018) Fig. 3 / Table 1 human GID4 S2/S3 binding specificity:
                // S2 narrow pocket accepts small/small-polar {G, A, S, T, V, C, N};
                // S3 pocket accepts {L, I, V, M, F, W, Y, A, S, T, C, N, Q} and strictly excludes {G, D, P} & charged {E, K, R, H}.
                let s2_ok = matches!(
                    mature_p2,
                    Some(
                        Residue::G
                            | Residue::A
                            | Residue::S
                            | Residue::T
                            | Residue::V
                            | Residue::C
                            | Residue::N
                    )
                );
                let s3_ok = matches!(
                    mature_p3,
                    Some(
                        Residue::L
                            | Residue::I
                            | Residue::V
                            | Residue::M
                            | Residue::F
                            | Residue::W
                            | Residue::Y
                            | Residue::A
                            | Residue::S
                            | Residue::T
                            | Residue::C
                            | Residue::N
                            | Residue::Q
                    )
                );
                if s2_ok && s3_ok {
                    return Gid4ProlineMotifMatch::P1PrimePro;
                }
            }
            Gid4ProlineMotifMatch::None
        }
        Gid4ContextMode::EngineeredNeoNTermBroadChen2017 => {
            if matches!(exposed, Residue::P) {
                Gid4ProlineMotifMatch::P1PrimePro
            } else if matches!(mature_p2, Some(Residue::P)) {
                Gid4ProlineMotifMatch::P2PrimePro
            } else {
                Gid4ProlineMotifMatch::None
            }
        }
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

/// Resolves the canonical peer-reviewed eukaryotic [`NDegronRecognitionRule`] for an exposed
/// mature N-terminal `(exposed, mature_p2, mature_p3)` triplet under `gid4_mode`.
#[inline]
#[must_use]
pub const fn classify_eukaryotic_exposed_rule(
    exposed: Residue,
    mature_p2: Option<Residue>,
    mature_p3: Option<Residue>,
    gid4_mode: Gid4ContextMode,
) -> NDegronRecognitionRule {
    match exposed {
        Residue::R | Residue::K | Residue::H => NDegronRecognitionRule::UbrType1Basic,
        Residue::L | Residue::F | Residue::W | Residue::Y | Residue::I => {
            NDegronRecognitionRule::UbrType2Hydrophobic
        }
        Residue::D | Residue::E => NDegronRecognitionRule::Ate1Secondary,
        Residue::N | Residue::Q => NDegronRecognitionRule::NtAmidaseTertiary,
        Residue::C => NDegronRecognitionRule::AdoCysOxidationTertiary,
        _ => match match_gid4_proline_motif(exposed, mature_p2, mature_p3, gid4_mode) {
            Gid4ProlineMotifMatch::P1PrimePro => NDegronRecognitionRule::Gid4ProlineP1Prime,
            Gid4ProlineMotifMatch::P2PrimePro => NDegronRecognitionRule::Gid4ProlineP2Prime,
            Gid4ProlineMotifMatch::None => match exposed {
                Residue::G => {
                    // Timms et al. (2019) Science 365:eaaw4912 CRL2^{ZYG11B/ZER1} Gly/N-degron,
                    // electrostatically repelled by acidic P2' (Asp/Glu) per Yan et al. (2021) Mol. Cell 81:3262.
                    if matches!(mature_p2, Some(Residue::D | Residue::E)) {
                        NDegronRecognitionRule::Crl2GlycineAcidicShielded
                    } else {
                        NDegronRecognitionRule::Crl2GlycineDegron
                    }
                }
                // Aksnes et al. (2016) NatA efficiency: ~95% acetylated for Ala/Ser vs ~50-70% for Thr/Val.
                Residue::A | Residue::S => NDegronRecognitionRule::NatAHighEfficiencyStabilized,
                Residue::T | Residue::V => NDegronRecognitionRule::NatAPartialOrContextDependent,
                _ => NDegronRecognitionRule::StableUnrecognized,
            },
        },
    }
}

/// Resolves the eukaryotic [`NDegronRecognitionRule`] when initiator `Met1` is retained before `p1_prime`.
#[inline]
#[must_use]
pub const fn classify_eukaryotic_retained_met_rule(p1_prime: Residue) -> NDegronRecognitionRule {
    match p1_prime {
        // Kim et al. (2014) / Varshavsky (2024): retained Met-Phi triggers UBR1/2 & NatC.
        Residue::L | Residue::F | Residue::W | Residue::Y | Residue::I => {
            NDegronRecognitionRule::UbrType2Hydrophobic
        }
        // Timms et al. (2019) / Aksnes et al. (2016): unacetylated basic Met-[R, K] escape NatB/C.
        Residue::R | Residue::K => NDegronRecognitionRule::RetainedMetBasicUnacetylated,
        // Aksnes et al. (2016) / Timms et al. (2019): NatB acetylates ~99% of Met-[D, E, N, Q].
        Residue::D | Residue::E | Residue::N | Residue::Q => {
            NDegronRecognitionRule::NatBStabilizedMet
        }
        // Retained Met-[H, M] or Frottin-inhibited Met-[T, V]-Pro.
        _ => NDegronRecognitionRule::NatAPartialOrContextDependent,
    }
}

/// Evaluates eukaryotic (`UBR1/2`, `ATE1`, `NTAN1/NTAQ1`, `ADO`, `GID4`, `CRL2`, `NatA/B/C`)
/// stability when `exposed` is the mature position-1 (`P1'`) neo-N-terminal residue and
/// `mature_p2` is the optional mature position-2 (`P2'`) residue under conservative
/// [`Gid4ContextMode::EngineeredNeoNTermBroadChen2017`] (Chen et al., *Science* 2017;
/// Masson et al., *Science* 2019; Timms et al., *Science* 2019; Varshavsky, *PNAS* 2024).
#[inline]
#[must_use]
pub const fn classify_eukaryotic_exposed_n_terminus_with_p2(
    exposed: Residue,
    mature_p2: Option<Residue>,
) -> HostNDegronOutcomeDto {
    classify_eukaryotic_exposed_rule(
        exposed,
        mature_p2,
        None,
        Gid4ContextMode::EngineeredNeoNTermBroadChen2017,
    )
    .to_outcome(exposed.to_char())
}

/// Evaluates eukaryotic (`UBR1/2`, `ATE1`, `NTAN1/NTAQ1`, `ADO`, `GID4`, `CRL2`, `NatA/B/C`)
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
        recommendation: (!recommendation.is_empty()).then_some(recommendation),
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
            recommendation: Some("Empty construct sequence.".to_owned()),
        };
    };
    let Some(&r1) = residues.get(1) else {
        return evaluate_single_residue_n_degron(r0);
    };
    let first_ch = r0.to_char();
    let second_ch = r1.to_char();

    if r0 == Residue::M {
        evaluate_met_initiated_n_degron(residues, first_ch, r1, second_ch)
    } else {
        let mature_p3 = residues.get(2).copied();
        let ecoli_flush = classify_ecoli_exposed_n_terminus(r0);
        let euk_flush = classify_eukaryotic_exposed_rule(
            r0,
            Some(r1),
            mature_p3,
            Gid4ContextMode::EngineeredNeoNTermBroadChen2017,
        )
        .to_outcome(first_ch);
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
            recommendation: None,
        };
        let rec = format_n_degron_recommendation(&audit, false);
        audit.recommendation = (!rec.is_empty()).then_some(rec);
        audit
    }
}

fn evaluate_met_initiated_n_degron(
    residues: &[Residue],
    first_ch: char,
    r1: Residue,
    second_ch: char,
) -> NDegronAuditDto {
    let mature_p2 = residues.get(2).copied();
    let mature_p3 = residues.get(3).copied();
    let (map_prob, map_outcome) = map_excision_for_context(MapCleavageContext {
        p1_prime: r1,
        p2_prime: mature_p2,
    });
    let (ecoli_direct, euk_direct) = match map_outcome {
        MapExcisionOutcome::Cleaved | MapExcisionOutcome::Partial => (
            classify_ecoli_exposed_n_terminus(r1),
            classify_eukaryotic_exposed_rule(
                r1,
                mature_p2,
                mature_p3,
                Gid4ContextMode::NativeMetInitiatedHumanDong2018,
            )
            .to_outcome(second_ch),
        ),
        MapExcisionOutcome::Retained | MapExcisionOutcome::NotMetInitiated => {
            let ecoli_retained = HostNDegronOutcomeDto {
                exposed_n_terminus: 'M',
                tier: NDegronStabilityTier::Stabilizing,
                pathway: NDegronPathway::Stable,
                estimated_half_life: "> 10 h (Met1 retained)",
            };
            let euk_retained = classify_eukaryotic_retained_met_rule(r1).to_outcome('M');
            (ecoli_retained, euk_retained)
        }
    };

    // Flush SUMO cleavage exposes `r1` with `mature_p2`/`mature_p3`. When full 4-residue context
    // is available (`len >= 4`), apply the same Dong (2018) / Chen (2017) rule so identical exposed
    // mature N-termini remain biochemically consistent across direct and post-SUMO views (while
    // Frottin-inhibited `Met-[T, V]-Pro` genuinely diverge because flush SUMO removes retained Met1).
    // On truncated 2-3 aa inputs (`len < 4`), flush SUMO falls back conservatively to Chen (2017).
    let flush_gid4_mode = if mature_p3.is_some() {
        Gid4ContextMode::NativeMetInitiatedHumanDong2018
    } else {
        Gid4ContextMode::EngineeredNeoNTermBroadChen2017
    };
    let ecoli_sumo = classify_ecoli_exposed_n_terminus(r1);
    let euk_sumo = classify_eukaryotic_exposed_rule(r1, mature_p2, mature_p3, flush_gid4_mode)
        .to_outcome(second_ch);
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
        recommendation: None,
    };
    let rec = format_n_degron_recommendation(&audit, true);
    audit.recommendation = (!rec.is_empty()).then_some(rec);
    audit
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
            return "Mature N-terminus 'P' is a eukaryotic GID4 Pro/N-degron (stable in E. coli); avoid flush SUMO or single-residue scars (which leave P2'=Pro)—use a TEV site with a 2-aa Ser-Ala spacer (ENLYFQ|SA) or prepend Met-Ala-Ala (avoid HRV-3C, which leaves a Gly-Pro GID4 degron).".to_owned();
        }
        return format!(
            "Mature N-terminus '{ch}-P' (P2'=Pro) is a eukaryotic GID4 Pro/N-degron (stable in E. coli); use a TEV protease site (ENLYFQ|S or ENLYFQ|A) to shift Pro to P3' or prepend Met-Ala (avoid HRV-3C, which leaves a Gly-Pro GID4 degron)."
        );
    }
    if audit.is_glycine_n_degron() {
        return format!(
            "Mature N-terminus 'G' is a eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron (E. coli: {}, Euk: {}); avoid flush SUMO cleavage or HRV-3C—use a Ser/Ala-scar TEV site (ENLYFQ|S or ENLYFQ|A), prepend NatA-acetylated Met-Ala/Met-Ser, or introduce acidic P2' (Asp/Glu) shielding.",
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        );
    }
    if audit.ecoli_post_sumo_flush.tier.is_destabilizing()
        || audit.eukaryotic_post_sumo_flush.tier.is_destabilizing()
    {
        return format!(
            "Mature N-terminus '{ch}' is a destabilizing N-degron (E. coli: {}, Euk: {}); avoid flush SUMO cleavage—use a TEV protease site (ENLYFQ|S or ENLYFQ|A) leaving a stabilizing Ser/Ala scar or prepend Met-Ala/Met-Ser (avoid HRV-3C and ENLYFQ|G in eukaryotes, which trigger GID4 Pro/N-degron or CRL2 Gly/N-degron turnover).",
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
                "MAP excises Met1 ({map_prob}%) before P1'='P', exposing N-terminal Pro (stable in E. coli, GID4 Pro/N-degron target in eukaryotes); for eukaryotic rescue use a TEV site with a 2-aa Ser-Ala spacer (ENLYFQ|SA) or insert Ala-Ala (a 1-aa scar leaves P2'=Pro, and HRV-3C leaves Gly-Pro)."
            )
        } else {
            format!(
                "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}' with P2'=Pro, exposing Nt-'{p1_ch}'-Pro (stable in E. coli, GID4 Pro/N-degron target in eukaryotes); for eukaryotic rescue use TEV (ENLYFQ|S or ENLYFQ|A) to shift Pro to P3' or insert Ala at position 2 (avoid HRV-3C, which leaves Gly-Pro)."
            )
        }
    } else if audit.is_glycine_n_degron() {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='G', exposing unacetylated N-terminal Gly (stable in E. coli: {}, destabilizing CRL2^ZYG11B/ZER1 Gly/N-degron in eukaryotes: {}); consider NatA-acetylated Ala/Ser at position 2, TEV (ENLYFQ|S or ENLYFQ|A scar), or acidic P2' (Asp/Glu) shielding for eukaryotic expression (avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if ecoli_destab && euk_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing destabilizing '{p1_ch}' in both E. coli ({}) and eukaryotes ({}); use TEV (ENLYFQ|S or ENLYFQ|A scar) or insert Ala/Ser at position 2 (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if euk_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing N-terminal '{p1_ch}' (stable in E. coli: {}, destabilizing in eukaryotes: {}); consider TEV (ENLYFQ|S or ENLYFQ|A scar) or position-2 Ala/Ser for eukaryotic expression (avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if ecoli_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing N-terminal '{p1_ch}' (destabilizing in E. coli: {}, stable in eukaryotes: {}); consider TEV (ENLYFQ|S scar) for bacterial expression.",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if audit.eukaryotic_post_sumo_flush.tier.is_destabilizing() {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}' (direct eukaryotic GID4 4-residue pocket incomplete/unclassified — E. coli: {}, Euk: {}), but conservative flush SUMO cleavage flags '{p1_ch}' as a potential eukaryotic GID4 Pro/N-degron ({}); use a TEV site with a 2-aa Ser-Ala spacer (ENLYFQ|SA) if affinity-tagged (avoid HRV-3C, which leaves Gly-Pro).",
            audit.ecoli_direct.estimated_half_life,
            audit.eukaryotic_direct.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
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
    if euk_direct_destab && audit.eukaryotic_direct.pathway == NDegronPathway::EukUbrType1Basic {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before basic P1'='{p1_ch}': unacetylated Met-'{p1_ch}' escapes NatB/NatC acetylation and triggers eukaryotic Met-basic N-degron turnover ({}; stable in E. coli: {}), and flush SUMO cleavage exposes destabilizing '{p1_ch}' (E. coli: {}, Euk: {}); insert NatA-acetylated Ala/Ser at position 2 or use TEV (ENLYFQ|S scar; avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_direct_destab && ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before bulky/hydrophobic P1'='{p1_ch}': Met-'{p1_ch}' triggers eukaryotic UBR/NatC degradation ({}) and flush SUMO cleavage exposes destabilizing '{p1_ch}' (E. coli: {}, Euk: {}); use TEV (ENLYFQ|S scar) or insert Ala/Ser at position 2 (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_direct_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before bulky/hydrophobic P1'='{p1_ch}': Met-'{p1_ch}' triggers eukaryotic UBR/NatC degradation ({}; stable in E. coli: {}); insert Ala/Ser at position 2 or use TEV (ENLYFQ|S scar) for eukaryotic expression (avoid HRV-3C, whose Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.eukaryotic_direct.estimated_half_life, audit.ecoli_direct.estimated_half_life
        )
    } else if ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}' (direct expression stable — E. coli: {}, Euk: {}), but flush SUMO cleavage would expose destabilizing '{p1_ch}' (E. coli: {}, Euk: {}); prefer TEV (ENLYFQ|S scar) if affinity-tagged (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
            audit.ecoli_direct.estimated_half_life,
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}' (stable for direct expression), but flush SUMO cleavage would expose destabilizing '{p1_ch}' in eukaryotes ({}); prefer TEV (ENLYFQ|S scar) if affinity-tagged (avoid HRV-3C in eukaryotes, as its Gly-Pro scar is a GID4 Pro/N-degron).",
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
        // 1. Met-Gly-Ala-Leu (MAP cleaved 97% -> Timms 2019 CRL2^{ZYG11B/ZER1} Gly/N-degron in eukaryotes)
        let mg = evaluate_n_degron_audit(&[Residue::M, Residue::G, Residue::A, Residue::L]);
        assert_eq!(mg.first_residue, 'M');
        assert_eq!(mg.penultimate_residue, 'G');
        assert_eq!(mg.map_excision_probability_pct, 97);
        assert_eq!(mg.map_outcome, MapExcisionOutcome::Cleaved);
        assert_eq!(mg.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            mg.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingTertiary
        );
        assert_eq!(mg.eukaryotic_direct.pathway, NDegronPathway::EukCrl2Glycine);
        assert!(mg.eukaryotic_direct.tier.is_destabilizing());
        assert!(!mg.eukaryotic_direct.tier.is_primary_or_secondary());
        assert!(mg.tev_3c_gly_ser_scar_rescues);
        assert!(
            !mg.recommendation
                .as_deref()
                .unwrap_or("")
                .contains("ENLYFQ|G")
        );
        assert!(
            !mg.recommendation
                .as_deref()
                .unwrap_or("")
                .contains("Met-Gly")
        );

        // 1b. Met-Gly-Asp-Leu (Yan et al. 2021 Mol. Cell acidic P2' shielding -> Stabilizing)
        let mgd = evaluate_n_degron_audit(&[Residue::M, Residue::G, Residue::D, Residue::L]);
        assert_eq!(
            mgd.eukaryotic_direct.tier,
            NDegronStabilityTier::Stabilizing
        );
        assert_eq!(
            mgd.eukaryotic_direct.pathway,
            NDegronPathway::EukCrl2Glycine
        );
        assert!(!mgd.tev_3c_gly_ser_scar_rescues);

        // 2. Met-Pro-Gly-Leu-Trp (Dong 2018 crystal ligand PGLW -> GID4 P1'=Pro degron)
        let mp =
            evaluate_n_degron_audit(&[Residue::M, Residue::P, Residue::G, Residue::L, Residue::W]);
        assert_eq!(mp.map_outcome, MapExcisionOutcome::Cleaved);
        assert_eq!(mp.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            mp.eukaryotic_direct.tier,
            NDegronStabilityTier::Gid4ProlineDegron
        );

        // 2b. Met-Pro-Lys-Arg-Phe & Met-Pro-Gly-Gly-Trp (non-Dong 2018 P2/P3 -> Stabilizing on both direct & flush)
        for non_gid4 in [
            [Residue::M, Residue::P, Residue::K, Residue::R, Residue::F],
            [Residue::M, Residue::P, Residue::G, Residue::G, Residue::W],
            [Residue::M, Residue::P, Residue::G, Residue::D, Residue::W],
            [Residue::M, Residue::P, Residue::G, Residue::P, Residue::W],
        ] {
            let audit = evaluate_n_degron_audit(&non_gid4);
            assert_eq!(
                audit.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
            assert_eq!(
                audit.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::Stabilizing
            );
            assert!(!audit.tev_3c_gly_ser_scar_rescues);
        }

        // 3. Met-Leu (MAP retained 8% -> Ac-Met-Leu NatC/UBR1 primary hydrophobic in eukaryotes)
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

        // 4. Cropped domain starting with Arg (NotMetInitiated -> Secondary Aat in E. coli, Primary Type-1 in eukaryotes)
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
    fn test_single_residue_and_met_cys_and_frottin_p2_pro_inhibition() {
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
        let mc_rec = mc.recommendation.as_deref().unwrap_or("");
        assert!(mc_rec.contains("destabilizing in eukaryotes"));
        assert!(!mc_rec.contains("stabilizing 'C' in both"));
        assert!(!mc_rec.contains("TEV/3C"));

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
    }

    #[test]
    fn test_frottin_p2_pro_inhibition_and_gid4_p2_prime() {
        // Chen (2017) P2'=Pro GID4 Pro/N-degron on MAP-cleaved Met-[G, A, S, P]-Pro (partial MAP per Frottin 2006)
        for p1 in [Residue::G, Residue::A, Residue::S, Residue::P] {
            let m_x_p = evaluate_n_degron_audit(&[Residue::M, p1, Residue::P, Residue::A]);
            assert_eq!(m_x_p.map_outcome, MapExcisionOutcome::Partial);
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
            assert!(
                !m_x_p
                    .recommendation
                    .as_deref()
                    .unwrap_or("")
                    .contains("TEV/3C")
            );
        }

        // Frottin (2006) P2'=Pro inhibition of MetAP on Met-Val-Pro / Met-Thr-Pro:
        // Direct expression retains Met1 (ContextDependentAcOrGastc); flush SUMO exposes V-P/T-P (GID4).
        for p1 in [Residue::T, Residue::V] {
            let m_tv_p = evaluate_n_degron_audit(&[Residue::M, p1, Residue::P, Residue::A]);
            assert_eq!(m_tv_p.map_outcome, MapExcisionOutcome::Retained);
            assert_eq!(m_tv_p.map_excision_probability_pct, 10);
            assert_eq!(
                m_tv_p.eukaryotic_direct.tier,
                NDegronStabilityTier::ContextDependentAcOrGastc
            );
            assert_eq!(
                m_tv_p.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::Gid4ProlineDegron
            );
            assert!(m_tv_p.tev_3c_gly_ser_scar_rescues);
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
        assert!(
            !gp_scar
                .recommendation
                .as_deref()
                .unwrap_or("")
                .contains("TEV/3C")
        );

        // Precedence: Met-Cys-Pro -> exposed Nt-Cys (ADO/ATE1 tertiary) takes precedence over P2'=Pro
        let mcp = evaluate_n_degron_audit(&[Residue::M, Residue::C, Residue::P, Residue::A]);
        assert_eq!(mcp.map_outcome, MapExcisionOutcome::Partial);
        assert_eq!(
            mcp.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingTertiary
        );
        assert_eq!(
            mcp.eukaryotic_direct.pathway,
            NDegronPathway::EukAdoCysOxidationTertiary
        );

        // 2-aa Met-Ser -> NatA high-efficiency Stabilizing
        let ms_short = evaluate_n_degron_audit(&[Residue::M, Residue::S]);
        assert_eq!(
            ms_short.eukaryotic_direct.tier,
            NDegronStabilityTier::Stabilizing
        );
    }

    #[test]
    fn test_retained_met_basic_vs_natb_and_truncated_met_pro_non_contradiction() {
        // Met-Arg / Met-Lys: Timms (2019) unacetylated Met-basic destabilizing tertiary in eukaryotes
        // (distinct from NatB-stabilized Met-D/E/N/Q and never misattributed to bulky/hydrophobic UBR/NatC).
        for (p1, p1_ch) in [(Residue::R, 'R'), (Residue::K, 'K')] {
            let audit = evaluate_n_degron_audit(&[Residue::M, p1, Residue::A, Residue::L]);
            assert_eq!(audit.map_outcome, MapExcisionOutcome::Retained);
            assert_eq!(
                audit.eukaryotic_direct.tier,
                NDegronStabilityTier::DestabilizingTertiary
            );
            assert_eq!(
                audit.eukaryotic_direct.pathway,
                NDegronPathway::EukUbrType1Basic
            );
            assert!(audit.eukaryotic_direct.tier.is_destabilizing());
            assert!(!audit.eukaryotic_direct.tier.is_primary_or_secondary());
            assert!(audit.ecoli_post_sumo_flush.tier.is_destabilizing());
            let audit_rec = audit.recommendation.as_deref().unwrap_or("");
            assert!(
                !audit_rec.contains("UBR/NatC") && !audit_rec.contains("bulky/hydrophobic"),
                "Met-{p1_ch} must NOT blame bulky/hydrophobic UBR/NatC: {audit_rec}"
            );
            assert!(
                audit_rec.contains("Met-basic") && audit_rec.contains("NatB/NatC"),
                "Met-{p1_ch} must cite unacetylated Met-basic escaping NatB/NatC: {audit_rec}"
            );
        }

        // NatB-stabilized Met-D/E/N/Q -> Stabilizing on direct expression
        for p1 in [Residue::D, Residue::E, Residue::N, Residue::Q] {
            let audit = evaluate_n_degron_audit(&[Residue::M, p1, Residue::A, Residue::L]);
            assert_eq!(audit.map_outcome, MapExcisionOutcome::Retained);
            assert_eq!(
                audit.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
            assert_eq!(audit.eukaryotic_direct.pathway, NDegronPathway::Stable);
        }

        // Truncated 2-3 aa Met-Pro / Met-Pro-Gly: direct abstains on incomplete Dong pocket,
        // flush SUMO conservatively flags GID4, and recommendation must NOT claim unconditional stability.
        for short_mp in [
            &[Residue::M, Residue::P][..],
            &[Residue::M, Residue::P, Residue::G][..],
        ] {
            let audit = evaluate_n_degron_audit(short_mp);
            assert_eq!(
                audit.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
            assert_eq!(
                audit.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::Gid4ProlineDegron
            );
            assert!(audit.tev_3c_gly_ser_scar_rescues);
            let short_rec = audit.recommendation.as_deref().unwrap_or("");
            assert!(
                !short_rec.contains("exposing stabilizing 'P'"),
                "Truncated Met-Pro recommendation must not contradict post-SUMO GID4 flag: {short_rec}"
            );
        }

        // Met-Ile: MAP retained, eukaryotic_direct is destabilizing (UBR/NatC Met-Φ), while
        // ecoli_post_sumo_flush is stabilizing (> 10 h) — must NOT claim flush SUMO is destabilizing in E. coli.
        let mi = evaluate_n_degron_audit(&[Residue::M, Residue::I, Residue::A, Residue::L]);
        assert_eq!(mi.map_outcome, MapExcisionOutcome::Retained);
        assert!(mi.eukaryotic_direct.tier.is_destabilizing());
        assert!(!mi.ecoli_post_sumo_flush.tier.is_destabilizing());
        let mi_rec = mi.recommendation.as_deref().unwrap_or("");
        assert!(mi_rec.contains("triggers eukaryotic UBR/NatC degradation"));
        assert!(!mi_rec.contains("flush SUMO cleavage exposes destabilizing"));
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
    fn single_source_prose_forbids_hrv3c_gly_self_rescue_and_1aa_spacer_on_proline_degrons() {
        // 1. P1'=Pro (P*50 uninitiated & post-cleavage)
        let p_audit = evaluate_n_degron_audit(&[Residue::P, Residue::P, Residue::A, Residue::L]);
        assert!(p_audit.is_p1_prime_proline_degron());
        assert!(!p_audit.is_p2_prime_proline_degron());
        let p_msg = p_audit.format_uninitiated_risk_message();
        assert!(
            p_msg.contains("ENLYFQ|SA")
                && p_msg.contains("Met-Ala-Ala")
                && !p_msg.contains("ENLYFQ|GS")
        );
        assert!(!p_msg.contains("use TEV/HRV-3C") && p_msg.contains("avoid"));
        let p_rem = p_audit.format_cleaved_neo_nterm_remediation(Some("WELQut (WELQ↓X)"));
        assert!(
            p_rem.contains("2-aa Ser-Ala spacer")
                && p_rem.contains("ENLYFQ|SA")
                && !p_rem.contains("ENLYFQ|GS")
        );
        assert!(!p_rem.contains("Insert a stabilizing Gly, Ser, or Ala spacer"));

        // 2. P2'=Pro (G-P post-HRV-3C scar)
        let gp_audit = evaluate_n_degron_audit(&[Residue::G, Residue::P, Residue::A, Residue::L]);
        assert!(!gp_audit.is_p1_prime_proline_degron());
        assert!(gp_audit.is_p2_prime_proline_degron());
        let gp_msg = gp_audit.format_uninitiated_risk_message();
        assert!(
            gp_msg.contains("P2'=Pro")
                && gp_msg.contains("P3'")
                && gp_msg.contains("ENLYFQ|S or ENLYFQ|A")
                && !gp_msg.contains("ENLYFQ|G")
        );
        let gp_rem = gp_audit.format_cleaved_neo_nterm_remediation(Some("HRV-3C (LEVLFQ↓GP)"));
        assert!(
            gp_rem.contains("TEV")
                && gp_rem.contains("ENLYFQ|S or ENLYFQ|A")
                && gp_rem.contains("avoid HRV-3C")
        );

        // Self-consistency (INV-6): every recommended eukaryotic TEV scar (`S`, `A`, `SA-P`)
        // evaluates as `Stabilizing` in BOTH E. coli and eukaryotes (unlike `ENLYFQ|GS` -> `G-S-P`,
        // which triggers CRL2 Gly/N-degron!).
        for scar in [
            &[Residue::S, Residue::A, Residue::P, Residue::A][..],
            &[Residue::S, Residue::A, Residue::L, Residue::V][..],
            &[Residue::A, Residue::A, Residue::L, Residue::V][..],
        ] {
            let check = evaluate_n_degron_audit(scar);
            assert_eq!(check.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
            assert_eq!(
                check.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
        }
        let gs_scar = evaluate_n_degron_audit(&[Residue::G, Residue::S, Residue::P, Residue::A]);
        assert!(gs_scar.is_glycine_n_degron());

        // 3. Gly/N-degron (G-A-L uninitiated & post-cleavage): must NEVER recommend Gly / Met-Gly / ENLYFQ|G
        let g_audit = evaluate_n_degron_audit(&[Residue::G, Residue::A, Residue::L, Residue::V]);
        assert!(g_audit.is_glycine_n_degron());
        let g_msg = g_audit.format_uninitiated_risk_message();
        assert!(
            g_msg.contains("ENLYFQ|S") && !g_msg.contains("ENLYFQ|G") && !g_msg.contains("Met-Gly"),
            "Gly/N-degron uninitiated prose must not recommend Gly rescue: {g_msg}"
        );
        let g_rem = g_audit.format_cleaved_neo_nterm_remediation(Some("TEV (ENLYFQ↓G)"));
        assert!(
            g_rem.contains("ENLYFQ|S")
                && !g_rem.contains("stabilizing Gly, Ser, or Ala spacer")
                && g_rem.contains("avoid HRV-3C"),
            "Gly/N-degron cleaved remediation must recommend Ser/Ala (ENLYFQ|S), not Gly: {g_rem}"
        );

        // 4. Arg/N-end primary (F-A-L)
        let f_audit = evaluate_n_degron_audit(&[Residue::F, Residue::A, Residue::L]);
        assert!(!f_audit.is_p1_prime_proline_degron());
        assert!(!f_audit.is_p2_prime_proline_degron());
        assert!(!f_audit.is_glycine_n_degron());
        let f_msg = f_audit.format_uninitiated_risk_message();
        assert!(f_msg.contains("avoid HRV-3C") && !f_msg.contains("use TEV/HRV-3C"));
        let f_rem = f_audit.format_cleaved_neo_nterm_remediation(Some("TEV (ENLYFQ↓X)"));
        assert!(
            f_rem.contains("Ser or Ala spacer")
                && f_rem.contains("ENLYFQ|S or ENLYFQ|A")
                && !f_rem.contains("Gly, Ser, or Ala spacer")
                && f_rem.contains("TEV")
                && f_rem.contains("avoid HRV-3C")
        );
        let f_rem_ecoli = f_audit.format_cleaved_neo_nterm_remediation_for_host(
            Some("TEV (ENLYFQ↓X)"),
            EffectiveExpressionHost::EColi,
        );
        assert!(f_rem_ecoli.contains("ENLYFQ|S or ENLYFQ|G"));
    }
}
