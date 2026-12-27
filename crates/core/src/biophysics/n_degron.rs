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

/// Host Methionine Aminopeptidase (`MetAP`) enzyme complement governing co-translational `Met1`
/// excision (`size_of::<Option<MapEnzymeSystem>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
///
/// Eukaryotes express both `MetAP1` and `MetAP2` (where `MetAP2`'s wider active-site pocket
/// efficiently cleaves `Met-Val` and `Met-Thr` at `>= 90%` when `P2' != Pro`; Frottin et al.,
/// *Mol. Cell. Proteomics* 2006; Xiao et al., *Biochemistry* 2010), whereas prokaryotic *E. coli*
/// expresses only bacterial `MAP1` (`Met-Thr` 80% / `Met-Val` 75% partial excision; Hirel et al.,
/// *PNAS* 1989).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MapEnzymeSystem {
    /// Eukaryotic `MetAP1 + MetAP2` (`Mammalian`, `Insect`, `Yeast`, and eukaryotic default).
    EukaryoticMetAp1And2 = 1,
    /// Prokaryotic *E. coli* `MAP1` only (`EffectiveExpressionHost::EColi`).
    ProkaryoticEcoliMap1 = 2,
}

const _: () = assert!(core::mem::size_of::<MapEnzymeSystem>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MapEnzymeSystem>>() == 1);

impl MapEnzymeSystem {
    /// Resolves the active `MetAP` enzyme complement for `host`.
    #[inline]
    #[must_use]
    pub const fn from_host(host: EffectiveExpressionHost) -> Self {
        match host {
            EffectiveExpressionHost::EColi => Self::ProkaryoticEcoliMap1,
            EffectiveExpressionHost::Mammalian
            | EffectiveExpressionHost::Insect
            | EffectiveExpressionHost::Yeast
            | EffectiveExpressionHost::Unspecified => Self::EukaryoticMetAp1And2,
        }
    }
}

/// Evaluation regime governing eukaryotic `GID4` `Pro/N-degron` pocket specificity
/// (`size_of::<Option<Gid4ContextMode>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Gid4ContextMode {
    /// Co-translational `Met1`-initiated expression (and full-context `len >= 4` post-SUMO flush
    /// of `Met1`-initiated constructs): human `GID4` strict `Pro1` S2/S3 pocket per Dong et al.
    /// (*Nat. Chem. Biol.* 2018, `PMC5910212`; does not recognize `P2' = Pro`).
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
    /// Exposed bulky hydrophobic `L, F, W, Y, I` directly bound by `UBR1`/`UBR2` Type-2 pocket.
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
    /// Human `M-[A, S, G]-P` `NatA` X-P acetylation blockade (Goetze et al., 2009) exposing
    /// unmodified `Nt-Ala`/`Nt-Ser`/`Nt-Gly` to `CRL2^{ZER1/ZYG11B}` `GASTC/N-degron` turnover
    /// (Li et al., *Nat. Commun.* 2022; Varshavsky, *PNAS* 2024).
    NatAXpBlockadeGastcDegron = 15,
    /// *S. cerevisiae* N-terminal `Cys` (yeast lacks `ADO` Cys dioxygenase; stabilizing per
    /// Masson et al., *Science* 2019; Varshavsky, *PNAS* 2024).
    YeastStabilizedCys = 16,
    /// *S. cerevisiae* non-`GID4` N-terminal `Gly` (yeast lacks metazoan `CRL2^{ZYG11B/ZER1}`
    /// substrate receptors; stabilizing $t_{1/2} > 20\text{ h}$ per Varshavsky, *PNAS* 2024).
    YeastStabilizedGly = 17,
    /// Native retained `Met-[L, F, W, Y, I]` (`Met-Φ`): co-translationally acetylated by `NatC` on
    /// ~60–80% of folded eukaryotic proteins (`Ac-Met-Φ` conditional `Ac/N-degron`, long-lived when
    /// sterically shielded; unacetylated/unstructured fraction remains sensitive to `UBR1`/`UBR2`,
    /// Kim et al., *Cell* 2014; Aksnes et al., 2016; Varshavsky, *PNAS* 2024).
    RetainedMetHydrophobicNatC = 18,
}

const _: () = assert!(core::mem::size_of::<NDegronRecognitionRule>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NDegronRecognitionRule>>() == 1);

impl NDegronRecognitionRule {
    #[inline]
    #[must_use]
    pub const fn to_outcome(self, exposed_n_terminus: char) -> HostNDegronOutcomeDto {
        use NDegronPathway as P;
        use NDegronStabilityTier as T;
        let (tier, pathway, estimated_half_life) = match self {
            Self::UbrType1Basic => (T::DestabilizingPrimary, P::EukUbrType1Basic, "2-10 min"),
            Self::UbrType2Hydrophobic => (
                T::DestabilizingPrimary,
                P::EukUbrType2Hydrophobic,
                "2-30 min",
            ),
            Self::Ate1Secondary => (T::DestabilizingSecondary, P::EukAte1Secondary, "3-45 min"),
            Self::NtAmidaseTertiary => (
                T::DestabilizingTertiary,
                P::EukNtAmidaseTertiary,
                "10-60 min",
            ),
            Self::AdoCysOxidationTertiary => (
                T::DestabilizingTertiary,
                P::EukAdoCysOxidationTertiary,
                "10-60 min (ADO/ATE1)",
            ),
            Self::Gid4ProlineP1Prime => (
                T::Gid4ProlineDegron,
                P::EukGid4Proline,
                "15-120 min (GID4 P1'=Pro)",
            ),
            Self::Gid4ProlineP2Prime => (
                T::Gid4ProlineDegron,
                P::EukGid4Proline,
                "15-120 min (GID4 P2'=Pro)",
            ),
            Self::Crl2GlycineDegron => (
                T::DestabilizingTertiary,
                P::EukCrl2Glycine,
                "30-120 min (CRL2^ZYG11B/ZER1)",
            ),
            Self::Crl2GlycineAcidicShielded => (
                T::Stabilizing,
                P::EukCrl2Glycine,
                "> 20 h (acidic P2' CRL2-shielded)",
            ),
            Self::RetainedMetBasicUnacetylated => (
                T::DestabilizingTertiary,
                P::EukUnacetylatedMetBasic,
                "30-120 min (unacetylated Met-basic)",
            ),
            Self::NatBStabilizedMet => (
                T::Stabilizing,
                P::EukAcNDegron,
                "> 20 h (NatB-acetylated Met1)",
            ),
            Self::NatAHighEfficiencyStabilized => {
                (T::Stabilizing, P::EukAcNDegron, "> 20 h (NatA-acetylated)")
            }
            Self::NatAPartialOrContextDependent => (
                T::ContextDependentAcOrGastc,
                P::EukAcNDegron,
                if exposed_n_terminus == 'M' {
                    "> 20 h (retained Met1)"
                } else {
                    "> 20 h (NatA-partial)"
                },
            ),
            Self::StableUnrecognized => (T::Stabilizing, P::Stable, "> 20 h"),
            Self::NatAXpBlockadeGastcDegron => (
                T::DestabilizingTertiary,
                P::EukCrl2Gastc,
                "30-120 min (NatA X-P blockade / CRL2^ZER1/ZYG11B GASTC)",
            ),
            Self::YeastStabilizedCys => (
                T::Stabilizing,
                P::Stable,
                "> 20 h (S. cerevisiae lacks ADO)",
            ),
            Self::YeastStabilizedGly => (
                T::Stabilizing,
                P::Stable,
                "> 20 h (S. cerevisiae lacks CRL2^ZYG11B/ZER1)",
            ),
            Self::RetainedMetHydrophobicNatC => (
                T::ContextDependentAcOrGastc,
                P::EukAcNDegron,
                "> 20 h if folded (NatC Ac-Met-Phi; conditional if unstructured)",
            ),
        };
        HostNDegronOutcomeDto {
            exposed_n_terminus,
            tier,
            pathway,
            estimated_half_life,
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
    /// `UBR1`/`UBR2` Type-1 exposed basic (`R, K, H`) / Type-2 exposed bulky hydrophobic (`L, F, W, Y, I`,
    /// $t_{1/2} \approx 2\text{--}30\text{ min}$).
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
    /// Eukaryotic `UBR1`/`UBR2` Type-1 basic binding pocket recognizing exposed N-terminal `R, K, H`.
    EukUbrType1Basic,
    /// Eukaryotic `UBR1`/`UBR2` Type-2 bulky hydrophobic pocket recognizing exposed N-terminal `L, F, W, Y, I`.
    EukUbrType2Hydrophobic,
    /// Eukaryotic unacetylated retained `Met-[R, K]` escaping `NatB`/`NatC` acetylation
    /// (non-Type-1 quality control; Timms et al., *Science* 2019; Aksnes et al., 2016; Varshavsky, *PNAS* 2024).
    EukUnacetylatedMetBasic,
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
    /// Mammalian `NatA` `X-P` acetylation blockade (Goetze et al., 2009) exposing unacetylated
    /// `Nt-[A, S, G]` to `CRL2^{ZER1/ZYG11B}` `GASTC/N-degron` turnover (Li et al., 2022; Varshavsky, 2024).
    EukCrl2Gastc,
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
    /// Returns `true` iff `ch` is one of the 13 canonical Varshavsky (2024) primary/secondary/tertiary
    /// Arg/N-degron destabilizing N-terminal residues (`R, K, H, L, F, W, Y, I, D, E, N, Q, C`).
    #[inline]
    #[must_use]
    pub const fn is_varshavsky_arg_n_degron_char(ch: char) -> bool {
        matches!(
            ch,
            'R' | 'K' | 'H' | 'L' | 'F' | 'W' | 'Y' | 'I' | 'D' | 'E' | 'N' | 'Q' | 'C'
        )
    }

    /// Returns `true` iff bare initiator `Met1` prepending remains unconditionally destabilizing in
    /// eukaryotes (retaining unacetylated `Met-[R, K]` or undergoing `MAP` excision to re-expose
    /// `Cys`/`Gly` or `Pro`; retained `Met-[L, F, W, Y, I]` is NatC-modulated conditional
    /// `ContextDependentAcOrGastc` rather than unconditionally destabilizing when folded;
    /// `INV-MISSING-MET-NDEGRON-RECONCILE-4`, `INV-W1C-NDEGRON-HOST-FIDELITY-5`).
    #[inline]
    #[must_use]
    pub const fn is_eukaryotic_bare_met_destabilized(first_res: char, nd: Option<&Self>) -> bool {
        if matches!(first_res, 'R' | 'K' | 'C' | 'P' | 'G') {
            return true;
        }
        match nd {
            Some(n) => {
                n.is_p1_prime_proline_degron()
                    || n.is_p2_prime_proline_degron()
                    || n.is_glycine_n_degron()
                    || n.is_gastc_xp_degron()
            }
            None => false,
        }
    }

    /// Returns `true` iff direct expression exposes a destabilizing N-degron in either *E. coli*
    /// or eukaryotic hosts.
    #[inline]
    #[must_use]
    pub const fn is_direct_destabilizing(&self) -> bool {
        self.ecoli_direct.tier.is_destabilizing() || self.eukaryotic_direct.tier.is_destabilizing()
    }

    /// Returns `true` iff direct expression exposes a destabilizing N-degron in `host`
    /// (`EColi` -> bacterial `ClpS/Aat` only; `Yeast` -> eukaryotic pathways excluding metazoan
    /// `ADO` Cys oxidation and `CRL2^{ZYG11B/ZER1}` `Gly/N-degron` since *S. cerevisiae* lacks
    /// both; `Mammalian | Insect` -> full metazoan eukaryotic pathways; `Unspecified` -> union).
    #[inline]
    #[must_use]
    pub const fn is_direct_destabilizing_for_host(&self, host: EffectiveExpressionHost) -> bool {
        match host {
            EffectiveExpressionHost::EColi => self.ecoli_direct.tier.is_destabilizing(),
            EffectiveExpressionHost::Yeast => {
                self.eukaryotic_direct.tier.is_destabilizing()
                    && self.eukaryotic_direct.pathway as u8
                        != NDegronPathway::EukAdoCysOxidationTertiary as u8
                    && self.eukaryotic_direct.pathway as u8 != NDegronPathway::EukCrl2Glycine as u8
            }
            EffectiveExpressionHost::Mammalian | EffectiveExpressionHost::Insect => {
                self.eukaryotic_direct.tier.is_destabilizing()
            }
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
                if self.is_direct_destabilizing_for_host(host) {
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

    /// Returns `true` iff this construct exposes an active destabilizing mammalian `NatA` `X-P`
    /// acetylation-blockade / `CRL2^{ZER1/ZYG11B}` `GASTC/N-degron` directly (`M-[A, S, G]-P`;
    /// Varshavsky, *PNAS* 2024).
    #[inline]
    #[must_use]
    pub const fn is_gastc_xp_degron(&self) -> bool {
        self.eukaryotic_direct.pathway as u8 == NDegronPathway::EukCrl2Gastc as u8
            && self.eukaryotic_direct.tier.is_destabilizing()
    }

    /// Host-projected eukaryotic half-life label: projects host-agnostic `EukCrl2Gastc` (`M-[A,S,G]-P`)
    /// onto *S. cerevisiae* `GID4 P2'=Pro` (`15-120 min (GID4 P2'=Pro)`) and `EukCrl2Glycine` onto
    /// yeast-stabilized `Nt-Gly` (`> 20 h`) since yeast lacks metazoan `CRL2^{ZER1/ZYG11B}`
    /// (`Chen et al., 2017`; `Varshavsky, 2024`; `INV-W1C-NDEGRON-HOST-FIDELITY-5`).
    #[inline]
    #[must_use]
    const fn effective_eukaryotic_half_life(&self, host: EffectiveExpressionHost) -> &'static str {
        if host as u8 == EffectiveExpressionHost::Yeast as u8 {
            if self.is_gastc_xp_degron() {
                "15-120 min (GID4 P2'=Pro)"
            } else if self.eukaryotic_direct.pathway as u8 == NDegronPathway::EukCrl2Glycine as u8 {
                "> 20 h (S. cerevisiae lacks CRL2^ZYG11B/ZER1)"
            } else {
                self.eukaryotic_direct.estimated_half_life
            }
        } else {
            self.eukaryotic_direct.estimated_half_life
        }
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
        let yeast_gastc_as_gid4 =
            host == EffectiveExpressionHost::Yeast && self.is_gastc_xp_degron();
        let euk_t = self.effective_eukaryotic_half_life(host);
        let ch = self.first_residue;
        let pen = self.penultimate_residue;
        if host.is_ecoli() {
            return format!(
                "Uninitiated cropped insert begins with bacterial ClpS/Aat destabilizing residue '{ch}{pen}' (E. coli t1/2: {ecoli_t}); verify initiator Met or N-terminal cleavage compatibility for E. coli expression."
            );
        }
        let hl_clause = if host.is_eukaryotic() {
            format!("{} eukaryotic t1/2: {euk_t}", host.display_label())
        } else {
            format!("E. coli t1/2: {ecoli_t}, Eukaryotic t1/2: {euk_t}")
        };
        if self.is_p1_prime_proline_degron() {
            format!(
                "Uninitiated cropped insert begins with eukaryotic GID4 P1'=Pro degron '{ch}{pen}' ({hl_clause}); verify initiator Met or N-terminal expression context for the target host."
            )
        } else if self.is_p2_prime_proline_degron() || yeast_gastc_as_gid4 {
            format!(
                "Uninitiated cropped insert begins with eukaryotic GID4 P2'=Pro degron '{ch}{pen}' ({hl_clause}); verify initiator Met or N-terminal expression context for the target host."
            )
        } else if self.is_glycine_n_degron() {
            if host == EffectiveExpressionHost::Yeast {
                format!(
                    "Uninitiated cropped insert begins with stabilizing N-terminal Gly '{ch}{pen}' in S. cerevisiae ({hl_clause}); verify initiator Met for untagged translation."
                )
            } else {
                format!(
                    "Uninitiated cropped insert begins with eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron '{ch}{pen}' ({hl_clause}); verify initiator Met or N-terminal expression context for the target host."
                )
            }
        } else if self.is_gastc_xp_degron() {
            format!(
                "Uninitiated cropped insert begins with NatA X-P blockade / CRL2^ZER1/ZYG11B GASTC/N-degron '{ch}{pen}' ({hl_clause}); verify initiator Met or N-terminal expression context for the target host."
            )
        } else {
            format!(
                "Uninitiated cropped insert begins with destabilizing residue '{ch}{pen}' ({hl_clause}); verify initiator Met or N-terminal expression context for the target host."
            )
        }
    }

    /// Formats non-prescriptive remediation for a post-cleavage neo-N-terminus, reporting
    /// exact cut-site / N-degron stability compatibility without emitting fragile protease-spacer
    /// sequence rewrites.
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
                || "the N-terminal cleavage site".to_owned(),
                |p| format!("the detected {p} cleavage site"),
            );
        if host.is_ecoli() {
            return format!(
                "Neo-N-terminus '{}' exposed at {site_label} is ClpS/Aat-destabilizing if generated in vivo; benign for standard in vitro post-purification tag removal, or choose a host-compatible P1' residue/cleavage system if cleaved intracellularly.",
                self.first_residue
            );
        }
        let yeast_gastc_as_gid4 =
            host == EffectiveExpressionHost::Yeast && self.is_gastc_xp_degron();
        if self.is_p1_prime_proline_degron()
            || self.is_p2_prime_proline_degron()
            || yeast_gastc_as_gid4
        {
            format!(
                "Neo-N-terminus '{}{}' exposed at {site_label} matches a eukaryotic GID4 Pro/N-degron if generated in vivo; benign for standard in vitro post-purification tag removal, or select a compatible cleavage junction if cleaved intracellularly.",
                self.first_residue, self.penultimate_residue
            )
        } else if self.is_glycine_n_degron() {
            if host == EffectiveExpressionHost::Yeast {
                format!(
                    "Neo-N-terminus '{}{}' exposed at {site_label} is stabilizing in S. cerevisiae (yeast lacks metazoan ZYG11B/ZER1; > 20 h).",
                    self.first_residue, self.penultimate_residue
                )
            } else {
                format!(
                    "Neo-N-terminus '{}{}' exposed at {site_label} matches a eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron if generated in vivo; benign for standard in vitro post-purification tag removal, or verify N-terminal stability if cleaved intracellularly.",
                    self.first_residue, self.penultimate_residue
                )
            }
        } else if self.is_gastc_xp_degron() {
            format!(
                "Neo-N-terminus '{}{}' exposed at {site_label} blocks NatA acetylation and triggers CRL2^ZER1/ZYG11B GASTC/N-degron turnover if generated in vivo; benign for standard in vitro post-purification tag removal, or verify N-terminal stability if cleaved intracellularly.",
                self.first_residue, self.penultimate_residue
            )
        } else {
            format!(
                "Neo-N-terminus '{}' exposed at {site_label} triggers Arg/N-end rule turnover if generated in vivo; benign for standard in vitro post-purification tag removal, or select a host-compatible cleavage junction if cleaved intracellularly.",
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
                "Exposed bacterial N-terminus '{}' triggers E. coli ClpS/Aat turnover ({ecoli_t}); prepend a stabilizing initiator Met context or verify N-terminal cleavage compatibility for E. coli expression.",
                self.ecoli_direct.exposed_n_terminus
            ));
        }
        let host_lbl = host.display_label();
        if host == EffectiveExpressionHost::Yeast
            && matches!(
                self.eukaryotic_direct.pathway,
                NDegronPathway::EukAdoCysOxidationTertiary | NDegronPathway::EukCrl2Glycine
            )
        {
            return None;
        }
        let yeast_gastc_as_gid4 =
            host == EffectiveExpressionHost::Yeast && self.is_gastc_xp_degron();
        let euk_t = self.effective_eukaryotic_half_life(host);
        if self.is_p1_prime_proline_degron() {
            Some(format!(
                "Exposed P1'=Pro triggers {host_lbl} eukaryotic GID4 Pro/N-degron turnover ({euk_t}); verify initiator Met or N-terminal expression context for {host_lbl}."
            ))
        } else if self.is_p2_prime_proline_degron() || yeast_gastc_as_gid4 {
            Some(format!(
                "Exposed P2'=Pro triggers {host_lbl} eukaryotic GID4 Pro/N-degron turnover ({euk_t}); verify initiator Met or N-terminal expression context for {host_lbl}."
            ))
        } else if self.is_glycine_n_degron() {
            Some(format!(
                "Exposed N-terminal Gly triggers {host_lbl} eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron turnover ({euk_t}); verify initiator Met or N-terminal expression context for {host_lbl}."
            ))
        } else if self.is_gastc_xp_degron() {
            Some(format!(
                "Exposed '{p1_ch}'-Pro blocks NatA acetylation and triggers {host_lbl} CRL2^ZER1/ZYG11B GASTC/N-degron turnover ({euk_t}); verify initiator Met or N-terminal expression context for {host_lbl}."
            ))
        } else if ch == 'M' && self.map_outcome == MapExcisionOutcome::Retained {
            Some(format!(
                "Retained Met-'{p1_ch}' triggers {host_lbl} eukaryotic N-degron turnover ({euk_t}); verify P2 residue compatibility for {host_lbl} expression."
            ))
        } else {
            Some(format!(
                "Exposed N-terminus '{}' triggers {host_lbl} eukaryotic UBR/ATE1 N-degron turnover ({euk_t}); verify initiator Met or N-terminal expression context for {host_lbl}.",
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

/// Returns `(map_probability_pct, MapExcisionOutcome)` for initiator `Met1` given `P1'`, optional
/// `P2'` steric context, and host [`MapEnzymeSystem`] (`EukaryoticMetAp1And2` per Frottin et al.,
/// *Mol. Cell. Proteomics* 2006 & Xiao et al., *Biochemistry* 2010 vs. `ProkaryoticEcoliMap1` per
/// Hirel et al., *PNAS* 1989 & Frottin et al., 2006).
#[inline]
#[must_use]
pub const fn map_excision_for_host_context(
    ctx: MapCleavageContext,
    enzyme: MapEnzymeSystem,
) -> (u8, MapExcisionOutcome) {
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
        Residue::T => match enzyme {
            MapEnzymeSystem::EukaryoticMetAp1And2 => (92, MapExcisionOutcome::Cleaved),
            MapEnzymeSystem::ProkaryoticEcoliMap1 => (80, MapExcisionOutcome::Partial),
        },
        Residue::V => match enzyme {
            MapEnzymeSystem::EukaryoticMetAp1And2 => (90, MapExcisionOutcome::Cleaved),
            MapEnzymeSystem::ProkaryoticEcoliMap1 => (75, MapExcisionOutcome::Partial),
        },
        Residue::D => (12, MapExcisionOutcome::Retained),
        Residue::N => (10, MapExcisionOutcome::Retained),
        Residue::L => (8, MapExcisionOutcome::Retained),
        Residue::I => (5, MapExcisionOutcome::Retained),
        Residue::M => (2, MapExcisionOutcome::Retained),
        _ => (0, MapExcisionOutcome::Retained),
    }
}

/// Returns `(map_probability_pct, MapExcisionOutcome)` for initiator `Met1` under the eukaryotic
/// `MetAP1 + MetAP2` default ([`MapEnzymeSystem::EukaryoticMetAp1And2`]).
#[inline]
#[must_use]
pub const fn map_excision_for_context(ctx: MapCleavageContext) -> (u8, MapExcisionOutcome) {
    map_excision_for_host_context(ctx, MapEnzymeSystem::EukaryoticMetAp1And2)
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
            // Check P1'=Pro strictly BEFORE P2'=Pro so `Met-Pro-Pro-*` classifies deterministically
            // as `P1PrimePro` (matching `is_p1_prime_proline_degron()` with zero DTO contradiction).
            if matches!(exposed, Residue::P) {
                if matches!(mature_p2, Some(Residue::P)) {
                    return Gid4ProlineMotifMatch::P1PrimePro;
                }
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
                return Gid4ProlineMotifMatch::None;
            }
            // Dong et al. (2018) *Nat. Chem. Biol.* 14:466–473 (`PMC5910212`): human GID4 strictly
            // requires N-terminal `Pro1` (`exposed == Residue::P`) buried in its deep β-barrel
            // pocket and does NOT recognize `P2' = Pro` (`T-P`, `V-P`, etc.; yeast Gid4 allows
            // `P2' = Pro` under `EngineeredNeoNTermBroadChen2017`). Human `Met-[A, S, G]-Pro`
            // destabilization routes via `NatA` X-P blockade / `CRL2^{ZER1/ZYG11B}` in
            // `classify_eukaryotic_exposed_rule_for_host`.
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
/// mature N-terminal `(exposed, mature_p2, mature_p3)` triplet under `gid4_mode` and expression
/// `host` (gating `ADO` Cys oxidation strictly off for `EffectiveExpressionHost::Yeast` and
/// distinguishing human `M-[A, S, G]-P` `NatA` X-P blockade / `CRL2^{ZER1/ZYG11B}` `GASTC/N-degron`
/// from yeast `Gid4` `P2'=Pro`, Varshavsky *PNAS* 2024).
#[inline]
#[must_use]
pub const fn classify_eukaryotic_exposed_rule_for_host(
    exposed: Residue,
    mature_p2: Option<Residue>,
    mature_p3: Option<Residue>,
    gid4_mode: Gid4ContextMode,
    host: EffectiveExpressionHost,
) -> NDegronRecognitionRule {
    let is_yeast = matches!(host, EffectiveExpressionHost::Yeast);
    match exposed {
        Residue::R | Residue::K | Residue::H => NDegronRecognitionRule::UbrType1Basic,
        Residue::L | Residue::F | Residue::W | Residue::Y | Residue::I => {
            NDegronRecognitionRule::UbrType2Hydrophobic
        }
        Residue::D | Residue::E => NDegronRecognitionRule::Ate1Secondary,
        Residue::N | Residue::Q => NDegronRecognitionRule::NtAmidaseTertiary,
        Residue::C => {
            if is_yeast {
                NDegronRecognitionRule::YeastStabilizedCys
            } else {
                NDegronRecognitionRule::AdoCysOxidationTertiary
            }
        }
        _ => {
            // Human/metazoan `Met-[A, S, G]-Pro` under `NativeMetInitiatedHumanDong2018` blocks
            // `NatA` acetylation (Goetze 2009 X-P rule), exposing unmodified `Nt-A/S/G` to
            // `CRL2^{ZER1/ZYG11B}` `GASTC/N-degron` (Li et al. 2022; Varshavsky 2024).
            // In *S. cerevisiae* (`Yeast`), yeast `Gid4` directly recognizes `P2'=Pro` (Chen 2017).
            if matches!(exposed, Residue::A | Residue::S | Residue::G)
                && matches!(mature_p2, Some(Residue::P))
                && matches!(gid4_mode, Gid4ContextMode::NativeMetInitiatedHumanDong2018)
            {
                return if is_yeast {
                    NDegronRecognitionRule::Gid4ProlineP2Prime
                } else {
                    NDegronRecognitionRule::NatAXpBlockadeGastcDegron
                };
            }
            match match_gid4_proline_motif(exposed, mature_p2, mature_p3, gid4_mode) {
                Gid4ProlineMotifMatch::P1PrimePro => NDegronRecognitionRule::Gid4ProlineP1Prime,
                Gid4ProlineMotifMatch::P2PrimePro => NDegronRecognitionRule::Gid4ProlineP2Prime,
                Gid4ProlineMotifMatch::None => match exposed {
                    Residue::G => {
                        if is_yeast {
                            // S. cerevisiae lacks metazoan ZYG11B/ZER1 orthologs: all non-GID4
                            // Nt-Gly motifs (including M-G-A/D/E and TEV ENLYFQ|G) are stabilizing
                            // (> 20 h; Varshavsky, PNAS 2024; INV-W1C-NDEGRON-HOST-FIDELITY-5).
                            NDegronRecognitionRule::YeastStabilizedGly
                        } else if matches!(mature_p2, Some(Residue::D | Residue::E)) {
                            // Timms et al. (2019) Science 365:eaaw4912 CRL2^{ZYG11B/ZER1} Gly/N-degron,
                            // electrostatically repelled by acidic P2' (Asp/Glu) per Yan et al. (2021) Mol. Cell 81:3262.
                            NDegronRecognitionRule::Crl2GlycineAcidicShielded
                        } else {
                            NDegronRecognitionRule::Crl2GlycineDegron
                        }
                    }
                    // Aksnes et al. (2016) NatA efficiency: ~95% acetylated for Ala/Ser vs ~50-70% for Thr/Val.
                    Residue::A | Residue::S => NDegronRecognitionRule::NatAHighEfficiencyStabilized,
                    Residue::T | Residue::V => {
                        NDegronRecognitionRule::NatAPartialOrContextDependent
                    }
                    _ => NDegronRecognitionRule::StableUnrecognized,
                },
            }
        }
    }
}

/// Resolves the canonical peer-reviewed eukaryotic [`NDegronRecognitionRule`] for an exposed
/// mature N-terminal `(exposed, mature_p2, mature_p3)` triplet under `gid4_mode` (mammalian/generic
/// eukaryotic default).
#[inline]
#[must_use]
pub const fn classify_eukaryotic_exposed_rule(
    exposed: Residue,
    mature_p2: Option<Residue>,
    mature_p3: Option<Residue>,
    gid4_mode: Gid4ContextMode,
) -> NDegronRecognitionRule {
    classify_eukaryotic_exposed_rule_for_host(
        exposed,
        mature_p2,
        mature_p3,
        gid4_mode,
        EffectiveExpressionHost::Unspecified,
    )
}

/// Resolves the eukaryotic [`NDegronRecognitionRule`] when initiator `Met1` is retained before `p1_prime`.
#[inline]
#[must_use]
pub const fn classify_eukaryotic_retained_met_rule(p1_prime: Residue) -> NDegronRecognitionRule {
    match p1_prime {
        // Kim et al. (2014) / Aksnes et al. (2016) / Varshavsky (2024): NatC co-translationally
        // acetylates ~60-80% of native folded Met-Phi proteins (`Ac-Met-Phi` conditional Ac/N-degron,
        // long-lived when shielded; only unacetylated/unstructured Met-Phi faces UBR1/2).
        Residue::L | Residue::F | Residue::W | Residue::Y | Residue::I => {
            NDegronRecognitionRule::RetainedMetHydrophobicNatC
        }
        // Timms et al. (2019) / Aksnes et al. (2016): unacetylated basic Met-[R, K] escape NatB/C
        // (non-Type-1 quality control; distinct from exposed UBR1/2 Type-1 basic recognition).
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

fn evaluate_single_residue_n_degron(r0: Residue, host: EffectiveExpressionHost) -> NDegronAuditDto {
    let first_ch = r0.to_char();
    let ecoli = classify_ecoli_exposed_n_terminus(r0);
    let euk = classify_eukaryotic_exposed_rule_for_host(
        r0,
        None,
        None,
        Gid4ContextMode::EngineeredNeoNTermBroadChen2017,
        host,
    )
    .to_outcome(first_ch);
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

/// Evaluates the complete 1D N-Degron & `MAP` excision audit (`E19`) for `residues` in $O(1)$
/// under mammalian/generic eukaryotic defaults.
#[must_use]
pub fn evaluate_n_degron_audit(residues: &[Residue]) -> NDegronAuditDto {
    evaluate_n_degron_audit_for_host(residues, EffectiveExpressionHost::Unspecified)
}

/// Evaluates the complete host-conditioned 1D N-Degron & `MAP` excision audit (`E19`) for
/// `residues` in $O(1)$, gating `ADO` Cys oxidation strictly off for
/// [`EffectiveExpressionHost::Yeast`] and distinguishing mammalian `NatA` `X-P` blockade /
/// `CRL2^{ZER1/ZYG11B}` `GASTC/N-degron` from yeast `Gid4` `P2'=Pro` (Varshavsky, *PNAS* 2024).
#[must_use]
pub fn evaluate_n_degron_audit_for_host(
    residues: &[Residue],
    host: EffectiveExpressionHost,
) -> NDegronAuditDto {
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
        return evaluate_single_residue_n_degron(r0, host);
    };
    let first_ch = r0.to_char();
    let second_ch = r1.to_char();

    if r0 == Residue::M {
        evaluate_met_initiated_n_degron(residues, first_ch, r1, second_ch, host)
    } else {
        let mature_p3 = residues.get(2).copied();
        let ecoli_flush = classify_ecoli_exposed_n_terminus(r0);
        let euk_flush = classify_eukaryotic_exposed_rule_for_host(
            r0,
            Some(r1),
            mature_p3,
            Gid4ContextMode::EngineeredNeoNTermBroadChen2017,
            host,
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
    host: EffectiveExpressionHost,
) -> NDegronAuditDto {
    let mature_p2 = residues.get(2).copied();
    let mature_p3 = residues.get(3).copied();
    let (map_prob, map_outcome) = map_excision_for_host_context(
        MapCleavageContext {
            p1_prime: r1,
            p2_prime: mature_p2,
        },
        MapEnzymeSystem::from_host(host),
    );
    let is_yeast = matches!(host, EffectiveExpressionHost::Yeast);
    let direct_gid4_mode = if is_yeast {
        // S. cerevisiae Gid4 recognizes broad P1'=Pro / P2'=Pro N-degrons (Chen et al., 2017)
        // rather than human Dong (2018) S2/S3 binding constraints (`INV-W1C-NDEGRON-HOST-FIDELITY-5`).
        Gid4ContextMode::EngineeredNeoNTermBroadChen2017
    } else {
        Gid4ContextMode::NativeMetInitiatedHumanDong2018
    };
    let (ecoli_direct, euk_direct) = match map_outcome {
        MapExcisionOutcome::Cleaved | MapExcisionOutcome::Partial => (
            classify_ecoli_exposed_n_terminus(r1),
            classify_eukaryotic_exposed_rule_for_host(
                r1,
                mature_p2,
                mature_p3,
                direct_gid4_mode,
                host,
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

    // Flush SUMO cleavage exposes `r1` with `mature_p2`/`mature_p3`. For metazoan/unspecified hosts
    // with full 4-residue context (`len >= 4`), apply Dong (2018) so identical exposed mature
    // N-termini remain consistent across direct and post-SUMO views; for `Yeast` or truncated
    // `len < 4` inputs, apply broad Chen (2017) `GID4`.
    let flush_gid4_mode = if !is_yeast && mature_p3.is_some() {
        Gid4ContextMode::NativeMetInitiatedHumanDong2018
    } else {
        Gid4ContextMode::EngineeredNeoNTermBroadChen2017
    };
    let ecoli_sumo = classify_ecoli_exposed_n_terminus(r1);
    let euk_sumo =
        classify_eukaryotic_exposed_rule_for_host(r1, mature_p2, mature_p3, flush_gid4_mode, host)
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
            return "Mature N-terminus 'P' is a eukaryotic GID4 Pro/N-degron (stable in E. coli); verify N-terminal expression context if exposed in vivo in eukaryotic hosts.".to_owned();
        }
        return format!(
            "Mature N-terminus '{ch}-P' (P2'=Pro) is a eukaryotic GID4 Pro/N-degron (stable in E. coli); verify N-terminal expression context if exposed in vivo in eukaryotic hosts."
        );
    }
    if audit.is_glycine_n_degron() {
        return format!(
            "Mature N-terminus 'G' is a eukaryotic CRL2^ZYG11B/ZER1 Gly/N-degron (E. coli: {}, Euk: {}); verify N-terminal expression context if exposed in vivo in eukaryotic hosts.",
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        );
    }
    if audit.is_gastc_xp_degron() {
        return format!(
            "Mature N-terminus '{ch}-P' blocks NatA acetylation and triggers mammalian CRL2^ZER1/ZYG11B GASTC/N-degron turnover (E. coli: {}, Euk: {}); verify N-terminal expression context if exposed in vivo.",
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        );
    }
    if audit.ecoli_post_sumo_flush.tier.is_destabilizing()
        || audit.eukaryotic_post_sumo_flush.tier.is_destabilizing()
    {
        return format!(
            "Mature N-terminus '{ch}' is a destabilizing N-degron (E. coli: {}, Euk: {}); verify N-terminal expression context if exposed in vivo.",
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
                "MAP excises Met1 ({map_prob}%) before P1'='P', exposing N-terminal Pro (stable in E. coli, GID4 Pro/N-degron target in eukaryotes)."
            )
        } else {
            format!(
                "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}' with P2'=Pro, exposing Nt-'{p1_ch}'-Pro (stable in E. coli, GID4 Pro/N-degron target in eukaryotes)."
            )
        }
    } else if audit.is_glycine_n_degron() {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='G', exposing unacetylated N-terminal Gly (stable in E. coli: {}, destabilizing CRL2^ZYG11B/ZER1 Gly/N-degron in eukaryotes: {}).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if audit.is_gastc_xp_degron() {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}' with P2'=Pro, blocking NatA acetylation and exposing unacetylated Nt-'{p1_ch}'-Pro (stable in E. coli: {}, CRL2^ZER1/ZYG11B GASTC/N-degron in mammalian hosts: {}).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if ecoli_destab && euk_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing destabilizing '{p1_ch}' in both E. coli ({}) and eukaryotes ({}).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if euk_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing N-terminal '{p1_ch}' (stable in E. coli: {}, destabilizing in eukaryotes: {}).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if ecoli_destab {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}', exposing N-terminal '{p1_ch}' (destabilizing in E. coli: {}, stable in eukaryotes: {}).",
            audit.ecoli_direct.estimated_half_life, audit.eukaryotic_direct.estimated_half_life
        )
    } else if audit.eukaryotic_post_sumo_flush.tier.is_destabilizing() {
        format!(
            "MAP excises Met1 ({map_prob}%) before P1'='{p1_ch}' (direct eukaryotic GID4 4-residue pocket incomplete/unclassified — E. coli: {}, Euk: {}), while flush N-terminal exposure flags '{p1_ch}' as a potential eukaryotic GID4 Pro/N-degron ({}).",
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
    let is_natc_met_phi = matches!(p1_ch, 'L' | 'F' | 'W' | 'Y' | 'I')
        && audit.eukaryotic_direct.tier == NDegronStabilityTier::ContextDependentAcOrGastc;
    if euk_direct_destab
        && audit.eukaryotic_direct.pathway == NDegronPathway::EukUnacetylatedMetBasic
    {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before basic P1'='{p1_ch}': unacetylated Met-'{p1_ch}' escapes NatB/NatC acetylation and triggers eukaryotic Met-basic N-degron turnover ({}; stable in E. coli: {}), and flush N-terminal exposure exposes destabilizing '{p1_ch}' (E. coli: {}, Euk: {}).",
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if is_natc_met_phi && ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before bulky/hydrophobic P1'='{p1_ch}': native Met-'{p1_ch}' is NatC-modulated in eukaryotes (60-80% acetylated Ac-Met-Phi is long-lived when folded, conditional if unstructured; stable in E. coli: {}), while flush N-terminal cleavage would expose primary destabilizing '{p1_ch}' (E. coli: {}, Euk: {}).",
            audit.ecoli_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if is_natc_met_phi {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before bulky/hydrophobic P1'='{p1_ch}': native Met-'{p1_ch}' is NatC-modulated in eukaryotes (60-80% acetylated Ac-Met-Phi is long-lived when folded, conditional if unstructured; stable in E. coli: {}), while flush N-terminal cleavage in eukaryotes would expose primary destabilizing '{p1_ch}' ({}).",
            audit.ecoli_direct.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_direct_destab && ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}': retained Met-'{p1_ch}' triggers eukaryotic N-degron turnover ({}) and flush N-terminal exposure exposes destabilizing '{p1_ch}' (E. coli: {}, Euk: {}).",
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_direct_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}': retained Met-'{p1_ch}' triggers eukaryotic N-degron turnover ({}; stable in E. coli: {}).",
            audit.eukaryotic_direct.estimated_half_life, audit.ecoli_direct.estimated_half_life
        )
    } else if ecoli_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}' (direct expression stable — E. coli: {}, Euk: {}), while flush N-terminal exposure would expose destabilizing '{p1_ch}' if cleaved in vivo (E. coli: {}, Euk: {}).",
            audit.ecoli_direct.estimated_half_life,
            audit.eukaryotic_direct.estimated_half_life,
            audit.ecoli_post_sumo_flush.estimated_half_life,
            audit.eukaryotic_post_sumo_flush.estimated_half_life
        )
    } else if euk_flush_destab {
        format!(
            "MAP retains Met1 ({map_prob}% cleavage) before P1'='{p1_ch}' (stable for direct expression), while flush N-terminal exposure would expose destabilizing '{p1_ch}' if cleaved in vivo in eukaryotes ({}).",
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

        // 3. Met-Leu (MAP retained 8% -> NatC-modulated Ac-Met-Leu conditional in eukaryotes;
        //    exposed post-SUMO Leu remains primary destabilizing in both hosts)
        let ml = evaluate_n_degron_audit(&[Residue::M, Residue::L, Residue::A, Residue::G]);
        assert_eq!(ml.map_excision_probability_pct, 8);
        assert_eq!(ml.map_outcome, MapExcisionOutcome::Retained);
        assert_eq!(ml.ecoli_direct.tier, NDegronStabilityTier::Stabilizing);
        assert_eq!(
            ml.eukaryotic_direct.tier,
            NDegronStabilityTier::ContextDependentAcOrGastc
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
        // Human `Met-[G, A, S]-Pro` (partial MAP per Frottin 2006) blocks NatA acetylation and
        // targets `CRL2^{ZER1/ZYG11B}` GASTC/N-degron (Varshavsky 2024), while `Met-Pro-Pro`
        // resolves strictly to `P1PrimePro` GID4 with zero DTO contradiction.
        for p1 in [Residue::G, Residue::A, Residue::S] {
            let m_x_p = evaluate_n_degron_audit(&[Residue::M, p1, Residue::P, Residue::A]);
            assert_eq!(m_x_p.map_outcome, MapExcisionOutcome::Partial);
            assert_eq!(
                m_x_p.eukaryotic_direct.tier,
                NDegronStabilityTier::DestabilizingTertiary,
                "Human Met-{p1:?}-Pro must classify as NatA X-P blockade / CRL2 GASTC degron",
            );
            assert_eq!(
                m_x_p.eukaryotic_direct.pathway,
                NDegronPathway::EukCrl2Gastc
            );
            assert!(m_x_p.is_gastc_xp_degron());
            assert_eq!(
                m_x_p.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::DestabilizingTertiary
            );
            assert!(m_x_p.tev_3c_gly_ser_scar_rescues);
            let rec = m_x_p.recommendation.as_deref().unwrap_or("");
            assert!(rec.contains("GASTC") && !rec.contains("TEV/3C"));
        }
        let m_p_p = evaluate_n_degron_audit(&[Residue::M, Residue::P, Residue::P, Residue::A]);
        assert_eq!(m_p_p.map_outcome, MapExcisionOutcome::Partial);
        assert_eq!(
            m_p_p.eukaryotic_direct.tier,
            NDegronStabilityTier::Gid4ProlineDegron
        );
        assert_eq!(
            m_p_p.eukaryotic_direct.pathway,
            NDegronPathway::EukGid4Proline
        );
        assert!(m_p_p.is_p1_prime_proline_degron());
        assert!(!m_p_p.is_p2_prime_proline_degron());
        assert!(
            m_p_p
                .eukaryotic_direct
                .estimated_half_life
                .contains("P1'=Pro")
        );

        // Frottin (2006) P2'=Pro inhibition of MetAP on Met-Val-Pro / Met-Thr-Pro:
        // Direct expression retains Met1 (ContextDependentAcOrGastc) across all hosts.
        // Under human Dong (2018) `NativeMetInitiatedHumanDong2018`, flush-exposed `T-P`/`V-P`
        // (P2'=Pro, NOT Pro1) MUST NOT fire human GID4 (`ContextDependentAcOrGastc`), whereas
        // *S. cerevisiae* (`Yeast`) retains Chen (2017) broad yeast Gid4 `P2'=Pro` recognition.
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
                NDegronStabilityTier::ContextDependentAcOrGastc
            );
            assert!(!m_tv_p.tev_3c_gly_ser_scar_rescues);

            let m_tv_p_yeast = evaluate_n_degron_audit_for_host(
                &[Residue::M, p1, Residue::P, Residue::A],
                EffectiveExpressionHost::Yeast,
            );
            assert_eq!(m_tv_p_yeast.map_outcome, MapExcisionOutcome::Retained);
            assert_eq!(
                m_tv_p_yeast.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::Gid4ProlineDegron
            );
            assert!(m_tv_p_yeast.tev_3c_gly_ser_scar_rescues);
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
                NDegronPathway::EukUnacetylatedMetBasic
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

        // NatB-stabilized Met-D/E/N/Q -> Stabilizing on direct expression (unified under EukAcNDegron)
        for p1 in [Residue::D, Residue::E, Residue::N, Residue::Q] {
            let audit = evaluate_n_degron_audit(&[Residue::M, p1, Residue::A, Residue::L]);
            assert_eq!(audit.map_outcome, MapExcisionOutcome::Retained);
            assert_eq!(
                audit.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
            assert_eq!(
                audit.eukaryotic_direct.pathway,
                NDegronPathway::EukAcNDegron
            );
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

        // Met-Ile: MAP retained, eukaryotic_direct is NatC-modulated conditional (NOT unconditional
        // primary), while ecoli_post_sumo_flush is stabilizing (> 10 h) and eukaryotic_post_sumo_flush
        // is DestabilizingPrimary (exposed Ile).
        let mi = evaluate_n_degron_audit(&[Residue::M, Residue::I, Residue::A, Residue::L]);
        assert_eq!(mi.map_outcome, MapExcisionOutcome::Retained);
        assert_eq!(
            mi.eukaryotic_direct.tier,
            NDegronStabilityTier::ContextDependentAcOrGastc
        );
        assert_eq!(mi.eukaryotic_direct.pathway, NDegronPathway::EukAcNDegron);
        assert!(!mi.eukaryotic_direct.tier.is_destabilizing());
        assert!(!mi.ecoli_post_sumo_flush.tier.is_destabilizing());
        assert_eq!(
            mi.eukaryotic_post_sumo_flush.tier,
            NDegronStabilityTier::DestabilizingPrimary
        );
        let mi_rec = mi.recommendation.as_deref().unwrap_or("");
        assert!(mi_rec.contains("NatC-modulated"));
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
        // 1. P1'=Pro (P*50 uninitiated & post-cleavage) emits non-prescriptive GID4 guidance
        //    with zero fragile protease/spacer rewrite strings.
        let p_audit = evaluate_n_degron_audit(&[Residue::P, Residue::P, Residue::A, Residue::L]);
        assert!(p_audit.is_p1_prime_proline_degron());
        assert!(!p_audit.is_p2_prime_proline_degron());
        let p_msg = p_audit.format_uninitiated_risk_message();
        assert!(
            p_msg.contains("GID4")
                && p_msg.contains("P1'=Pro")
                && !p_msg.contains("ENLYFQ|SA")
                && !p_msg.contains("ENLYFQ|GS")
                && !p_msg.contains("spacer")
        );
        let p_rem = p_audit.format_cleaved_neo_nterm_remediation(Some("WELQut (WELQ↓X)"));
        assert!(
            p_rem.contains("GID4")
                && p_rem.contains("in vitro")
                && !p_rem.contains("ENLYFQ|SA")
                && !p_rem.contains("ENLYFQ|GS")
                && !p_rem.contains("spacer")
        );

        // 2. P2'=Pro (G-P post-HRV-3C scar)
        let gp_audit = evaluate_n_degron_audit(&[Residue::G, Residue::P, Residue::A, Residue::L]);
        assert!(!gp_audit.is_p1_prime_proline_degron());
        assert!(gp_audit.is_p2_prime_proline_degron());
        let gp_msg = gp_audit.format_uninitiated_risk_message();
        assert!(
            gp_msg.contains("P2'=Pro")
                && gp_msg.contains("GID4")
                && !gp_msg.contains("ENLYFQ|G")
                && !gp_msg.contains("spacer")
        );
        let gp_rem = gp_audit.format_cleaved_neo_nterm_remediation(Some("HRV-3C (LEVLFQ↓GP)"));
        assert!(
            gp_rem.contains("GID4")
                && gp_rem.contains("in vitro")
                && !gp_rem.contains("spacer")
                && !gp_rem.contains("ENLYFQ|")
        );

        // 3. Gly/N-degron (G-A-L uninitiated & post-cleavage): zero prescriptive spacer/TEV rewrites
        let g_audit = evaluate_n_degron_audit(&[Residue::G, Residue::A, Residue::L, Residue::V]);
        assert!(g_audit.is_glycine_n_degron());
        let g_msg = g_audit.format_uninitiated_risk_message();
        assert!(
            g_msg.contains("Gly/N-degron")
                && !g_msg.contains("ENLYFQ|G")
                && !g_msg.contains("spacer"),
            "Gly/N-degron uninitiated prose must be non-prescriptive: {g_msg}"
        );
        let g_rem = g_audit.format_cleaved_neo_nterm_remediation(Some("TEV (ENLYFQ↓G)"));
        assert!(
            g_rem.contains("Gly/N-degron")
                && g_rem.contains("in vitro")
                && !g_rem.contains("spacer")
                && !g_rem.contains("ENLYFQ|G")
        );

        // 4. Arg/N-end primary (F-A-L)
        let f_audit = evaluate_n_degron_audit(&[Residue::F, Residue::A, Residue::L]);
        assert!(!f_audit.is_p1_prime_proline_degron());
        assert!(!f_audit.is_p2_prime_proline_degron());
        assert!(!f_audit.is_glycine_n_degron());
        let f_rem = f_audit.format_cleaved_neo_nterm_remediation(Some("TEV (ENLYFQ↓X)"));
        assert!(
            f_rem.contains("TEV")
                && f_rem.contains("in vitro")
                && !f_rem.contains("spacer")
                && !f_rem.contains("ENLYFQ|S")
        );
        let f_rem_ecoli = f_audit.format_cleaved_neo_nterm_remediation_for_host(
            Some("TEV (ENLYFQ↓X)"),
            EffectiveExpressionHost::EColi,
        );
        assert!(
            f_rem_ecoli.contains("ClpS/Aat")
                && f_rem_ecoli.contains("in vitro")
                && !f_rem_ecoli.contains("ENLYFQ|G")
        );
    }

    #[test]
    fn regression_mpp_precedence_yeast_ado_exclusion_and_human_map_gastc() {
        // 1. M-P-P-L: P1'=Pro checked before P2'=Pro -> zero DTO contradiction!
        let mppl = evaluate_n_degron_audit(&[Residue::M, Residue::P, Residue::P, Residue::L]);
        assert!(mppl.is_p1_prime_proline_degron());
        assert!(!mppl.is_p2_prime_proline_degron());
        assert_eq!(
            mppl.eukaryotic_direct.estimated_half_life,
            "15-120 min (GID4 P1'=Pro)"
        );

        // 2. Yeast (S. cerevisiae) lacks ADO: M-C-A-L must be stabilizing in Yeast, destabilizing
        //    in Mammalian (both via `evaluate_n_degron_audit_for_host` and `*_for_host` helpers).
        let mc_seq = [Residue::M, Residue::C, Residue::A, Residue::L];
        let mc_default = evaluate_n_degron_audit(&mc_seq);
        assert!(mc_default.is_direct_destabilizing_for_host(EffectiveExpressionHost::Mammalian));
        assert!(!mc_default.is_direct_destabilizing_for_host(EffectiveExpressionHost::Yeast));
        assert_eq!(
            mc_default.compact_summary_token_for_host(EffectiveExpressionHost::Yeast),
            "M->C:stable"
        );
        assert!(
            mc_default
                .format_non_cleaved_remediation_for_host(EffectiveExpressionHost::Yeast)
                .is_none()
        );
        let mc_yeast = evaluate_n_degron_audit_for_host(&mc_seq, EffectiveExpressionHost::Yeast);
        assert_eq!(
            mc_yeast.eukaryotic_direct.tier,
            NDegronStabilityTier::Stabilizing
        );
        assert_eq!(mc_yeast.eukaryotic_direct.pathway, NDegronPathway::Stable);
        assert!(
            mc_yeast
                .eukaryotic_direct
                .estimated_half_life
                .contains("lacks ADO")
        );

        // 3. Human M-A-P-L -> NatA X-P blockade / CRL2^{ZER1/ZYG11B} GASTC/N-degron (NOT GID4,
        //    NOT UBR/ATE1), whereas Yeast M-A-P-L -> yeast Gid4 P2'=Pro.
        let map_seq = [Residue::M, Residue::A, Residue::P, Residue::L];
        let map_human =
            evaluate_n_degron_audit_for_host(&map_seq, EffectiveExpressionHost::Mammalian);
        assert_eq!(
            map_human.eukaryotic_direct.pathway,
            NDegronPathway::EukCrl2Gastc
        );
        assert!(map_human.is_gastc_xp_degron());
        let rem_human = map_human
            .format_non_cleaved_remediation_for_host(EffectiveExpressionHost::Mammalian)
            .expect("human M-A-P remediation");
        assert!(
            rem_human.contains("GASTC")
                && rem_human.contains("NatA")
                && !rem_human.contains("UBR/ATE1")
        );
        let map_yeast = evaluate_n_degron_audit_for_host(&map_seq, EffectiveExpressionHost::Yeast);
        assert_eq!(
            map_yeast.eukaryotic_direct.pathway,
            NDegronPathway::EukGid4Proline
        );
        assert_eq!(
            map_yeast.eukaryotic_direct.tier,
            NDegronStabilityTier::Gid4ProlineDegron
        );
        // Host-agnostic DTO projected onto Yeast must also attribute M-A-P to yeast GID4 P2'=Pro
        // (never metazoan CRL2^ZER1/ZYG11B GASTC).
        let map_agnostic = evaluate_n_degron_audit(&map_seq);
        let rem_yeast_projected = map_agnostic
            .format_non_cleaved_remediation_for_host(EffectiveExpressionHost::Yeast)
            .expect("yeast M-A-P projected remediation");
        assert!(
            rem_yeast_projected.contains("GID4")
                && rem_yeast_projected.contains("P2'=Pro")
                && !rem_yeast_projected.contains("CRL2^ZER1/ZYG11B")
                && !rem_yeast_projected.contains("GASTC"),
            "Host-agnostic M-A-P projected onto Yeast must cite GID4 P2'=Pro, not CRL2 GASTC: {rem_yeast_projected}"
        );
        let uninit_yeast_projected =
            map_agnostic.format_uninitiated_risk_message_for_host(EffectiveExpressionHost::Yeast);
        assert!(
            uninit_yeast_projected.contains("GID4 P2'=Pro")
                && !uninit_yeast_projected.contains("GASTC")
        );
        let cleaved_yeast_projected = map_agnostic.format_cleaved_neo_nterm_remediation_for_host(
            Some("TEV"),
            EffectiveExpressionHost::Yeast,
        );
        assert!(
            cleaved_yeast_projected.contains("GID4") && !cleaved_yeast_projected.contains("GASTC")
        );
    }

    #[test]
    fn yeast_lacks_crl2_gly_and_uses_broad_chen2017_gid4() {
        // 1. S. cerevisiae lacks CRL2^{ZYG11B/ZER1}: Met-Gly-*, TEV ENLYFQ|G (`Gly-Ala-*`),
        //    and acidic-P2' Met-Gly-[D, E]-* MUST all resolve as Stabilizing / Stable in Yeast
        //    (never EukCrl2Glycine).
        for seq in [
            &[Residue::M, Residue::G, Residue::A, Residue::L][..],
            &[Residue::G, Residue::A, Residue::L, Residue::V][..],
            &[Residue::M, Residue::G, Residue::D, Residue::L][..],
            &[Residue::M, Residue::G, Residue::E, Residue::L][..],
            &[Residue::G][..],
        ] {
            let yeast = evaluate_n_degron_audit_for_host(seq, EffectiveExpressionHost::Yeast);
            assert_eq!(
                yeast.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
            assert_eq!(yeast.eukaryotic_direct.pathway, NDegronPathway::Stable);
            assert!(!yeast.is_direct_destabilizing_for_host(EffectiveExpressionHost::Yeast));
            assert!(!yeast.is_glycine_n_degron());
            assert!(
                yeast
                    .eukaryotic_direct
                    .estimated_half_life
                    .contains("lacks CRL2")
            );
        }

        // 2. Host-agnostic M-G-A-L and TEV-exposed G-A-L projected onto Yeast across ALL 5 public
        //    `*_for_host(Yeast)` helpers MUST exclude EukCrl2Glycine and never emit CRL2^ZYG11B/ZER1.
        for (seq, expected_tok) in [
            (
                &[Residue::M, Residue::G, Residue::A, Residue::L][..],
                "M->G:stable",
            ),
            (
                &[Residue::G, Residue::A, Residue::L, Residue::V][..],
                "G:stable",
            ),
        ] {
            let agnostic = evaluate_n_degron_audit(seq);
            assert!(agnostic.is_direct_destabilizing_for_host(EffectiveExpressionHost::Mammalian));
            assert!(!agnostic.is_direct_destabilizing_for_host(EffectiveExpressionHost::Yeast));
            assert_eq!(
                agnostic.compact_summary_token_for_host(EffectiveExpressionHost::Yeast),
                expected_tok
            );
            assert!(
                agnostic
                    .format_non_cleaved_remediation_for_host(EffectiveExpressionHost::Yeast)
                    .is_none()
            );
            let uninit =
                agnostic.format_uninitiated_risk_message_for_host(EffectiveExpressionHost::Yeast);
            assert!(uninit.contains("stabilizing") && !uninit.contains("Gly/N-degron"));
            let cleaved = agnostic.format_cleaved_neo_nterm_remediation_for_host(
                Some("TEV"),
                EffectiveExpressionHost::Yeast,
            );
            assert!(cleaved.contains("stabilizing") && !cleaved.contains("Gly/N-degron"));
        }

        // 3. Yeast uses broad Chen (2017) GID4 (NOT human Dong 2018 S2/S3 restrictions):
        //    M-P-G-G-W and M-P-K-R-F are GID4 degrons in Yeast, Stabilizing in Mammalian.
        for seq in [
            [Residue::M, Residue::P, Residue::G, Residue::G, Residue::W],
            [Residue::M, Residue::P, Residue::K, Residue::R, Residue::F],
        ] {
            let yeast = evaluate_n_degron_audit_for_host(&seq, EffectiveExpressionHost::Yeast);
            assert_eq!(
                yeast.eukaryotic_direct.tier,
                NDegronStabilityTier::Gid4ProlineDegron
            );
            assert_eq!(
                yeast.eukaryotic_direct.pathway,
                NDegronPathway::EukGid4Proline
            );
            assert_eq!(
                yeast.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::Gid4ProlineDegron
            );
            let mamm = evaluate_n_degron_audit_for_host(&seq, EffectiveExpressionHost::Mammalian);
            assert_eq!(
                mamm.eukaryotic_direct.tier,
                NDegronStabilityTier::Stabilizing
            );
        }

        // Yeast M-G-P-L remains GID4 P2'=Pro (Chen 2017), preempting YeastStabilizedGly.
        let mgp_yeast = evaluate_n_degron_audit_for_host(
            &[Residue::M, Residue::G, Residue::P, Residue::L],
            EffectiveExpressionHost::Yeast,
        );
        assert_eq!(
            mgp_yeast.eukaryotic_direct.tier,
            NDegronStabilityTier::Gid4ProlineDegron
        );
        assert_eq!(
            mgp_yeast.eukaryotic_direct.pathway,
            NDegronPathway::EukGid4Proline
        );
    }

    #[test]
    fn retained_met_basic_pathway_and_folded_met_phi_vs_exposed_phi_fidelity() {
        // 1. Retained Met-Arg / Met-Lys -> EukUnacetylatedMetBasic (NEVER EukUbrType1Basic).
        let mr = evaluate_n_degron_audit(&[Residue::M, Residue::R, Residue::A, Residue::L]);
        assert_eq!(
            mr.eukaryotic_direct.pathway,
            NDegronPathway::EukUnacetylatedMetBasic
        );
        assert_eq!(
            mr.eukaryotic_direct.tier,
            NDegronStabilityTier::DestabilizingTertiary
        );
        assert_eq!(
            mr.eukaryotic_post_sumo_flush.pathway,
            NDegronPathway::EukUbrType1Basic
        );
        assert_eq!(
            mr.eukaryotic_post_sumo_flush.tier,
            NDegronStabilityTier::DestabilizingPrimary
        );

        // 2. Native retained Met-Phi vs exposed Phi: Met-Leu is ContextDependentAcOrGastc
        //    (NatC-modulated) and `is_eukaryotic_bare_met_destabilized('L', None) == false`,
        //    while exposed Leu-* is DestabilizingPrimary (EukUbrType2Hydrophobic, "2-30 min").
        for (res, ch) in [
            (Residue::L, 'L'),
            (Residue::F, 'F'),
            (Residue::W, 'W'),
            (Residue::Y, 'Y'),
            (Residue::I, 'I'),
        ] {
            assert!(!NDegronAuditDto::is_eukaryotic_bare_met_destabilized(
                ch, None
            ));
            let met_phi = evaluate_n_degron_audit(&[Residue::M, res, Residue::A, Residue::L]);
            assert_eq!(
                met_phi.eukaryotic_direct.tier,
                NDegronStabilityTier::ContextDependentAcOrGastc
            );
            assert_eq!(
                met_phi.eukaryotic_direct.pathway,
                NDegronPathway::EukAcNDegron
            );
            assert!(!met_phi.eukaryotic_direct.tier.is_destabilizing());
            assert_eq!(
                met_phi.eukaryotic_post_sumo_flush.tier,
                NDegronStabilityTier::DestabilizingPrimary
            );
            assert_eq!(
                met_phi.eukaryotic_post_sumo_flush.pathway,
                NDegronPathway::EukUbrType2Hydrophobic
            );
            assert_eq!(
                met_phi.eukaryotic_post_sumo_flush.estimated_half_life,
                "2-30 min"
            );

            let exposed_phi = evaluate_n_degron_audit(&[res, Residue::A, Residue::L]);
            assert_eq!(
                exposed_phi.eukaryotic_direct.tier,
                NDegronStabilityTier::DestabilizingPrimary
            );
            assert_eq!(
                exposed_phi.eukaryotic_direct.pathway,
                NDegronPathway::EukUbrType2Hydrophobic
            );
            assert_eq!(
                exposed_phi.eukaryotic_direct.estimated_half_life,
                "2-30 min"
            );
        }
    }

    #[test]
    fn d6_m1_eukaryotic_metap2_vs_ecoli_map1_and_human_gid4_pro1_strictness() {
        // 1. Eukaryotic MetAP1+MetAP2 cleaves Met-Val and Met-Thr efficiently (>= 90% Cleaved)
        //    when P2' != Pro, while E. coli MAP1 preserves Hirel (1989) Partial excision (75/80%).
        for (p1, expected_euk_pct, expected_ecoli_pct) in
            [(Residue::T, 92u8, 80u8), (Residue::V, 90u8, 75u8)]
        {
            let seq = [Residue::M, p1, Residue::A, Residue::L];
            for euk_host in [
                EffectiveExpressionHost::Mammalian,
                EffectiveExpressionHost::Insect,
                EffectiveExpressionHost::Yeast,
                EffectiveExpressionHost::Unspecified,
            ] {
                let audit = evaluate_n_degron_audit_for_host(&seq, euk_host);
                assert_eq!(audit.map_outcome, MapExcisionOutcome::Cleaved);
                assert_eq!(audit.map_excision_probability_pct, expected_euk_pct);
            }
            let ecoli = evaluate_n_degron_audit_for_host(&seq, EffectiveExpressionHost::EColi);
            assert_eq!(ecoli.map_outcome, MapExcisionOutcome::Partial);
            assert_eq!(ecoli.map_excision_probability_pct, expected_ecoli_pct);

            // P2' = Pro still inhibits both MetAP1 and MetAP2 (Frottin 2006).
            let pro_seq = [Residue::M, p1, Residue::P, Residue::A];
            for host in [
                EffectiveExpressionHost::Mammalian,
                EffectiveExpressionHost::Yeast,
                EffectiveExpressionHost::EColi,
            ] {
                let audit = evaluate_n_degron_audit_for_host(&pro_seq, host);
                assert_eq!(audit.map_outcome, MapExcisionOutcome::Retained);
                assert_eq!(audit.map_excision_probability_pct, 10);
            }
        }

        // 2. Human GID4 (Dong et al. 2018) strictly requires Pro1 (exposed == P); P2' = Pro
        //    (T-P, V-P, A-P, S-P, G-P) must NEVER fire human GID4, whereas yeast Gid4
        //    (EngineeredNeoNTermBroadChen2017) still recognizes P2' = Pro.
        assert_eq!(
            match_gid4_proline_motif(
                Residue::P,
                Some(Residue::G),
                Some(Residue::L),
                Gid4ContextMode::NativeMetInitiatedHumanDong2018,
            ),
            Gid4ProlineMotifMatch::P1PrimePro
        );
        for exposed in [Residue::T, Residue::V, Residue::A, Residue::S, Residue::G] {
            assert_eq!(
                match_gid4_proline_motif(
                    exposed,
                    Some(Residue::P),
                    Some(Residue::A),
                    Gid4ContextMode::NativeMetInitiatedHumanDong2018,
                ),
                Gid4ProlineMotifMatch::None,
                "Human GID4 (Dong 2018) must NOT fire on P2'=Pro ({exposed:?}-P)"
            );
            assert_eq!(
                match_gid4_proline_motif(
                    exposed,
                    Some(Residue::P),
                    Some(Residue::A),
                    Gid4ContextMode::EngineeredNeoNTermBroadChen2017,
                ),
                Gid4ProlineMotifMatch::P2PrimePro,
                "Yeast/broad GID4 (Chen 2017) retains P2'=Pro ({exposed:?}-P)"
            );
        }
    }
}
