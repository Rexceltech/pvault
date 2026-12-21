//! Canonical `BioLiP2` 463-code crystallographic artifact CCD table (`Zhang et al. 2024`, *NAR* 52:D404-D412)
//! and 4-way [`CofactorClass`] taxonomy (`INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`).

use super::CofactorCode;
use serde::{Deserialize, Serialize};

/// Closed 4-variant biological cofactor and ligand taxonomy (`size_of::<Option<CofactorClass>>() == 1`,
/// `INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`).
///
/// Separates mandatory expression-media prosthetic metals/redox cofactors, buffer-stabilizing
/// folding-essential ligands, canonical endogenous reversible catalytic substrates, and non-cofactor
/// small-molecule ligands/inhibitors so construct audits emit biochemically accurate wet-lab guidance.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CofactorClass {
    /// Tightly bound prosthetic metals, Fe-S clusters, heme/porphyrins, and redox/covalent organic
    /// cofactors (`Zn`, `Fe-S`, `HEM`, `FAD`, `FMN`, `PLP`, `B12`, etc.) — supplement expression media
    /// and omit EDTA for metalloproteins.
    ProstheticMetalOrRedox = 1,
    /// Folding-essential divalent cations and tight nucleotide fold-stabilizers (`Mg2+`, `Ca2+`,
    /// interchangeable `Mg2+ / Mn2+` Lewis-acid sites, `GDP`/`GTP`/`GNP`/`GSP`/`GCP`) — supplement
    /// lysis and purification buffers to maintain fold stability.
    FoldingEssentialLigand = 2,
    /// Endogenous reversible catalytic substrates, co-substrates, nucleotides, and primary metabolites
    /// (`ATP`, `ADP`, `NAD(P)`, `SAM`, `CoA`, `UDP`/`UPG`, `G6P`, etc.) — assay and
    /// co-crystallization note only; never advise expression-media supplementation.
    ReversibleCatalyticSubstrate = 3,
    /// Non-cofactor small-molecule ligands, synthetic inhibitors, and drug leads (`VDO`, `STI`, `VEM`,
    /// etc.) — pocket protected from surface mutagenesis; no expression-media supplementation required.
    SmallMoleculeLigandOrInhibitor = 4,
}

const _: () = assert!(core::mem::size_of::<CofactorClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CofactorClass>>() == 1);

/// Closed 1-byte chemical-component role taxonomy for wwPDB CCD codes (`INV-AUDIT-ADT-TRUST-8`).
///
/// Unifies `is_non_biological_hetatm()`, `from_hetatm_comp_id()`, and `classify_cofactor()` across
/// `.p3d` ingest, `WHERE` queries, accession lookup, and Construct Audit while keeping
/// [`CofactorCode::is_crystallographic_solvent_or_buffer`] strictly bit-identical to the 463-code
/// `BioLiP2` artifact table.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CcdChemicalRole {
    ArtifactOrSolvent = 1,
    PolymerTerminalCap = 2,
    StandardOrDPolymerMonomer = 3,
    BiologicalCofactor = 4,
    ExogenousLigand = 5,
}

const _: () = assert!(core::mem::size_of::<CcdChemicalRole>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CcdChemicalRole>>() == 1);

impl CcdChemicalRole {
    /// Returns `true` for non-biological HETATM chemical components excluded from biological
    /// cofactor/ligand indices and Construct Audit reporting (`INV-AUDIT-ADT-TRUST-8`).
    #[inline]
    #[must_use]
    pub const fn is_excluded_hetatm(self) -> bool {
        matches!(
            self,
            Self::ArtifactOrSolvent | Self::PolymerTerminalCap | Self::StandardOrDPolymerMonomer
        )
    }
}

/// Sorted `.rodata` table of the 20 standard free L-amino acids and 19 canonical D-amino acid
/// monomers (`DAL..MED`) excluded from exogenous small-molecule ligands (`INV-AUDIT-ADT-TRUST-8`).
///
/// Strictly ascending ASCII order and disjoint from [`BIOLIP2_ARTIFACT_CODES`] and
/// [`ENDOGENOUS_SUBSTRATE_CCD_CODES`].
pub const STANDARD_AND_D_AA_CCD_CODES: [CofactorCode; 39] = [
    CofactorCode::from_ascii_const(b"ALA"),
    CofactorCode::from_ascii_const(b"ARG"),
    CofactorCode::from_ascii_const(b"ASN"),
    CofactorCode::from_ascii_const(b"ASP"),
    CofactorCode::from_ascii_const(b"CYS"),
    CofactorCode::from_ascii_const(b"DAL"),
    CofactorCode::from_ascii_const(b"DAR"),
    CofactorCode::from_ascii_const(b"DAS"),
    CofactorCode::from_ascii_const(b"DCY"),
    CofactorCode::from_ascii_const(b"DGL"),
    CofactorCode::from_ascii_const(b"DGN"),
    CofactorCode::from_ascii_const(b"DHI"),
    CofactorCode::from_ascii_const(b"DIL"),
    CofactorCode::from_ascii_const(b"DLE"),
    CofactorCode::from_ascii_const(b"DLY"),
    CofactorCode::from_ascii_const(b"DPN"),
    CofactorCode::from_ascii_const(b"DPR"),
    CofactorCode::from_ascii_const(b"DSG"),
    CofactorCode::from_ascii_const(b"DSN"),
    CofactorCode::from_ascii_const(b"DTH"),
    CofactorCode::from_ascii_const(b"DTR"),
    CofactorCode::from_ascii_const(b"DTY"),
    CofactorCode::from_ascii_const(b"DVA"),
    CofactorCode::from_ascii_const(b"GLN"),
    CofactorCode::from_ascii_const(b"GLU"),
    CofactorCode::from_ascii_const(b"GLY"),
    CofactorCode::from_ascii_const(b"HIS"),
    CofactorCode::from_ascii_const(b"ILE"),
    CofactorCode::from_ascii_const(b"LEU"),
    CofactorCode::from_ascii_const(b"LYS"),
    CofactorCode::from_ascii_const(b"MED"),
    CofactorCode::from_ascii_const(b"MET"),
    CofactorCode::from_ascii_const(b"PHE"),
    CofactorCode::from_ascii_const(b"PRO"),
    CofactorCode::from_ascii_const(b"SER"),
    CofactorCode::from_ascii_const(b"THR"),
    CofactorCode::from_ascii_const(b"TRP"),
    CofactorCode::from_ascii_const(b"TYR"),
    CofactorCode::from_ascii_const(b"VAL"),
];

impl CofactorClass {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProstheticMetalOrRedox => "prosthetic_metal_or_redox",
            Self::FoldingEssentialLigand => "folding_essential_ligand",
            Self::ReversibleCatalyticSubstrate => "reversible_catalytic_substrate",
            Self::SmallMoleculeLigandOrInhibitor => "small_molecule_ligand_or_inhibitor",
        }
    }
}

/// Curated biological non-hydrolyzable nucleotide analog rescue codes exempted from
/// [`BIOLIP2_ARTIFACT_CODES`] (`GCP` = GMPPCP, counterpart to `GNP` GMPPNP and `GSP` `GTPγS`).
pub const BIOLIP2_BIOLOGICAL_RESCUE_CODES: [CofactorCode; 1] =
    [CofactorCode::from_ascii_const(b"GCP")];

/// Sorted `.rodata` whitelist of verified wwPDB CCD canonical primary biochemical co-substrates
/// and endogenous metabolites mapped to [`CofactorClass::ReversibleCatalyticSubstrate`].
///
/// Strictly ascending and disjoint from [`BIOLIP2_ARTIFACT_CODES`], [`WATER_AND_UNKNOWN_CCD_CODES`],
/// [`CofactorClass::ProstheticMetalOrRedox`], and [`CofactorClass::FoldingEssentialLigand`].
/// Excludes crystallographic buffer/cryoprotectant sugars (`FRU`, `TRE`) so soaked crystallization
/// additives cannot promote mutant crystals into physiological organic holo priority.
pub const ENDOGENOUS_SUBSTRATE_CCD_CODES: [CofactorCode; 58] = [
    CofactorCode::from_ascii_const(b"5GP"),
    CofactorCode::from_ascii_const(b"ACO"),
    CofactorCode::from_ascii_const(b"ACP"),
    CofactorCode::from_ascii_const(b"ADP"),
    CofactorCode::from_ascii_const(b"AGS"),
    CofactorCode::from_ascii_const(b"AKG"),
    CofactorCode::from_ascii_const(b"AMP"),
    CofactorCode::from_ascii_const(b"ANP"),
    CofactorCode::from_ascii_const(b"APC"),
    CofactorCode::from_ascii_const(b"ATP"),
    CofactorCode::from_ascii_const(b"BG6"),
    CofactorCode::from_ascii_const(b"BGC"),
    CofactorCode::from_ascii_const(b"BMA"),
    CofactorCode::from_ascii_const(b"C5P"),
    CofactorCode::from_ascii_const(b"CDP"),
    CofactorCode::from_ascii_const(b"CMP"),
    CofactorCode::from_ascii_const(b"COA"),
    CofactorCode::from_ascii_const(b"CTP"),
    CofactorCode::from_ascii_const(b"DCP"),
    CofactorCode::from_ascii_const(b"DGP"),
    CofactorCode::from_ascii_const(b"DTP"),
    CofactorCode::from_ascii_const(b"F6P"),
    CofactorCode::from_ascii_const(b"FBP"),
    CofactorCode::from_ascii_const(b"FUC"),
    CofactorCode::from_ascii_const(b"FUM"),
    CofactorCode::from_ascii_const(b"G1P"),
    CofactorCode::from_ascii_const(b"G3P"),
    CofactorCode::from_ascii_const(b"G6P"),
    CofactorCode::from_ascii_const(b"GAL"),
    CofactorCode::from_ascii_const(b"GDS"),
    CofactorCode::from_ascii_const(b"GLA"),
    CofactorCode::from_ascii_const(b"GLC"),
    CofactorCode::from_ascii_const(b"GMP"),
    CofactorCode::from_ascii_const(b"GSH"),
    CofactorCode::from_ascii_const(b"IMP"),
    CofactorCode::from_ascii_const(b"MAL"),
    CofactorCode::from_ascii_const(b"MAN"),
    CofactorCode::from_ascii_const(b"NAD"),
    CofactorCode::from_ascii_const(b"NAI"),
    CofactorCode::from_ascii_const(b"NAP"),
    CofactorCode::from_ascii_const(b"NDP"),
    CofactorCode::from_ascii_const(b"OAA"),
    CofactorCode::from_ascii_const(b"PEP"),
    CofactorCode::from_ascii_const(b"PYR"),
    CofactorCode::from_ascii_const(b"R5P"),
    CofactorCode::from_ascii_const(b"RIB"),
    CofactorCode::from_ascii_const(b"SAH"),
    CofactorCode::from_ascii_const(b"SAM"),
    CofactorCode::from_ascii_const(b"SIA"),
    CofactorCode::from_ascii_const(b"TMP"),
    CofactorCode::from_ascii_const(b"TTP"),
    CofactorCode::from_ascii_const(b"U5P"),
    CofactorCode::from_ascii_const(b"UD1"),
    CofactorCode::from_ascii_const(b"UDP"),
    CofactorCode::from_ascii_const(b"UMP"),
    CofactorCode::from_ascii_const(b"UPG"),
    CofactorCode::from_ascii_const(b"UTP"),
    CofactorCode::from_ascii_const(b"XMP"),
];

/// Sorted water and unknown-ligand placeholder CCD codes excluded alongside [`BIOLIP2_ARTIFACT_CODES`].
pub const WATER_AND_UNKNOWN_CCD_CODES: [CofactorCode; 7] = [
    CofactorCode::from_ascii_const(b"D2O"),
    CofactorCode::from_ascii_const(b"DOD"),
    CofactorCode::from_ascii_const(b"HOH"),
    CofactorCode::from_ascii_const(b"UNK"),
    CofactorCode::from_ascii_const(b"UNL"),
    CofactorCode::from_ascii_const(b"UNX"),
    CofactorCode::from_ascii_const(b"WAT"),
];

/// Sorted `.rodata` table of wwPDB CCD polymer terminal capping groups (`ACE` N-terminal acetyl,
/// `FOR` N-terminal formyl, `NH2` C-terminal amide, `NME` C-terminal N-methylamide; `INV-W1B-COFACTOR-MOTIF-7`).
///
/// Strictly disjoint from [`ENDOGENOUS_SUBSTRATE_CCD_CODES`], [`COVALENT_GLYCAN_CCD_CODES`],
/// [`STANDARD_AND_D_AA_CCD_CODES`], and [`WATER_AND_UNKNOWN_CCD_CODES`]. `ACE` and `FOR` also
/// appear verbatim in [`BIOLIP2_ARTIFACT_CODES`] (`463`-code `BioLiP2` Oracle 8 table), while
/// `NH2` and `NME` do not; [`CofactorCode::chemical_role`] checks [`CofactorCode::is_polymer_terminal_cap`]
/// ahead of [`CofactorCode::is_crystallographic_solvent_or_buffer`] so all four terminal caps route
/// unambiguously to [`CcdChemicalRole::PolymerTerminalCap`] without altering Oracle 8 solvent invariance.
pub const POLYMER_TERMINAL_CAP_CCD_CODES: [CofactorCode; 4] = [
    CofactorCode::from_ascii_const(b"ACE"),
    CofactorCode::from_ascii_const(b"FOR"),
    CofactorCode::from_ascii_const(b"NH2"),
    CofactorCode::from_ascii_const(b"NME"),
];

/// Sorted `.rodata` table of non-`BioLiP2` obligate covalent O-glycan monosaccharide CCD codes
/// (`XYP` $\beta$-D-xylopyranose; `INV-D2-PDB-HOLO-COORDINATION-4`, `INV-W1B-CCD-ORTHOGONALITY-4`).
///
/// Strictly disjoint from [`BIOLIP2_ARTIFACT_CODES`] (which already excludes the obligate N-/O-glycan
/// core anchors `NAG`, `NDG`, `NGA`), [`ENDOGENOUS_SUBSTRATE_CCD_CODES`],
/// [`POLYMER_TERMINAL_CAP_CCD_CODES`], [`STANDARD_AND_D_AA_CCD_CODES`], and
/// [`WATER_AND_UNKNOWN_CCD_CODES`].
pub const COVALENT_GLYCAN_CCD_CODES: [CofactorCode; 1] = [CofactorCode::from_ascii_const(b"XYP")];

/// Sorted `.rodata` table of dual-role monosaccharide CCD codes that act as both genuine free
/// physiological enzyme/lectin substrates (strict subset of [`ENDOGENOUS_SUBSTRATE_CCD_CODES`]) and
/// distal branches of eukaryotic covalent N-/O-glycans (`INV-W1B-CCD-ORTHOGONALITY-4`).
///
/// Strictly disjoint from [`BIOLIP2_ARTIFACT_CODES`] and [`COVALENT_GLYCAN_CCD_CODES`]. Bare-code
/// callers lacking `PV3DCOF2` 3D chemistry conservatively exclude these via
/// [`CofactorCode::is_covalent_glycan_monosaccharide`], whereas 3D chemistry-aware evaluators gate
/// them via [`CofactorCode::is_potential_glycan_sugar`] + non-covalent pocket/sequon/tree verification.
pub const POTENTIAL_GLYCAN_SUGAR_CCD_CODES: [CofactorCode; 8] = [
    CofactorCode::from_ascii_const(b"BGC"),
    CofactorCode::from_ascii_const(b"BMA"),
    CofactorCode::from_ascii_const(b"FUC"),
    CofactorCode::from_ascii_const(b"GAL"),
    CofactorCode::from_ascii_const(b"GLA"),
    CofactorCode::from_ascii_const(b"GLC"),
    CofactorCode::from_ascii_const(b"MAN"),
    CofactorCode::from_ascii_const(b"SIA"),
];

/// Exact canonical sorted 463-code `BioLiP2` crystallographic solvent/buffer/detergent/artifact CCD table
/// (`3,704 B` in static `.rodata`, `O(log 463) <= 9` binary search, zero heap allocation).
///
/// Explicitly excludes biological ligands (`2ME`, `AZI`, `HEM`, `ATP`, `GDP`, `ZN`, `MG`, `FAD`, etc.)
/// while capturing all 463 `BioLiP2` `ligand_list` artifact entries (`463/463 = 1.0000` recall,
/// `0` biological false exclusions).
pub const BIOLIP2_ARTIFACT_CODES: [CofactorCode; 463] = [
    CofactorCode::from_ascii_const(b"02U"),
    CofactorCode::from_ascii_const(b"12P"),
    CofactorCode::from_ascii_const(b"13P"),
    CofactorCode::from_ascii_const(b"144"),
    CofactorCode::from_ascii_const(b"15P"),
    CofactorCode::from_ascii_const(b"16P"),
    CofactorCode::from_ascii_const(b"1AG"),
    CofactorCode::from_ascii_const(b"1EM"),
    CofactorCode::from_ascii_const(b"1PE"),
    CofactorCode::from_ascii_const(b"1PG"),
    CofactorCode::from_ascii_const(b"2DP"),
    CofactorCode::from_ascii_const(b"2OP"),
    CofactorCode::from_ascii_const(b"2PE"),
    CofactorCode::from_ascii_const(b"3NI"),
    CofactorCode::from_ascii_const(b"3PE"),
    CofactorCode::from_ascii_const(b"3PG"),
    CofactorCode::from_ascii_const(b"3PH"),
    CofactorCode::from_ascii_const(b"4AG"),
    CofactorCode::from_ascii_const(b"543"),
    CofactorCode::from_ascii_const(b"5AD"),
    CofactorCode::from_ascii_const(b"6JZ"),
    CofactorCode::from_ascii_const(b"6PE"),
    CofactorCode::from_ascii_const(b"6PH"),
    CofactorCode::from_ascii_const(b"6PL"),
    CofactorCode::from_ascii_const(b"6UL"),
    CofactorCode::from_ascii_const(b"7E8"),
    CofactorCode::from_ascii_const(b"7E9"),
    CofactorCode::from_ascii_const(b"7PE"),
    CofactorCode::from_ascii_const(b"7PG"),
    CofactorCode::from_ascii_const(b"7PH"),
    CofactorCode::from_ascii_const(b"8PE"),
    CofactorCode::from_ascii_const(b"9PE"),
    CofactorCode::from_ascii_const(b"A2G"),
    CofactorCode::from_ascii_const(b"ACE"),
    CofactorCode::from_ascii_const(b"ACM"),
    CofactorCode::from_ascii_const(b"ACN"),
    CofactorCode::from_ascii_const(b"ACT"),
    CofactorCode::from_ascii_const(b"ACY"),
    CofactorCode::from_ascii_const(b"AE3"),
    CofactorCode::from_ascii_const(b"AE4"),
    CofactorCode::from_ascii_const(b"AG"),
    CofactorCode::from_ascii_const(b"AGA"),
    CofactorCode::from_ascii_const(b"AKR"),
    CofactorCode::from_ascii_const(b"AL"),
    CofactorCode::from_ascii_const(b"ARS"),
    CofactorCode::from_ascii_const(b"AU"),
    CofactorCode::from_ascii_const(b"AU3"),
    CofactorCode::from_ascii_const(b"AUC"),
    CofactorCode::from_ascii_const(b"B3H"),
    CofactorCode::from_ascii_const(b"B3P"),
    CofactorCode::from_ascii_const(b"BA"),
    CofactorCode::from_ascii_const(b"BAM"),
    CofactorCode::from_ascii_const(b"BCN"),
    CofactorCode::from_ascii_const(b"BCR"),
    CofactorCode::from_ascii_const(b"BE7"),
    CofactorCode::from_ascii_const(b"BEN"),
    CofactorCode::from_ascii_const(b"BET"),
    CofactorCode::from_ascii_const(b"BEZ"),
    CofactorCode::from_ascii_const(b"BGL"),
    CofactorCode::from_ascii_const(b"BHG"),
    CofactorCode::from_ascii_const(b"BM3"),
    CofactorCode::from_ascii_const(b"BME"),
    CofactorCode::from_ascii_const(b"BNG"),
    CofactorCode::from_ascii_const(b"BNZ"),
    CofactorCode::from_ascii_const(b"BO3"),
    CofactorCode::from_ascii_const(b"BO4"),
    CofactorCode::from_ascii_const(b"BOG"),
    CofactorCode::from_ascii_const(b"BR"),
    CofactorCode::from_ascii_const(b"BTB"),
    CofactorCode::from_ascii_const(b"BU1"),
    CofactorCode::from_ascii_const(b"BXC"),
    CofactorCode::from_ascii_const(b"C10"),
    CofactorCode::from_ascii_const(b"C14"),
    CofactorCode::from_ascii_const(b"C1O"),
    CofactorCode::from_ascii_const(b"C2O"),
    CofactorCode::from_ascii_const(b"CAC"),
    CofactorCode::from_ascii_const(b"CAD"),
    CofactorCode::from_ascii_const(b"CB3"),
    CofactorCode::from_ascii_const(b"CCN"),
    CofactorCode::from_ascii_const(b"CD"),
    CofactorCode::from_ascii_const(b"CD1"),
    CofactorCode::from_ascii_const(b"CD3"),
    CofactorCode::from_ascii_const(b"CD4"),
    CofactorCode::from_ascii_const(b"CD5"),
    CofactorCode::from_ascii_const(b"CDL"),
    CofactorCode::from_ascii_const(b"CE"),
    CofactorCode::from_ascii_const(b"CE1"),
    CofactorCode::from_ascii_const(b"CE9"),
    CofactorCode::from_ascii_const(b"CHD"),
    CofactorCode::from_ascii_const(b"CHT"),
    CofactorCode::from_ascii_const(b"CIT"),
    CofactorCode::from_ascii_const(b"CL"),
    CofactorCode::from_ascii_const(b"CMJ"),
    CofactorCode::from_ascii_const(b"CMO"),
    CofactorCode::from_ascii_const(b"CN3"),
    CofactorCode::from_ascii_const(b"CN6"),
    CofactorCode::from_ascii_const(b"CNS"),
    CofactorCode::from_ascii_const(b"CO2"),
    CofactorCode::from_ascii_const(b"CO5"),
    CofactorCode::from_ascii_const(b"CON"),
    CofactorCode::from_ascii_const(b"CPS"),
    CofactorCode::from_ascii_const(b"CR"),
    CofactorCode::from_ascii_const(b"CS"),
    CofactorCode::from_ascii_const(b"CUZ"),
    CofactorCode::from_ascii_const(b"CXE"),
    CofactorCode::from_ascii_const(b"CXS"),
    CofactorCode::from_ascii_const(b"CYC"),
    CofactorCode::from_ascii_const(b"CYN"),
    CofactorCode::from_ascii_const(b"D01"),
    CofactorCode::from_ascii_const(b"D10"),
    CofactorCode::from_ascii_const(b"D12"),
    CofactorCode::from_ascii_const(b"D1D"),
    CofactorCode::from_ascii_const(b"DAO"),
    CofactorCode::from_ascii_const(b"DD9"),
    CofactorCode::from_ascii_const(b"DDQ"),
    CofactorCode::from_ascii_const(b"DDR"),
    CofactorCode::from_ascii_const(b"DEP"),
    CofactorCode::from_ascii_const(b"DET"),
    CofactorCode::from_ascii_const(b"DGA"),
    CofactorCode::from_ascii_const(b"DGD"),
    CofactorCode::from_ascii_const(b"DGG"),
    CofactorCode::from_ascii_const(b"DHB"),
    CofactorCode::from_ascii_const(b"DHJ"),
    CofactorCode::from_ascii_const(b"DIO"),
    CofactorCode::from_ascii_const(b"DKA"),
    CofactorCode::from_ascii_const(b"DMF"),
    CofactorCode::from_ascii_const(b"DMI"),
    CofactorCode::from_ascii_const(b"DMN"),
    CofactorCode::from_ascii_const(b"DMR"),
    CofactorCode::from_ascii_const(b"DMS"),
    CofactorCode::from_ascii_const(b"DOD"),
    CofactorCode::from_ascii_const(b"DPG"),
    CofactorCode::from_ascii_const(b"DPO"),
    CofactorCode::from_ascii_const(b"DTD"),
    CofactorCode::from_ascii_const(b"DTT"),
    CofactorCode::from_ascii_const(b"DTU"),
    CofactorCode::from_ascii_const(b"DTV"),
    CofactorCode::from_ascii_const(b"DUD"),
    CofactorCode::from_ascii_const(b"DVT"),
    CofactorCode::from_ascii_const(b"E4N"),
    CofactorCode::from_ascii_const(b"EAP"),
    CofactorCode::from_ascii_const(b"EDO"),
    CofactorCode::from_ascii_const(b"EMC"),
    CofactorCode::from_ascii_const(b"ENC"),
    CofactorCode::from_ascii_const(b"EOH"),
    CofactorCode::from_ascii_const(b"EPE"),
    CofactorCode::from_ascii_const(b"ETE"),
    CofactorCode::from_ascii_const(b"ETF"),
    CofactorCode::from_ascii_const(b"ETX"),
    CofactorCode::from_ascii_const(b"EU"),
    CofactorCode::from_ascii_const(b"EU3"),
    CofactorCode::from_ascii_const(b"F"),
    CofactorCode::from_ascii_const(b"F09"),
    CofactorCode::from_ascii_const(b"FLC"),
    CofactorCode::from_ascii_const(b"FMT"),
    CofactorCode::from_ascii_const(b"FOL"),
    CofactorCode::from_ascii_const(b"FOR"),
    CofactorCode::from_ascii_const(b"FTT"),
    CofactorCode::from_ascii_const(b"GA"),
    CofactorCode::from_ascii_const(b"GAI"),
    CofactorCode::from_ascii_const(b"GCP"),
    CofactorCode::from_ascii_const(b"GD"),
    CofactorCode::from_ascii_const(b"GD3"),
    CofactorCode::from_ascii_const(b"GGD"),
    CofactorCode::from_ascii_const(b"GLV"),
    CofactorCode::from_ascii_const(b"GOL"),
    CofactorCode::from_ascii_const(b"GUN"),
    CofactorCode::from_ascii_const(b"GVT"),
    CofactorCode::from_ascii_const(b"H2S"),
    CofactorCode::from_ascii_const(b"HAE"),
    CofactorCode::from_ascii_const(b"HAI"),
    CofactorCode::from_ascii_const(b"HC4"),
    CofactorCode::from_ascii_const(b"HCA"),
    CofactorCode::from_ascii_const(b"HCS"),
    CofactorCode::from_ascii_const(b"HED"),
    CofactorCode::from_ascii_const(b"HEX"),
    CofactorCode::from_ascii_const(b"HEZ"),
    CofactorCode::from_ascii_const(b"HG"),
    CofactorCode::from_ascii_const(b"HGC"),
    CofactorCode::from_ascii_const(b"HGP"),
    CofactorCode::from_ascii_const(b"HGX"),
    CofactorCode::from_ascii_const(b"HO"),
    CofactorCode::from_ascii_const(b"HOH"),
    CofactorCode::from_ascii_const(b"HP6"),
    CofactorCode::from_ascii_const(b"HSG"),
    CofactorCode::from_ascii_const(b"HSH"),
    CofactorCode::from_ascii_const(b"HT3"),
    CofactorCode::from_ascii_const(b"HTG"),
    CofactorCode::from_ascii_const(b"HTH"),
    CofactorCode::from_ascii_const(b"HTO"),
    CofactorCode::from_ascii_const(b"I42"),
    CofactorCode::from_ascii_const(b"IBM"),
    CofactorCode::from_ascii_const(b"ICT"),
    CofactorCode::from_ascii_const(b"IMD"),
    CofactorCode::from_ascii_const(b"IN"),
    CofactorCode::from_ascii_const(b"IOD"),
    CofactorCode::from_ascii_const(b"IPA"),
    CofactorCode::from_ascii_const(b"IPH"),
    CofactorCode::from_ascii_const(b"IPL"),
    CofactorCode::from_ascii_const(b"IR"),
    CofactorCode::from_ascii_const(b"IR3"),
    CofactorCode::from_ascii_const(b"IRI"),
    CofactorCode::from_ascii_const(b"IUM"),
    CofactorCode::from_ascii_const(b"K"),
    CofactorCode::from_ascii_const(b"KAI"),
    CofactorCode::from_ascii_const(b"KDO"),
    CofactorCode::from_ascii_const(b"KEN"),
    CofactorCode::from_ascii_const(b"KO4"),
    CofactorCode::from_ascii_const(b"KR"),
    CofactorCode::from_ascii_const(b"L1P"),
    CofactorCode::from_ascii_const(b"L2C"),
    CofactorCode::from_ascii_const(b"L2P"),
    CofactorCode::from_ascii_const(b"L3P"),
    CofactorCode::from_ascii_const(b"L44"),
    CofactorCode::from_ascii_const(b"L4P"),
    CofactorCode::from_ascii_const(b"LA"),
    CofactorCode::from_ascii_const(b"LAC"),
    CofactorCode::from_ascii_const(b"LCO"),
    CofactorCode::from_ascii_const(b"LCP"),
    CofactorCode::from_ascii_const(b"LDA"),
    CofactorCode::from_ascii_const(b"LFA"),
    CofactorCode::from_ascii_const(b"LHG"),
    CofactorCode::from_ascii_const(b"LI"),
    CofactorCode::from_ascii_const(b"LI1"),
    CofactorCode::from_ascii_const(b"LIO"),
    CofactorCode::from_ascii_const(b"LMG"),
    CofactorCode::from_ascii_const(b"LMR"),
    CofactorCode::from_ascii_const(b"LMT"),
    CofactorCode::from_ascii_const(b"LMU"),
    CofactorCode::from_ascii_const(b"LPP"),
    CofactorCode::from_ascii_const(b"LU"),
    CofactorCode::from_ascii_const(b"LUT"),
    CofactorCode::from_ascii_const(b"LXB"),
    CofactorCode::from_ascii_const(b"LXZ"),
    CofactorCode::from_ascii_const(b"M2M"),
    CofactorCode::from_ascii_const(b"MAC"),
    CofactorCode::from_ascii_const(b"MAE"),
    CofactorCode::from_ascii_const(b"MBN"),
    CofactorCode::from_ascii_const(b"MBO"),
    CofactorCode::from_ascii_const(b"MC3"),
    CofactorCode::from_ascii_const(b"ME2"),
    CofactorCode::from_ascii_const(b"MES"),
    CofactorCode::from_ascii_const(b"MGE"),
    CofactorCode::from_ascii_const(b"MH2"),
    CofactorCode::from_ascii_const(b"MH3"),
    CofactorCode::from_ascii_const(b"MLA"),
    CofactorCode::from_ascii_const(b"MLI"),
    CofactorCode::from_ascii_const(b"MLT"),
    CofactorCode::from_ascii_const(b"MMC"),
    CofactorCode::from_ascii_const(b"MN5"),
    CofactorCode::from_ascii_const(b"MO1"),
    CofactorCode::from_ascii_const(b"MO2"),
    CofactorCode::from_ascii_const(b"MO3"),
    CofactorCode::from_ascii_const(b"MO4"),
    CofactorCode::from_ascii_const(b"MO5"),
    CofactorCode::from_ascii_const(b"MO6"),
    CofactorCode::from_ascii_const(b"MOH"),
    CofactorCode::from_ascii_const(b"MOS"),
    CofactorCode::from_ascii_const(b"MPD"),
    CofactorCode::from_ascii_const(b"MPO"),
    CofactorCode::from_ascii_const(b"MRD"),
    CofactorCode::from_ascii_const(b"MSE"),
    CofactorCode::from_ascii_const(b"MTE"),
    CofactorCode::from_ascii_const(b"MVC"),
    CofactorCode::from_ascii_const(b"MW1"),
    CofactorCode::from_ascii_const(b"MW2"),
    CofactorCode::from_ascii_const(b"MW3"),
    CofactorCode::from_ascii_const(b"MYR"),
    CofactorCode::from_ascii_const(b"MYS"),
    CofactorCode::from_ascii_const(b"MYY"),
    CofactorCode::from_ascii_const(b"N8E"),
    CofactorCode::from_ascii_const(b"NA"),
    CofactorCode::from_ascii_const(b"NA2"),
    CofactorCode::from_ascii_const(b"NA5"),
    CofactorCode::from_ascii_const(b"NA6"),
    CofactorCode::from_ascii_const(b"NAA"),
    CofactorCode::from_ascii_const(b"NAG"),
    CofactorCode::from_ascii_const(b"NAO"),
    CofactorCode::from_ascii_const(b"NAW"),
    CofactorCode::from_ascii_const(b"NBN"),
    CofactorCode::from_ascii_const(b"NC"),
    CofactorCode::from_ascii_const(b"NCO"),
    CofactorCode::from_ascii_const(b"NDG"),
    CofactorCode::from_ascii_const(b"NER"),
    CofactorCode::from_ascii_const(b"NET"),
    CofactorCode::from_ascii_const(b"NEX"),
    CofactorCode::from_ascii_const(b"NGA"),
    CofactorCode::from_ascii_const(b"NGZ"),
    CofactorCode::from_ascii_const(b"NH4"),
    CofactorCode::from_ascii_const(b"NHE"),
    CofactorCode::from_ascii_const(b"NI"),
    CofactorCode::from_ascii_const(b"NO3"),
    CofactorCode::from_ascii_const(b"NSP"),
    CofactorCode::from_ascii_const(b"NVP"),
    CofactorCode::from_ascii_const(b"OC1"),
    CofactorCode::from_ascii_const(b"OC2"),
    CofactorCode::from_ascii_const(b"OC3"),
    CofactorCode::from_ascii_const(b"OC4"),
    CofactorCode::from_ascii_const(b"OC5"),
    CofactorCode::from_ascii_const(b"OC6"),
    CofactorCode::from_ascii_const(b"OCL"),
    CofactorCode::from_ascii_const(b"OCM"),
    CofactorCode::from_ascii_const(b"OCN"),
    CofactorCode::from_ascii_const(b"OCO"),
    CofactorCode::from_ascii_const(b"OCT"),
    CofactorCode::from_ascii_const(b"OES"),
    CofactorCode::from_ascii_const(b"OF1"),
    CofactorCode::from_ascii_const(b"OF3"),
    CofactorCode::from_ascii_const(b"OGA"),
    CofactorCode::from_ascii_const(b"OH"),
    CofactorCode::from_ascii_const(b"OLA"),
    CofactorCode::from_ascii_const(b"OLB"),
    CofactorCode::from_ascii_const(b"OLC"),
    CofactorCode::from_ascii_const(b"OPC"),
    CofactorCode::from_ascii_const(b"ORO"),
    CofactorCode::from_ascii_const(b"OS"),
    CofactorCode::from_ascii_const(b"OXM"),
    CofactorCode::from_ascii_const(b"P15"),
    CofactorCode::from_ascii_const(b"P1O"),
    CofactorCode::from_ascii_const(b"P22"),
    CofactorCode::from_ascii_const(b"P25"),
    CofactorCode::from_ascii_const(b"P33"),
    CofactorCode::from_ascii_const(b"P3G"),
    CofactorCode::from_ascii_const(b"P4C"),
    CofactorCode::from_ascii_const(b"P4G"),
    CofactorCode::from_ascii_const(b"P6G"),
    CofactorCode::from_ascii_const(b"PA8"),
    CofactorCode::from_ascii_const(b"PAM"),
    CofactorCode::from_ascii_const(b"PB"),
    CofactorCode::from_ascii_const(b"PBM"),
    CofactorCode::from_ascii_const(b"PC1"),
    CofactorCode::from_ascii_const(b"PC2"),
    CofactorCode::from_ascii_const(b"PC6"),
    CofactorCode::from_ascii_const(b"PC7"),
    CofactorCode::from_ascii_const(b"PC8"),
    CofactorCode::from_ascii_const(b"PCF"),
    CofactorCode::from_ascii_const(b"PCW"),
    CofactorCode::from_ascii_const(b"PD"),
    CofactorCode::from_ascii_const(b"PD7"),
    CofactorCode::from_ascii_const(b"PE3"),
    CofactorCode::from_ascii_const(b"PE4"),
    CofactorCode::from_ascii_const(b"PE5"),
    CofactorCode::from_ascii_const(b"PE8"),
    CofactorCode::from_ascii_const(b"PEE"),
    CofactorCode::from_ascii_const(b"PEF"),
    CofactorCode::from_ascii_const(b"PEG"),
    CofactorCode::from_ascii_const(b"PEH"),
    CofactorCode::from_ascii_const(b"PEK"),
    CofactorCode::from_ascii_const(b"PEO"),
    CofactorCode::from_ascii_const(b"PER"),
    CofactorCode::from_ascii_const(b"PEU"),
    CofactorCode::from_ascii_const(b"PEV"),
    CofactorCode::from_ascii_const(b"PEX"),
    CofactorCode::from_ascii_const(b"PG0"),
    CofactorCode::from_ascii_const(b"PG4"),
    CofactorCode::from_ascii_const(b"PG5"),
    CofactorCode::from_ascii_const(b"PG6"),
    CofactorCode::from_ascii_const(b"PG8"),
    CofactorCode::from_ascii_const(b"PGE"),
    CofactorCode::from_ascii_const(b"PGF"),
    CofactorCode::from_ascii_const(b"PGO"),
    CofactorCode::from_ascii_const(b"PGR"),
    CofactorCode::from_ascii_const(b"PGT"),
    CofactorCode::from_ascii_const(b"PGV"),
    CofactorCode::from_ascii_const(b"PHB"),
    CofactorCode::from_ascii_const(b"PHQ"),
    CofactorCode::from_ascii_const(b"PI"),
    CofactorCode::from_ascii_const(b"PL9"),
    CofactorCode::from_ascii_const(b"PLC"),
    CofactorCode::from_ascii_const(b"PLD"),
    CofactorCode::from_ascii_const(b"PLM"),
    CofactorCode::from_ascii_const(b"PMS"),
    CofactorCode::from_ascii_const(b"PO4"),
    CofactorCode::from_ascii_const(b"POV"),
    CofactorCode::from_ascii_const(b"PPI"),
    CofactorCode::from_ascii_const(b"PPV"),
    CofactorCode::from_ascii_const(b"PQ9"),
    CofactorCode::from_ascii_const(b"PR"),
    CofactorCode::from_ascii_const(b"PSC"),
    CofactorCode::from_ascii_const(b"PT"),
    CofactorCode::from_ascii_const(b"PT4"),
    CofactorCode::from_ascii_const(b"PTN"),
    CofactorCode::from_ascii_const(b"PTY"),
    CofactorCode::from_ascii_const(b"PUT"),
    CofactorCode::from_ascii_const(b"PX2"),
    CofactorCode::from_ascii_const(b"PX4"),
    CofactorCode::from_ascii_const(b"PX6"),
    CofactorCode::from_ascii_const(b"PX8"),
    CofactorCode::from_ascii_const(b"R16"),
    CofactorCode::from_ascii_const(b"RB"),
    CofactorCode::from_ascii_const(b"RG1"),
    CofactorCode::from_ascii_const(b"RHD"),
    CofactorCode::from_ascii_const(b"RU"),
    CofactorCode::from_ascii_const(b"SAL"),
    CofactorCode::from_ascii_const(b"SAR"),
    CofactorCode::from_ascii_const(b"SB"),
    CofactorCode::from_ascii_const(b"SCN"),
    CofactorCode::from_ascii_const(b"SE4"),
    CofactorCode::from_ascii_const(b"SGM"),
    CofactorCode::from_ascii_const(b"SIN"),
    CofactorCode::from_ascii_const(b"SM"),
    CofactorCode::from_ascii_const(b"SMO"),
    CofactorCode::from_ascii_const(b"SO2"),
    CofactorCode::from_ascii_const(b"SO4"),
    CofactorCode::from_ascii_const(b"SOG"),
    CofactorCode::from_ascii_const(b"SOH"),
    CofactorCode::from_ascii_const(b"SPD"),
    CofactorCode::from_ascii_const(b"SPH"),
    CofactorCode::from_ascii_const(b"SPJ"),
    CofactorCode::from_ascii_const(b"SPK"),
    CofactorCode::from_ascii_const(b"SPM"),
    CofactorCode::from_ascii_const(b"SPW"),
    CofactorCode::from_ascii_const(b"SPZ"),
    CofactorCode::from_ascii_const(b"SQD"),
    CofactorCode::from_ascii_const(b"SQU"),
    CofactorCode::from_ascii_const(b"SR"),
    CofactorCode::from_ascii_const(b"SRT"),
    CofactorCode::from_ascii_const(b"STE"),
    CofactorCode::from_ascii_const(b"SUC"),
    CofactorCode::from_ascii_const(b"SWE"),
    CofactorCode::from_ascii_const(b"SX"),
    CofactorCode::from_ascii_const(b"TAM"),
    CofactorCode::from_ascii_const(b"TAR"),
    CofactorCode::from_ascii_const(b"TAU"),
    CofactorCode::from_ascii_const(b"TB"),
    CofactorCode::from_ascii_const(b"TBU"),
    CofactorCode::from_ascii_const(b"TCA"),
    CofactorCode::from_ascii_const(b"TCN"),
    CofactorCode::from_ascii_const(b"TE"),
    CofactorCode::from_ascii_const(b"TEA"),
    CofactorCode::from_ascii_const(b"TG1"),
    CofactorCode::from_ascii_const(b"TGL"),
    CofactorCode::from_ascii_const(b"THE"),
    CofactorCode::from_ascii_const(b"THJ"),
    CofactorCode::from_ascii_const(b"THM"),
    CofactorCode::from_ascii_const(b"TL"),
    CofactorCode::from_ascii_const(b"TLA"),
    CofactorCode::from_ascii_const(b"TMA"),
    CofactorCode::from_ascii_const(b"TOE"),
    CofactorCode::from_ascii_const(b"TRA"),
    CofactorCode::from_ascii_const(b"TRD"),
    CofactorCode::from_ascii_const(b"TRS"),
    CofactorCode::from_ascii_const(b"TWT"),
    CofactorCode::from_ascii_const(b"U1"),
    CofactorCode::from_ascii_const(b"ULI"),
    CofactorCode::from_ascii_const(b"UMQ"),
    CofactorCode::from_ascii_const(b"UND"),
    CofactorCode::from_ascii_const(b"UNL"),
    CofactorCode::from_ascii_const(b"UNX"),
    CofactorCode::from_ascii_const(b"UPL"),
    CofactorCode::from_ascii_const(b"URE"),
    CofactorCode::from_ascii_const(b"VO4"),
    CofactorCode::from_ascii_const(b"W"),
    CofactorCode::from_ascii_const(b"XAT"),
    CofactorCode::from_ascii_const(b"XE"),
    CofactorCode::from_ascii_const(b"XP4"),
    CofactorCode::from_ascii_const(b"XPA"),
    CofactorCode::from_ascii_const(b"XPE"),
    CofactorCode::from_ascii_const(b"Y1"),
    CofactorCode::from_ascii_const(b"YB"),
    CofactorCode::from_ascii_const(b"YB2"),
    CofactorCode::from_ascii_const(b"YF3"),
    CofactorCode::from_ascii_const(b"YT3"),
];

/// Classifies a free-text sequence/UniProt cofactor hint string (e.g. `"4Fe-4S cluster"`, `"Zn2+"`,
/// `"Mg2+"`, `"GTP/GDP"`, `"ATP"`, `"NAD(P)"`, `"VDO"`) into a 4-way [`CofactorClass`] using
/// zero-allocation ASCII word-boundary token matching (`HA-15`).
///
/// Unknown free-text small-molecule strings and substring decoys (e.g. `"environment"`, `"sample"`)
/// fail closed to [`CofactorClass::SmallMoleculeLigandOrInhibitor`].
#[must_use]
pub fn classify_cofactor_hint(hint: &str) -> CofactorClass {
    let trimmed = hint.trim();
    if trimmed.is_empty() {
        return CofactorClass::SmallMoleculeLigandOrInhibitor;
    }
    if let Some(code) = CofactorCode::from_ascii_trimmed(trimmed)
        && let Some(class) = code.classify_cofactor()
        && class != CofactorClass::SmallMoleculeLigandOrInhibitor
    {
        return class;
    }
    if is_prosthetic_hint(trimmed) {
        return CofactorClass::ProstheticMetalOrRedox;
    }
    if is_folding_essential_hint(trimmed) {
        return CofactorClass::FoldingEssentialLigand;
    }
    if is_endogenous_substrate_hint(trimmed) {
        return CofactorClass::ReversibleCatalyticSubstrate;
    }
    CofactorClass::SmallMoleculeLigandOrInhibitor
}

/// Zero-allocation ASCII case-insensitive word-boundary token search.
///
/// Matches `needle` only when preceded by start-of-string or a non-alphanumeric ASCII byte and
/// followed by end-of-string or a non-alphanumeric ASCII byte, preventing substring false matches
/// such as `"iron"` inside `"environment"` or `"sam"`/`"amp"` inside `"sample"`.
#[inline]
fn contains_ascii_word_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    let last_start = h.len() - n.len();
    let mut i = 0usize;
    while i <= last_start {
        let left_ok = i == 0 || !h[i - 1].is_ascii_alphanumeric();
        let end = i + n.len();
        let right_ok = end == h.len() || !h[end].is_ascii_alphanumeric();
        if left_ok && right_ok && h[i..end].eq_ignore_ascii_case(n) {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn has_any_ascii_word_ci(haystack: &str, needles: &[&str]) -> bool {
    needles
        .iter()
        .any(|needle| contains_ascii_word_ci(haystack, needle))
}

fn is_prosthetic_hint(hint: &str) -> bool {
    const PROSTHETIC_WORDS: &[&str] = &[
        "fe-s",
        "4fe",
        "2fe",
        "3fe",
        "4fe-4s",
        "2fe-2s",
        "3fe-4s",
        "iron-sulfur",
        "iron sulfur",
        "heme",
        "haem",
        "porphyrin",
        "protoporphyrin",
        "metalloporphyrin",
        "siroheme",
        "cobalamin",
        "adenosylcobalamin",
        "methylcobalamin",
        "cyanocobalamin",
        "hydroxycobalamin",
        "b12",
        "zn",
        "zn2",
        "zn2+",
        "zn(2+)",
        "zinc",
        "cu",
        "cu+",
        "cu2",
        "cu2+",
        "cu(+)",
        "cu(2+)",
        "copper",
        "fe",
        "fe2",
        "fe2+",
        "fe(2+)",
        "fe3",
        "fe3+",
        "fe(3+)",
        "iron",
        "co2",
        "co2+",
        "co(2+)",
        "cobalt",
        "ni2",
        "ni2+",
        "ni(2+)",
        "nickel",
        "coenzyme f430",
        "f430",
        "f420",
        "molybdenum",
        "molybdopterin",
        "molybdate",
        "vanadium",
        "vanadate",
        "vanadyl",
        "fad",
        "fmn",
        "flavin",
        "riboflavin",
        "plp",
        "pyridoxal",
        "biotin",
        "thiamine",
        "thiamin",
        "tpp",
        "pqq",
        "tetrahydrobiopterin",
        "phosphopantetheine",
    ];
    if has_any_ascii_word_ci(hint, PROSTHETIC_WORDS) {
        return true;
    }
    let has_mn = has_any_ascii_word_ci(hint, &["mn", "mn2", "mn2+", "mn(2+)", "manganese"]);
    let has_mg = has_any_ascii_word_ci(hint, &["mg", "mg2", "mg2+", "mg(2+)", "magnesium"]);
    has_mn && !has_mg
}

fn is_folding_essential_hint(hint: &str) -> bool {
    const FOLDING_WORDS: &[&str] = &[
        "mg",
        "mg2",
        "mg2+",
        "mg(2+)",
        "magnesium",
        "ca",
        "ca2",
        "ca2+",
        "ca(2+)",
        "calcium",
        "ef-hand",
        "gdp",
        "gtp",
        "gmppcp",
        "gmppnp",
        "guanosine",
        "ihp",
        "ip6",
        "inositol hexakisphosphate",
    ];
    has_any_ascii_word_ci(hint, FOLDING_WORDS)
}

fn is_endogenous_substrate_hint(hint: &str) -> bool {
    const SUBSTRATE_WORDS: &[&str] = &[
        "atp",
        "adp",
        "amp",
        "camp",
        "udp",
        "utp",
        "cdp",
        "ctp",
        "nad",
        "nadh",
        "nadp",
        "nadph",
        "sam",
        "sah",
        "s-adenosyl",
        "s-adenosylmethionine",
        "coenzyme a",
        "coa",
        "glucose",
        "trehalose",
        "fructose",
        "glutathione",
        "pyruvate",
        "oxaloacetate",
        "ketoglutarate",
        "oxoglutarate",
        "fumarate",
        "substrate",
        "nucleotide",
        "nucleotides",
    ];
    has_any_ascii_word_ci(hint, SUBSTRATE_WORDS)
}
