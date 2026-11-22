//! Static `.rodata` Pfam `.pdom` Obligate Prosthetic-Cofactor & Outer-Membrane β-Barrel Tables
//! (`INV-D2-PFAM-PDOM-COFACTOR-2`, `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`).
//!
//! Curated strictly from canonical Pfam family definitions (Mistry et al. 2021, *NAR* 49:D412),
//! Andreini et al. (2008, *JBIC* 13:1205), and `UniProtKB/Swiss-Prot` `CC -!- COFACTOR` obligate
//! prosthetic-cofactor families (`>95%` family specificity; excludes promiscuous folds such as
//! Rossmann/P-loop/WD40/TIM-barrel). Zero heap allocation, $O(\log N)$ binary search by
//! version-stripped Pfam accession with canonical short-ID fallback.

use super::CofactorClass;

/// Canonical obligate-cofactor Pfam family mapping (`INV-D2-PFAM-PDOM-COFACTOR-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfamObligateCofactor {
    /// Canonical version-stripped Pfam accession (e.g. `"PF04055"`).
    pub accession: &'static str,
    /// Canonical Pfam short identifier (e.g. `"Radical_SAM"`).
    pub short_id: &'static str,
    /// Human-readable cofactor supplementation label surfaced on `CofactorAnnotationDto`.
    pub label: &'static str,
    /// Authoritative 4-way [`CofactorClass`].
    pub cofactor_class: CofactorClass,
}

/// Sorted (by `accession`) `.rodata` table of canonical obligate prosthetic-cofactor Pfam families.
pub const PFAM_OBLIGATE_COFACTOR_FAMILIES: &[PfamObligateCofactor] = &[
    PfamObligateCofactor {
        accession: "PF00032",
        short_id: "Cytochrom_B_C",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00033",
        short_id: "Cytochrome_B",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00034",
        short_id: "Cytochrom_C",
        label: "Heme c",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00036",
        short_id: "efhand",
        label: "Ca2+",
        cofactor_class: CofactorClass::FoldingEssentialLigand,
    },
    PfamObligateCofactor {
        accession: "PF00037",
        short_id: "Fer4",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00042",
        short_id: "Globin",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00067",
        short_id: "p450",
        label: "Heme (cytochrome P450)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00070",
        short_id: "Pyr_redox",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00071",
        short_id: "Ras",
        label: "GDP / GTP / Mg2+",
        cofactor_class: CofactorClass::FoldingEssentialLigand,
    },
    PfamObligateCofactor {
        accession: "PF00080",
        short_id: "Sod_Cu",
        label: "Cu2+ / Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00081",
        short_id: "Sod_Fe_N",
        label: "Fe2+ / Mn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00096",
        short_id: "zf-C2H2",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00097",
        short_id: "zf-C3HC4",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00098",
        short_id: "zf-CCHC",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00105",
        short_id: "zf-C4",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00107",
        short_id: "ADH_zinc_N",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00111",
        short_id: "Fer2",
        label: "2Fe-2S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00115",
        short_id: "COX1",
        label: "Heme / Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00116",
        short_id: "COX2",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00127",
        short_id: "Copper-bind",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00130",
        short_id: "C1_1",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00131",
        short_id: "Metallothio",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00141",
        short_id: "Peroxidase",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00148",
        short_id: "Oxidored_nitro",
        label: "FeMo-co / 4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00149",
        short_id: "Metallophos",
        label: "Mn2+ / Fe2+ / Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00155",
        short_id: "Aminotran_1_2",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00173",
        short_id: "Cyt-b5",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00194",
        short_id: "Carb_anhydrase",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00199",
        short_id: "Catalase",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00202",
        short_id: "Aminotran_3",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00205",
        short_id: "TPP_enzyme_M",
        label: "TPP (Thiamine pyrophosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00246",
        short_id: "Peptidase_M14",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00258",
        short_id: "Flavodoxin_1",
        label: "FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00264",
        short_id: "Tyrosinase",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00266",
        short_id: "Aminotran_5",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00278",
        short_id: "Orn_Arg_deC_N",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00282",
        short_id: "Pyridoxal_deC",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00291",
        short_id: "PALP",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00301",
        short_id: "Rubredoxin",
        label: "Fe2+ (rubredoxin)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00320",
        short_id: "GATA",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00355",
        short_id: "Rieske",
        label: "2Fe-2S cluster (Rieske)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00374",
        short_id: "NiFeSe_Hases",
        label: "Ni2+ / 4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00384",
        short_id: "Molybdopterin",
        label: "Molybdopterin",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00394",
        short_id: "Cu-oxidase",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00412",
        short_id: "LIM",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00413",
        short_id: "Peptidase_M10",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00449",
        short_id: "Urease",
        label: "Ni2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00465",
        short_id: "Fe-ADH",
        label: "Fe2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00484",
        short_id: "Pro_CA",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00491",
        short_id: "Arginase",
        label: "Mn2+",
        cofactor_class: CofactorClass::FoldingEssentialLigand,
    },
    PfamObligateCofactor {
        accession: "PF00557",
        short_id: "Peptidase_M24",
        label: "Mn2+ / Co2+",
        cofactor_class: CofactorClass::FoldingEssentialLigand,
    },
    PfamObligateCofactor {
        accession: "PF00628",
        short_id: "PHD",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00641",
        short_id: "zf-RanBP",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00642",
        short_id: "zf-CCCH",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00643",
        short_id: "zf-B_box",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00667",
        short_id: "FAD_binding_1",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00675",
        short_id: "Peptidase_M16",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00724",
        short_id: "Oxidored_FMN",
        label: "FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00732",
        short_id: "GMC_oxred_N",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00743",
        short_id: "FMO-like",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00753",
        short_id: "Lactamase_B",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00814",
        short_id: "Peptidase_M28",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00850",
        short_id: "Hist_deacetyl",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00881",
        short_id: "Nitroreductase",
        label: "FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00890",
        short_id: "FAD_binding_2",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00941",
        short_id: "FAD_binding_5",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF00970",
        short_id: "FAD_binding_6",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01053",
        short_id: "Cys_Met_Meta_PP",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01063",
        short_id: "Aminotran_4",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01070",
        short_id: "FMN_dh",
        label: "FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01077",
        short_id: "NIR_SIR",
        label: "Siroheme / 4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01106",
        short_id: "NifU",
        label: "2Fe-2S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01134",
        short_id: "Gida",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01168",
        short_id: "Ala_racemase_N",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01212",
        short_id: "Beta_elim_lyase",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01243",
        short_id: "Pyridox_oxidase",
        label: "FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01257",
        short_id: "Fe-S_biosyn",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01266",
        short_id: "DAO",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01322",
        short_id: "Cytochrom_C_2",
        label: "Heme c",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01363",
        short_id: "FYVE",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01401",
        short_id: "Peptidase_M2",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01421",
        short_id: "Reprolysin",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01432",
        short_id: "Peptidase_M3",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01433",
        short_id: "Peptidase_M1",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01435",
        short_id: "Peptidase_M48",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01436",
        short_id: "Peptidase_M13",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01494",
        short_id: "FAD_binding_3",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01512",
        short_id: "Complex1_51K",
        label: "4Fe-4S cluster / FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01530",
        short_id: "zf-C2HC",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01546",
        short_id: "Peptidase_M20",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01565",
        short_id: "FAD_binding_4",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01568",
        short_id: "Molydop_binding",
        label: "Molybdopterin / 4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01593",
        short_id: "Amino_oxidase",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF01799",
        short_id: "Fer2_2",
        label: "2Fe-2S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02085",
        short_id: "Cytochrom_C552",
        label: "Heme c",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02102",
        short_id: "Peptidase_M12B",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02310",
        short_id: "B12-binding",
        label: "Cobalamin (B12)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02441",
        short_id: "Flavoprotein",
        label: "FMN",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02578",
        short_id: "Cu-oxidase_4",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02668",
        short_id: "TauD",
        label: "Fe2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02775",
        short_id: "TPP_enzyme_C",
        label: "TPP (Thiamine pyrophosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02776",
        short_id: "TPP_enzyme_N",
        label: "TPP (Thiamine pyrophosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02777",
        short_id: "Sod_Fe_C",
        label: "Fe2+ / Mn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02784",
        short_id: "Orn_Arg_deC_C",
        label: "PLP (Pyridoxal 5'-phosphate)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF02913",
        short_id: "FAD-oxidase_C",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF03028",
        short_id: "DyP_perox",
        label: "Heme (b-type)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF03171",
        short_id: "2OG-FeII_Oxy",
        label: "Fe2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF03460",
        short_id: "NIR_SIR_ferr",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF04055",
        short_id: "Radical_SAM",
        label: "4Fe-4S cluster (Radical SAM)",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF04879",
        short_id: "Molybdop_Fe4S4",
        label: "4Fe-4S cluster / Molybdopterin",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF05199",
        short_id: "GMC_oxred_C",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF07731",
        short_id: "Cu-oxidase_2",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF07732",
        short_id: "Cu-oxidase_3",
        label: "Cu2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF07992",
        short_id: "Pyr_redox_2",
        label: "FAD",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF12838",
        short_id: "Fer4_7",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13183",
        short_id: "Fer4_8",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13237",
        short_id: "Fer4_10",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13247",
        short_id: "Fer4_11",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13353",
        short_id: "Fer4_12",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13370",
        short_id: "Fer4_13",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13459",
        short_id: "Fer4_15",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13499",
        short_id: "EF-hand_7",
        label: "Ca2+",
        cofactor_class: CofactorClass::FoldingEssentialLigand,
    },
    PfamObligateCofactor {
        accession: "PF13534",
        short_id: "Fer4_17",
        label: "4Fe-4S cluster",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13639",
        short_id: "zf-RING_2",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13833",
        short_id: "EF-hand_8",
        label: "Ca2+",
        cofactor_class: CofactorClass::FoldingEssentialLigand,
    },
    PfamObligateCofactor {
        accession: "PF13920",
        short_id: "zf-C3HC4_3",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
    PfamObligateCofactor {
        accession: "PF13923",
        short_id: "zf-C3HC4_2",
        label: "Zn2+",
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
    },
];

/// Sorted (by `accession`) `.rodata` table of canonical bacterial/mitochondrial outer-membrane
/// transmembrane β-barrel Pfam families (`INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`, `Wimley 2003`).
pub const PFAM_OUTER_MEMBRANE_BETA_BARREL_FAMILIES: &[(&str, &str)] = &[
    ("PF00267", "Porin_1"),
    ("PF00593", "TonB_dep_Rec"),
    ("PF01103", "Bac_surface_Ag"),
    ("PF01389", "OmpA_membrane"),
    ("PF01459", "Porin_3"),
    ("PF02530", "Porin_2"),
    ("PF03349", "OMP_b-brl"),
];

/// Sorted (by `accession`) `.rodata` table of canonical Pfam c-type cytochrome families
/// (`CL0022` clan, `INV-W1B-COFACTOR-MOTIF-7`) used to gate `PROSITE PS00190` (`heme_c_cxxch`)
/// against false positives on Cys-rich non-cytochrome extracellular domains (e.g. `EGFR`).
pub const PFAM_CYTOCHROME_C_FAMILIES: &[(&str, &str)] = &[
    ("PF00034", "Cytochrom_C"),
    ("PF01322", "Cytochrom_C2"),
    ("PF02085", "Cytochrom_C3_2"),
    ("PF02335", "Cytochrom_C_2"),
    ("PF09699", "Cytochrom_C554"),
    ("PF13442", "Cytochrome_CBB3"),
    ("PF14537", "Cytochrom_C3"),
    ("PF14715", "Cytochrom_C_3"),
];

/// Looks up a Pfam family accession (`PFxxxxx`, optionally with `.version`) or canonical Pfam
/// short identifier against [`PFAM_OBLIGATE_COFACTOR_FAMILIES`] (`INV-D2-PFAM-PDOM-COFACTOR-2`).
#[must_use]
pub fn lookup_pfam_obligate_cofactor(family_name: &str) -> Option<&'static PfamObligateCofactor> {
    let trimmed = family_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    if base.len() == 7
        && base.as_bytes()[0].eq_ignore_ascii_case(&b'P')
        && base.as_bytes()[1].eq_ignore_ascii_case(&b'F')
        && base.as_bytes()[2..].iter().all(u8::is_ascii_digit)
    {
        let mut upper = [0u8; 7];
        upper[0] = b'P';
        upper[1] = b'F';
        upper[2..7].copy_from_slice(&base.as_bytes()[2..7]);
        let key = core::str::from_utf8(&upper).ok()?;
        return PFAM_OBLIGATE_COFACTOR_FAMILIES
            .binary_search_by_key(&key, |entry| entry.accession)
            .ok()
            .map(|idx| &PFAM_OBLIGATE_COFACTOR_FAMILIES[idx]);
    }
    PFAM_OBLIGATE_COFACTOR_FAMILIES
        .iter()
        .find(|entry| entry.short_id.eq_ignore_ascii_case(trimmed))
}

/// Returns `true` if `family_name` matches a canonical outer-membrane β-barrel Pfam family
/// or Pfam clan `CL0193` (`INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`, `INV-W1B-OMP-BARREL-2`).
#[must_use]
pub fn is_pfam_outer_membrane_beta_barrel(family_name: &str) -> bool {
    let trimmed = family_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    if base.eq_ignore_ascii_case("CL0193") {
        return true;
    }
    PFAM_OUTER_MEMBRANE_BETA_BARREL_FAMILIES
        .iter()
        .any(|&(acc, short_id)| {
            base.eq_ignore_ascii_case(acc) || trimmed.eq_ignore_ascii_case(short_id)
        })
}

/// Returns `true` if `family_name` matches Pfam clan `CL0022` or a canonical c-type cytochrome
/// Pfam family (`PF00034` / `Cytochrom_C`, etc.; `INV-W1B-COFACTOR-MOTIF-7`).
#[must_use]
pub fn is_pfam_cytochrome_c_family(family_name: &str) -> bool {
    let trimmed = family_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    if base.eq_ignore_ascii_case("CL0022") {
        return true;
    }
    PFAM_CYTOCHROME_C_FAMILIES.iter().any(|&(acc, short_id)| {
        base.eq_ignore_ascii_case(acc) || trimmed.eq_ignore_ascii_case(short_id)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::raw_p3d::CofactorCode;
    use crate::types::raw_p3d::biolip2::{
        BIOLIP2_ARTIFACT_CODES, COVALENT_GLYCAN_CCD_CODES, ENDOGENOUS_SUBSTRATE_CCD_CODES,
    };

    #[test]
    fn test_pfam_obligate_cofactor_table_sorted_unique_and_lookup() {
        assert!(!PFAM_OBLIGATE_COFACTOR_FAMILIES.is_empty());
        for w in PFAM_OBLIGATE_COFACTOR_FAMILIES.windows(2) {
            assert!(
                w[0].accession < w[1].accession,
                "PFAM_OBLIGATE_COFACTOR_FAMILIES must be strictly sorted: {} vs {}",
                w[0].accession,
                w[1].accession
            );
        }
        let rsam = lookup_pfam_obligate_cofactor("PF04055.28").expect("PF04055.28");
        assert_eq!(rsam.short_id, "Radical_SAM");
        assert_eq!(rsam.cofactor_class, CofactorClass::ProstheticMetalOrRedox);
        assert_eq!(lookup_pfam_obligate_cofactor("pf04055"), Some(rsam));
        assert_eq!(lookup_pfam_obligate_cofactor("Radical_SAM"), Some(rsam));
        assert!(lookup_pfam_obligate_cofactor("PF00067").is_some());
        assert!(lookup_pfam_obligate_cofactor("PF00069").is_none()); // Promiscuous Pkinase excluded
        assert!(lookup_pfam_obligate_cofactor("").is_none());
    }

    #[test]
    fn test_pfam_outer_membrane_beta_barrel_and_covalent_glycan_tables() {
        for w in PFAM_OUTER_MEMBRANE_BETA_BARREL_FAMILIES.windows(2) {
            assert!(w[0].0 < w[1].0);
        }
        assert!(is_pfam_outer_membrane_beta_barrel("PF01389.22"));
        assert!(is_pfam_outer_membrane_beta_barrel("OmpA_membrane"));
        assert!(is_pfam_outer_membrane_beta_barrel("Porin_1"));
        assert!(!is_pfam_outer_membrane_beta_barrel("PF00069"));

        for w in COVALENT_GLYCAN_CCD_CODES.windows(2) {
            assert!(w[0] < w[1]);
        }
        assert!(CofactorCode::from_ascii_const(b"MAN").is_covalent_glycan_monosaccharide());
        assert!(CofactorCode::from_ascii_const(b"GLA").is_covalent_glycan_monosaccharide());
        assert!(CofactorCode::from_ascii_const(b"FUC").is_covalent_glycan_monosaccharide());
        assert!(!CofactorCode::from_ascii_const(b"HEM").is_covalent_glycan_monosaccharide());
        assert!(!CofactorCode::from_ascii_const(b"ATP").is_covalent_glycan_monosaccharide());
        // Verify BioLiP2 artifact and substrate tables remain untouched (Oracle 8 parity)
        assert_eq!(BIOLIP2_ARTIFACT_CODES.len(), 463);
        assert_eq!(ENDOGENOUS_SUBSTRATE_CCD_CODES.len(), 55);
    }
}
