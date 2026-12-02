//! Composable Scientific Query Playbook (`@preset:<id>`, `INV-QUERY-PLAYBOOK-PRESETS`).
//!
//! Defines `30` categorized, multi-clause scientific queries over canonical `WHERE` fields
//! (`INV-DSL-CANONICAL-FIELDS-1`) and `@<motif>` catalog handles (`INV-NAMED-MOTIF-CATALOG`).
//! Any preset can be expanded inline inside `FilterExpr::parse` via `@preset:<id>` and composed
//! with arbitrary boolean predicates (`@preset:cytosolic_cys_free AND tax_id = 9606`).

use serde::{Deserialize, Serialize};

/// Closed domain category for [`QueryPresetEntry`] (`INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryPresetCategory {
    ConstructEngineering = 1,
    CatalyticMotifs = 2,
    CofactorAndMetal3D = 3,
    StructuralHingeAnd3D = 4,
    DomainArchitecture = 5,
    TaxonomicComparative = 6,
}

const _: () = assert!(core::mem::size_of::<Option<QueryPresetCategory>>() == 1);

impl QueryPresetCategory {
    pub const ALL: [Self; 6] = [
        Self::ConstructEngineering,
        Self::CatalyticMotifs,
        Self::CofactorAndMetal3D,
        Self::StructuralHingeAnd3D,
        Self::DomainArchitecture,
        Self::TaxonomicComparative,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstructEngineering => "construct_engineering",
            Self::CatalyticMotifs => "catalytic_motifs",
            Self::CofactorAndMetal3D => "cofactor_and_metal_3d",
            Self::StructuralHingeAnd3D => "structural_hinge_and_3d",
            Self::DomainArchitecture => "domain_architecture",
            Self::TaxonomicComparative => "taxonomic_comparative",
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstructEngineering => "Construct & Expression Engineering",
            Self::CatalyticMotifs => "Catalytic & Active-Site Motifs",
            Self::CofactorAndMetal3D => "Cofactor, Heme & 3D Metal Sites",
            Self::StructuralHingeAnd3D => "3D Confidence, Hinges & Compactness",
            Self::DomainArchitecture => "Multi-Domain & Repeat Architectures",
            Self::TaxonomicComparative => "Taxonomic, Extremophile & Viral Mining",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("all") {
            return None;
        }
        match s.to_ascii_lowercase().as_str() {
            "construct_engineering" | "construct" | "engineering" | "expression" => {
                Some(Self::ConstructEngineering)
            }
            "catalytic_motifs" | "catalytic" | "motifs" | "enzyme" => Some(Self::CatalyticMotifs),
            "cofactor_and_metal_3d" | "cofactor" | "metal" | "constellation" => {
                Some(Self::CofactorAndMetal3D)
            }
            "structural_hinge_and_3d" | "structural" | "3d" | "hinge" => {
                Some(Self::StructuralHingeAnd3D)
            }
            "domain_architecture" | "architecture" | "domain" | "arch" => {
                Some(Self::DomainArchitecture)
            }
            "taxonomic_comparative" | "taxonomic" | "taxonomy" | "comparative" => {
                Some(Self::TaxonomicComparative)
            }
            _ => None,
        }
    }
}

/// Static `.rodata` entry in [`SCIENTIFIC_QUERY_PLAYBOOK`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct QueryPresetEntry {
    pub id: &'static str,
    pub category: QueryPresetCategory,
    pub title: &'static str,
    pub where_expr: &'static str,
    pub description: &'static str,
    pub recommended_sort: Option<&'static str>,
}

impl QueryPresetEntry {
    #[inline]
    #[must_use]
    pub fn to_dto(self) -> QueryPresetDto {
        QueryPresetDto {
            handle: format!("@preset:{}", self.id),
            id: self.id,
            category: self.category,
            category_label: self.category.label(),
            title: self.title,
            where_expr: self.where_expr,
            description: self.description,
            recommended_sort: self.recommended_sort,
        }
    }
}

/// Wire DTO for a single playbook query returned over REST or MCP resources.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct QueryPresetDto {
    pub handle: String,
    pub id: &'static str,
    pub category: QueryPresetCategory,
    pub category_label: &'static str,
    pub title: &'static str,
    pub where_expr: &'static str,
    pub description: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_sort: Option<&'static str>,
}

/// Static `.rodata` playbook of `30` scientific & protein-engineering queries (`INV-QUERY-PLAYBOOK-PRESETS`).
pub const SCIENTIFIC_QUERY_PLAYBOOK: [QueryPresetEntry; 30] = [
    // 1. ConstructEngineering (6)
    QueryPresetEntry {
        id: "cytosolic_cys_free",
        category: QueryPresetCategory::ConstructEngineering,
        title: "Cys-Free Soluble Cytosolic Expressors",
        where_expr: "cys = 0 AND gravy < -0.2 AND max_hydro_19 < 1.2 AND pi NOT IN 6.5..8.0 AND seq_entropy >= 3.2",
        description: "Zero-cysteine, non-transmembrane, high-complexity proteins outside the neutral isoelectric precipitation zone for E. coli cytosolic expression",
        recommended_sort: Some("gravy_asc"),
    },
    QueryPresetEntry {
        id: "ecoli_soluble_workhorse",
        category: QueryPresetCategory::ConstructEngineering,
        title: "E. coli High-Yield Soluble Scaffolds",
        where_expr: "len IN 100..450 AND gravy < -0.15 AND max_hydro_19 < 1.4 AND cys <= 2 AND motif != '@poly_pro_stall' AND motif != '@hydrophobic_patch_6'",
        description: "Compact monomeric/soluble scaffolds free of transmembrane helices, ribosome-stalling poly-Pro runs, and exposed 6-residue hydrophobic patches",
        recommended_sort: Some("aliphatic_desc"),
    },
    QueryPresetEntry {
        id: "ptm_clean_biologics",
        category: QueryPresetCategory::ConstructEngineering,
        title: "PTM-Clean Biologics (No Glyco / Deamidation / Isomerization)",
        where_expr: "motif != '@n_glycosylation' AND motif != '@deamidation_ng' AND motif != '@isomerization_dg' AND motif != '@acid_cleavage_dp' AND max_hydro_19 < 1.4",
        description: "Screens out N-linked glycosylation sequons (NxS/T), fast Asn deamidation (NG/NS), Asp isomerization (DG/DS), and acid-labile DP bonds",
        recommended_sort: Some("gravy_asc"),
    },
    QueryPresetEntry {
        id: "imac_clean_tag_ready",
        category: QueryPresetCategory::ConstructEngineering,
        title: "IMAC-Clean & Protease-Scar-Free Constructs",
        where_expr: "motif != '@poly_his_run' AND motif != '@n_term_pyro_gln' AND c_term_gravy(16) < 0.0 AND trp_tyr >= 2",
        description: "Soluble C-termini for affinity tagging, guaranteed UV280 absorbance (Trp+Tyr >= 2), and free of endogenous poly-His or pyroglutamate-prone N-termini",
        recommended_sort: Some("a280_01pct_desc"),
    },
    QueryPresetEntry {
        id: "secretory_signal_peptide",
        category: QueryPresetCategory::ConstructEngineering,
        title: "Sec-Pathway N-Terminal Signal Peptide Candidates",
        where_expr: "n_term_gravy(20) >= 1.1 AND n_term_charge(12) >= 0.5 AND c_term_gravy(20) < 0.0 AND len IN 120..800",
        description: "Positively charged N-region + hydrophobic H-core within the first 20 residues paired with a soluble mature C-terminus",
        recommended_sort: Some("gravy_asc"),
    },
    QueryPresetEntry {
        id: "thermophilic_rigid_scaffolds",
        category: QueryPresetCategory::ConstructEngineering,
        title: "Thermostable High-Aliphatic Scaffolds",
        where_expr: "aliphatic_index >= 95.0 AND gravy < 0.1 AND max_hydro_19 < 1.5 AND seq_entropy >= 3.3 AND len IN 90..400",
        description: "Globular non-membrane proteins with elevated aliphatic side-chain volume (Ikai index >= 95) associated with high thermal melting temperatures",
        recommended_sort: Some("aliphatic_desc"),
    },
    // 2. CatalyticMotifs (6)
    QueryPresetEntry {
        id: "ploop_ntpase_walker_ab",
        category: QueryPresetCategory::CatalyticMotifs,
        title: "P-Loop NTPases with Both Walker A & Walker B",
        where_expr: "motif = '@walker_a' AND motif = '@walker_b'",
        description: "Proteins carrying both the phosphate-binding Walker A ([AG]-x(4)-G-K-[ST]) and Mg2+-coordinating Walker B ([LIVM]{4}-D-[DE]) motifs",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "dead_box_rna_helicases",
        category: QueryPresetCategory::CatalyticMotifs,
        title: "DEAD-Box ATP-Dependent RNA Helicases",
        where_expr: "motif = '@walker_a' AND motif = '@dead_box'",
        description: "Canonical DEAD-box helicases combining the P-loop Walker A motif with the signature D-E-A-D catalytic core",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "active_protein_kinases_hrd_dfg",
        category: QueryPresetCategory::CatalyticMotifs,
        title: "Catalytically Intact Kinases (HRD + DFG)",
        where_expr: "(motif = '@kinase_hrd' OR motif = '@kinase_tyr_hrd') AND motif = '@kinase_dfg'",
        description: "Distinguishes catalytically active Ser/Thr and Tyr kinases from pseudokinases by requiring both the HRD catalytic loop and DFG Mg2+ switch",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "serine_hydrolase_triad",
        category: QueryPresetCategory::CatalyticMotifs,
        title: "Soluble Serine Hydrolases & Esterases (GxSxG)",
        where_expr: "motif = '@serine_hydrolase_gxsxg' AND max_hydro_19 < 1.5 AND gravy < 0.1 AND len IN 180..600",
        description: "Soluble alpha/beta-hydrolase fold enzymes harboring the nucleophilic GxSxG elbow without transmembrane anchors",
        recommended_sort: Some("gravy_asc"),
    },
    QueryPresetEntry {
        id: "trypsin_serine_proteases",
        category: QueryPresetCategory::CatalyticMotifs,
        title: "S1 Trypsin-Family Serine Proteases (His + Ser Active Sites)",
        where_expr: "motif = '@serine_protease_his' AND motif = '@serine_protease_ser'",
        description: "High-specificity S1 peptidase search requiring both the PROSITE His57 (PS00134) and Ser195 GDSGGP (PS00135) catalytic signatures",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "redox_thioredoxin_fold",
        category: QueryPresetCategory::CatalyticMotifs,
        title: "Redox-Active Thioredoxin & Glutaredoxin Fold",
        where_expr: "(motif = '@thioredoxin_cxxc' OR motif = '@glutaredoxin_cpyc') AND len <= 350",
        description: "Compact oxidoreductases carrying the canonical PROSITE thioredoxin CxxC signature (PS00194) or glutaredoxin CPYC active site",
        recommended_sort: Some("len_asc"),
    },
    // 3. CofactorAndMetal3D (5)
    QueryPresetEntry {
        id: "c2h2_zinc_fingers",
        category: QueryPresetCategory::CofactorAndMetal3D,
        title: "Classical C2H2 Zinc Finger Domains",
        where_expr: "motif = '@zinc_finger_c2h2' AND cys >= 2",
        description: "Krueppel/TFIIIA-type C2H2 zinc fingers matching the canonical PROSITE PS00028 C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H pattern",
        recommended_sort: Some("cys_desc"),
    },
    QueryPresetEntry {
        id: "heme_cytochrome_p450_and_c",
        category: QueryPresetCategory::CofactorAndMetal3D,
        title: "Heme-Binding Cytochrome c & P450 Enzymes",
        where_expr: "motif = '@heme_c_cxxch' OR motif = '@cytochrome_p450_cys'",
        description: "Covalent heme c CxxCH proteins (PS00190) and proximal heme-thiolate Cytochrome P450 monooxygenases (PS00086)",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "iron_sulfur_ferredoxins",
        category: QueryPresetCategory::CofactorAndMetal3D,
        title: "2Fe-2S, 4Fe-4S & Rieske Iron-Sulfur Clusters",
        where_expr: "motif = '@fe2s2_ferredoxin' OR motif = '@fe4s4_ferredoxin' OR motif = '@rieske_2fe2s'",
        description: "Electron-transfer proteins coordinating [2Fe-2S], cubane [4Fe-4S], or high-potential Rieske 2Cys-2His iron-sulfur clusters",
        recommended_sort: Some("cys_pct_desc"),
    },
    QueryPresetEntry {
        id: "zinc_3d_tetrahedral_site",
        category: QueryPresetCategory::CofactorAndMetal3D,
        title: "3D Tetrahedral Cys/His Zinc-Binding Constellation",
        where_expr: "cys >= 2 AND chain(cofactor = 'ZN' AND resolution <= 1.5 AND triad = 'C#1-C#2:3.0..6.8, C#1-H:3.0..6.8')",
        description: "3D geometric constellation filter identifying pre-organized Cys-Cys-His metal-chelation pockets within 3.0-6.8 A on atomic-resolution (<= 1.5 A) zinc-bound chains",
        recommended_sort: Some("resolution_asc"),
    },
    QueryPresetEntry {
        id: "catalytic_triad_3d_ser_his_asp",
        category: QueryPresetCategory::CofactorAndMetal3D,
        title: "3D Ser-His-Asp Catalytic Triad Geometry",
        where_expr: "ec = '3.4.21.*' AND chain(plddt >= 80.0 AND triad = 'S-H:2.5..5.5, H-D:2.5..5.0')",
        description: "Sequence-order-independent 3D geometric search for canonical Ser-His-Asp catalytic triads on high-confidence serine endopeptidase chains",
        recommended_sort: Some("plddt_desc"),
    },
    // 4. StructuralHingeAnd3D (5)
    QueryPresetEntry {
        id: "xray_high_resolution_monomers",
        category: QueryPresetCategory::StructuralHingeAnd3D,
        title: "Sub-2.0 A Experimental X-Ray Structures",
        where_expr: "chain(source = 'wwpdb' AND resolution <= 2.0)",
        description: "Experimental wwPDB crystal structures resolved at <= 2.0 A on the same chain",
        recommended_sort: Some("resolution_asc"),
    },
    QueryPresetEntry {
        id: "conformational_hinge_ensembles",
        category: QueryPresetCategory::StructuralHingeAnd3D,
        title: "Multi-State Conformational Hinge & Allosteric Ensembles",
        where_expr: "chain(hinge_residues >= 5 AND hinge_rmsd >= 2.5 AND conformations >= 2)",
        description: "Proteins with a multi-conformer chain exhibiting significant conformational switching (hinge RMSD >= 2.5 A and >= 5 hinge residues)",
        recommended_sort: Some("hinge_rmsd_desc"),
    },
    QueryPresetEntry {
        id: "compact_alpha_helical_bundles",
        category: QueryPresetCategory::StructuralHingeAnd3D,
        title: "Ultracompact Alpha-Helical Bundles (3D + 3Di)",
        where_expr: "chain(plddt >= 85.0 AND helix_pct >= 65.0 AND sheet_pct <= 5.0 AND motif_3di = '@3di_helix_core')",
        description: "High-confidence all-alpha helical bundles with >= 65% helix content and continuous State3Di L-state cores on the same chain",
        recommended_sort: Some("helix_pct_desc"),
    },
    QueryPresetEntry {
        id: "beta_barrel_and_sandwich_3d",
        category: QueryPresetCategory::StructuralHingeAnd3D,
        title: "All-Beta Barrels & Immunoglobulin-Like Sandwiches",
        where_expr: "chain(plddt >= 85.0 AND sheet_pct >= 45.0 AND helix_pct <= 10.0 AND motif_3di = '@3di_beta_hairpin')",
        description: "High-confidence beta-rich architectures (>= 45% beta-sheet, <= 10% helix) containing State3Di beta-hairpin supersecondary motifs on the same chain",
        recommended_sort: Some("sheet_pct_desc"),
    },
    QueryPresetEntry {
        id: "rossmann_fold_3di_ntpases",
        category: QueryPresetCategory::StructuralHingeAnd3D,
        title: "3Di Rossmann Beta-Alpha-Beta Dinucleotide Enzymes",
        where_expr: "chain(motif_3di = '@3di_rossmann_bab') AND (motif = '@rossmann_gxggxg' OR motif = '@walker_a')",
        description: "Combines 3D State3Di beta-alpha-beta supersecondary structure with 1D Rossmann GxGxxG or Walker A nucleotide-binding loops",
        recommended_sort: Some("plddt_desc"),
    },
    // 5. DomainArchitecture (4)
    QueryPresetEntry {
        id: "sh2_sh3_tyrosine_kinase_signaling",
        category: QueryPresetCategory::DomainArchitecture,
        title: "Src/Abl-Like SH3-SH2-Kinase Signaling Architectures",
        where_expr: "arch = 'PF00018~PF00017~PF07714' OR arch = 'PF00018~PF00017~PF00069'",
        description: "Non-receptor tyrosine kinase signaling proteins combining SH3 (PF00018), SH2 (PF00017), and protein kinase (PF07714/PF00069) domains",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "tandem_wd40_beta_propellers",
        category: QueryPresetCategory::DomainArchitecture,
        title: "Tandem WD40 Repeat Beta-Propeller Scaffolds",
        where_expr: "arch = 'PF00400~PF00400~PF00400~PF00400' AND gravy < 0.0",
        description: "Soluble WD40 beta-propeller interaction hubs containing at least 4 consecutive PF00400 WD40 repeat units",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "er_luminal_kdel_chaperones",
        category: QueryPresetCategory::DomainArchitecture,
        title: "ER-Resident KDEL/HDEL Luminal Chaperones & PDIs",
        where_expr: "motif = '@kdel' AND gravy < 0.0 AND max_hydro_19 < 1.5",
        description: "Soluble endoplasmic reticulum luminal proteins carrying the C-terminal KDEL/HDEL retrieval signal (PS00014)",
        recommended_sort: Some("len_asc"),
    },
    QueryPresetEntry {
        id: "caax_prenylated_gtpases",
        category: QueryPresetCategory::DomainArchitecture,
        title: "C-Terminally Prenylated CAAX-Box GTPases",
        where_expr: "motif = '@prenylation_caax' AND motif = '@walker_a' AND len IN 160..260",
        description: "Ras/Rho/Rab-like small GTPases combining an N-terminal P-loop Walker A motif with a C-terminal CAAX farnesylation/geranylgeranylation box",
        recommended_sort: Some("len_asc"),
    },
    // 6. TaxonomicComparative (4)
    QueryPresetEntry {
        id: "human_reviewed_druggable_3d",
        category: QueryPresetCategory::TaxonomicComparative,
        title: "Human Reviewed Proteome with High-Confidence 3D",
        where_expr: "tax_id = 9606 AND reviewed = true AND pe <= 2 AND chain(plddt >= 80.0)",
        description: "Curated human Swiss-Prot proteins with experimental protein/transcript evidence (PE 1-2) and high-confidence 3D structures",
        recommended_sort: Some("plddt_desc"),
    },
    QueryPresetEntry {
        id: "archaeal_hyperthermophile_enzymes",
        category: QueryPresetCategory::TaxonomicComparative,
        title: "Archaeal Hyperthermophile Compact Enzymes",
        where_expr: "clade = 2157 AND aliphatic_index >= 95.0 AND gravy < 0.05 AND max_hydro_19 < 1.4 AND len IN 100..500",
        description: "Archaeal (TaxId 2157) soluble enzymes with high aliphatic index (>= 95) suited for high-temperature biocatalysis",
        recommended_sort: Some("aliphatic_desc"),
    },
    QueryPresetEntry {
        id: "bacterial_crispr_associated_candidates",
        category: QueryPresetCategory::TaxonomicComparative,
        title: "Bacterial Nucleic-Acid Helicases & HD Nucleases",
        where_expr: "clade = 2 AND (motif = '@hd_phosphodiesterase' OR motif = '@dexh_box' OR motif = '@dead_box') AND pi >= 8.0",
        description: "Basic (pI >= 8.0) bacterial proteins carrying HD-domain phosphodiesterase/nuclease or SF2 helicase catalytic motifs",
        recommended_sort: Some("pi_desc"),
    },
    QueryPresetEntry {
        id: "viral_protease_and_helicase_targets",
        category: QueryPresetCategory::TaxonomicComparative,
        title: "Viral Replication Helicases & Cysteine/Serine Proteases",
        where_expr: "clade = 10239 AND (motif = '@walker_a' OR motif = '@serine_hydrolase_gxsxg' OR motif = '@cys_protease_cys')",
        description: "Viral (TaxId 10239) NTPase/helicase and protease replication machinery targets",
        recommended_sort: Some("len_asc"),
    },
];

#[inline]
fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let n_bytes = needle_lower.as_bytes();
    let Some((&first, rest)) = n_bytes.split_first() else {
        return true;
    };
    let h_bytes = haystack.as_bytes();
    if n_bytes.len() > h_bytes.len() {
        return false;
    }
    let last_start = h_bytes.len() - n_bytes.len();
    let lo = first.to_ascii_lowercase();
    let hi = first.to_ascii_uppercase();
    memchr::memchr2_iter(lo, hi, &h_bytes[..=last_start])
        .any(|pos| h_bytes[pos + 1..pos + 1 + rest.len()].eq_ignore_ascii_case(rest))
}

/// Strips a leading `'@'` and **at most one** ASCII-case-insensitive `"preset:"` prefix when the
/// input starts with `'@'`, preventing `@preset:preset:<id>` double-strip while accepting
/// mixed-case `@Preset:<id>` handles (`INV-PRESET-PLAYBOOK-TOTALITY-5`).
#[inline]
fn strip_at_preset_prefix(trimmed: &str) -> &str {
    let Some(without_at) = trimmed.strip_prefix('@') else {
        return trimmed;
    };
    let after_at = without_at.trim();
    if after_at
        .as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"preset:"))
    {
        after_at[7..].trim()
    } else {
        after_at
    }
}

/// Resolves a `@preset:<id>` handle against [`SCIENTIFIC_QUERY_PLAYBOOK`].
pub fn resolve_query_preset(raw: &str) -> anyhow::Result<&'static QueryPresetEntry> {
    let trimmed = raw.trim().trim_matches('\'').trim_matches('"').trim();
    let key = strip_at_preset_prefix(trimmed);

    if key.is_empty() {
        anyhow::bail!(
            "Empty query preset reference '@preset:' (expected e.g. '@preset:cytosolic_cys_free' or '@preset:ploop_ntpase_walker_ab')"
        );
    }

    for entry in &SCIENTIFIC_QUERY_PLAYBOOK {
        if entry.id.eq_ignore_ascii_case(key) {
            return Ok(entry);
        }
    }

    let suggestions = suggest_query_presets(key, 5);
    if suggestions.is_empty() {
        anyhow::bail!(
            "Unknown query preset '@preset:{key}'. Examples: '@preset:cytosolic_cys_free', '@preset:ploop_ntpase_walker_ab', '@preset:active_protein_kinases_hrd_dfg'"
        );
    }
    let joined = suggestions.join(", ");
    anyhow::bail!("Unknown query preset '@preset:{key}'; did you mean {joined}?")
}

/// Returns up to `max_suggestions` `@preset:<id>` candidates matching `query`.
#[must_use]
pub fn suggest_query_presets(query: &str, max_suggestions: usize) -> Vec<String> {
    let q_lower = strip_at_preset_prefix(query.trim()).to_ascii_lowercase();
    if q_lower.is_empty() || max_suggestions == 0 {
        return Vec::new();
    }
    let tokens: Vec<&str> = q_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .collect();

    let mut scored: Vec<(i32, String)> = Vec::new();
    for entry in &SCIENTIFIC_QUERY_PLAYBOOK {
        let mut score = 0i32;
        if contains_ascii_case_insensitive(entry.id, &q_lower) {
            score += 100;
        }
        if contains_ascii_case_insensitive(entry.title, &q_lower) {
            score += 60;
        }
        for tok in &tokens {
            if contains_ascii_case_insensitive(entry.id, tok) {
                score += 35;
            } else if contains_ascii_case_insensitive(entry.title, tok)
                || contains_ascii_case_insensitive(entry.description, tok)
                || contains_ascii_case_insensitive(entry.where_expr, tok)
            {
                score += 15;
            }
        }
        if score > 0 {
            scored.push((score, format!("@preset:{}", entry.id)));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_suggestions);
    scored.into_iter().map(|(_, s)| s).collect()
}

/// Filters [`SCIENTIFIC_QUERY_PLAYBOOK`] by optional substring query and category.
#[must_use]
pub fn search_query_presets(
    query: Option<&str>,
    category: Option<QueryPresetCategory>,
) -> Vec<QueryPresetDto> {
    let q_lower = query
        .map(str::trim)
        .map(|s| strip_at_preset_prefix(s).to_ascii_lowercase())
        .unwrap_or_default();

    SCIENTIFIC_QUERY_PLAYBOOK
        .iter()
        .copied()
        .filter(|entry| {
            if let Some(cat) = category
                && entry.category != cat
            {
                return false;
            }
            if !q_lower.is_empty()
                && !contains_ascii_case_insensitive(entry.id, &q_lower)
                && !contains_ascii_case_insensitive(entry.title, &q_lower)
                && !contains_ascii_case_insensitive(entry.where_expr, &q_lower)
                && !contains_ascii_case_insensitive(entry.description, &q_lower)
            {
                return false;
            }
            true
        })
        .map(QueryPresetEntry::to_dto)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{FilterExpr, FilterSortOrder};

    #[test]
    fn test_all_30_playbook_presets_parse_and_have_valid_recommended_sorts() {
        assert_eq!(SCIENTIFIC_QUERY_PLAYBOOK.len(), 30);
        for entry in &SCIENTIFIC_QUERY_PLAYBOOK {
            FilterExpr::parse(entry.where_expr).unwrap_or_else(|e| {
                panic!(
                    "Playbook preset '{}' failed to parse '{}': {e}",
                    entry.id, entry.where_expr
                )
            });
            if let Some(sort_str) = entry.recommended_sort {
                assert!(
                    FilterSortOrder::parse_str(sort_str).is_some(),
                    "Playbook preset '{}' has invalid recommended_sort '{sort_str}'",
                    entry.id
                );
            }
        }
    }

    #[test]
    fn test_resolve_query_preset_case_insensitive_and_rejects_double_prefix() {
        assert_eq!(
            resolve_query_preset("@preset:cytosolic_cys_free")
                .unwrap()
                .id,
            "cytosolic_cys_free"
        );
        assert_eq!(
            resolve_query_preset("@Preset:cytosolic_cys_free")
                .unwrap()
                .id,
            "cytosolic_cys_free"
        );
        assert_eq!(
            resolve_query_preset("@PRESET:cytosolic_cys_free")
                .unwrap()
                .id,
            "cytosolic_cys_free"
        );
        assert_eq!(
            resolve_query_preset("cytosolic_cys_free").unwrap().id,
            "cytosolic_cys_free"
        );
        assert!(resolve_query_preset("@preset:preset:cytosolic_cys_free").is_err());
        assert!(resolve_query_preset("preset:cytosolic_cys_free").is_err());
        assert!(FilterExpr::parse("@preset:preset:cytosolic_cys_free").is_err());
        assert!(FilterExpr::parse("@Preset:cytosolic_cys_free").is_ok());
    }

    #[test]
    fn test_sh2_sh3_and_chain_scoped_p3d_presets() {
        let src_abl = resolve_query_preset("sh2_sh3_tyrosine_kinase_signaling").unwrap();
        assert!(src_abl.where_expr.contains("PF00018~PF00017~PF07714"));
        assert!(src_abl.where_expr.contains("PF00018~PF00017~PF00069"));

        for id in [
            "zinc_3d_tetrahedral_site",
            "catalytic_triad_3d_ser_his_asp",
            "xray_high_resolution_monomers",
            "conformational_hinge_ensembles",
            "compact_alpha_helical_bundles",
            "beta_barrel_and_sandwich_3d",
            "rossmann_fold_3di_ntpases",
            "human_reviewed_druggable_3d",
        ] {
            let entry = resolve_query_preset(id).unwrap();
            assert!(
                entry.where_expr.contains("chain("),
                "Expected .p3d preset '{id}' to use chain(...) scope: {}",
                entry.where_expr
            );
        }
    }

    #[test]
    fn test_cytosolic_cys_free_excludes_neutral_pi_precipitation_zone() {
        let entry = resolve_query_preset("cytosolic_cys_free").unwrap();
        assert!(
            entry.where_expr.contains("pi NOT IN 6.5..8.0"),
            "expected cytosolic_cys_free to exclude neutral pI precipitation zone: {}",
            entry.where_expr
        );
        assert!(
            !entry.where_expr.contains("pi IN 5.5..8.2"),
            "legacy inverted pI range must be removed: {}",
            entry.where_expr
        );
        let parsed = FilterExpr::parse(entry.where_expr).unwrap();
        let FilterExpr::And(clauses) = parsed else {
            panic!("expected conjunction for cytosolic_cys_free, got {parsed:?}");
        };
        let pi_pred = clauses
            .iter()
            .find_map(|c| match c {
                FilterExpr::Pred(crate::dsl::ast::FieldPredicate::Biophysics1d {
                    metric: pvault_core::biophysics::BiophysicsMetric::IsoelectricPoint,
                    pred,
                }) => Some(pred),
                _ => None,
            })
            .expect("cytosolic_cys_free must include an isoelectric point predicate");
        assert!(pi_pred.matches_f32(4.8));
        assert!(pi_pred.matches_f32(6.49));
        assert!(!pi_pred.matches_f32(6.5));
        assert!(!pi_pred.matches_f32(7.4));
        assert!(!pi_pred.matches_f32(8.0));
        assert!(pi_pred.matches_f32(8.01));
        assert!(pi_pred.matches_f32(9.5));
    }
}
