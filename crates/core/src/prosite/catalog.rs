//! Zero-Allocation `.rodata` Named Motif Catalog (`@<motif>`, `INV-NAMED-MOTIF-CATALOG`).
//!
//! Provides $O(1)$ / $O(\log N)$ lookup and substring/fuzzy search across:
//! - [`CURATED_MOTIFS`]: `90` curated biological, construct-liability, protease-cleavage,
//!   trafficking, `SLiM`, and 3Di structural motifs across 7 domain categories.
//! - [`PROSITE_MOTIFS`]: all `1,304` `<= 64`-position official `ExPASy` `prosite.dat` `TYPE=PATTERN`
//!   motifs, addressable by `@PSxxxxx` accession or `@<PROSITE_ID>`.

use super::catalog_data::{CURATED_MOTIFS, PROSITE_BY_ID_INDEX, PROSITE_MOTIFS};
use super::shift_or::{MAX_PACKED_SHIFT_OR_BRANCHES, MultiBranchShiftOr, ShiftOrAutomaton};
use super::{PrositeBranch, PrositePattern, TerminalAnchorSpec};
use crate::biophysics::AaComposition;
use crate::types::{Construct, ConstructSpan1, Pos1, Residue, SequenceTermini, Span1, State3Di};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// Closed biological/engineering category for [`CuratedMotifEntry`] and [`NamedMotifDto`] (`INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MotifCategory {
    Catalytic = 1,
    CofactorMetal = 2,
    ConstructLiability = 3,
    ProteaseCleavage = 4,
    Trafficking = 5,
    DegronSlim = 6,
    Structural3Di = 7,
    PrositeOfficial = 8,
}

const _: () = assert!(core::mem::size_of::<Option<MotifCategory>>() == 1);

impl MotifCategory {
    pub const ALL_CURATED: [Self; 7] = [
        Self::Catalytic,
        Self::CofactorMetal,
        Self::ConstructLiability,
        Self::ProteaseCleavage,
        Self::Trafficking,
        Self::DegronSlim,
        Self::Structural3Di,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Catalytic => "catalytic",
            Self::CofactorMetal => "cofactor_metal",
            Self::ConstructLiability => "construct_liability",
            Self::ProteaseCleavage => "protease_cleavage",
            Self::Trafficking => "trafficking",
            Self::DegronSlim => "degron_slim",
            Self::Structural3Di => "structural_3di",
            Self::PrositeOfficial => "prosite_official",
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Catalytic => "Catalytic & Active Sites",
            Self::CofactorMetal => "Cofactor, Heme & Metal Binding",
            Self::ConstructLiability => "Construct & PTM Liabilities",
            Self::ProteaseCleavage => "Protease Cleavage & Affinity Tags",
            Self::Trafficking => "Subcellular Trafficking & Sorting",
            Self::DegronSlim => "Degrons & Signaling SLiMs",
            Self::Structural3Di => "3Di Structural Motifs",
            Self::PrositeOfficial => "ExPASy PROSITE Official",
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_3di(self) -> bool {
        matches!(self, Self::Structural3Di)
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("all") {
            return None;
        }
        match s.to_ascii_lowercase().as_str() {
            "catalytic" | "active_site" | "enzyme" => Some(Self::Catalytic),
            "cofactor_metal" | "cofactor" | "metal" | "heme" => Some(Self::CofactorMetal),
            "construct_liability" | "liability" | "construct" | "ptm" => {
                Some(Self::ConstructLiability)
            }
            "protease_cleavage" | "protease" | "cleavage" | "tag" | "tags" => {
                Some(Self::ProteaseCleavage)
            }
            "trafficking" | "sorting" | "localization" => Some(Self::Trafficking),
            "degron_slim" | "degron" | "slim" | "signaling" => Some(Self::DegronSlim),
            "structural_3di" | "3di" | "structural" => Some(Self::Structural3Di),
            "prosite_official" | "prosite" | "expasy" => Some(Self::PrositeOfficial),
            _ => None,
        }
    }
}

/// Source tier within the embedded Named Motif Catalog (`INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MotifCatalogSource {
    Curated = 1,
    Prosite = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MotifCatalogSource>>() == 1);

impl MotifCatalogSource {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Curated => "curated",
            Self::Prosite => "prosite",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "curated" | "short" | "alias" => Some(Self::Curated),
            "prosite" | "expasy" | "official" => Some(Self::Prosite),
            _ => None,
        }
    }
}

/// Closed deduplication and verbatim-parity policy linking a [`CuratedMotifEntry`] to
/// `PROSITE_MOTIFS` (`size_of::<Option<PrositeOverridePolicy>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrositeOverridePolicy {
    /// Entry carries `prosite_accession: Some(acc)` and MUST match the official `ExPASy`
    /// `PROSITE_MOTIFS` pattern verbatim when `acc` is present, deduplicating it in
    /// `COMPILED_CATALOG_MOTIFS`.
    VerbatimOfficial = 1,
    /// Standalone curated motif (`prosite_accession: None`), e.g. broad structural metal-knuckle
    /// motifs (`gata_zinc_finger`, `nuclear_receptor_c4`, `fe4s4_ferredoxin`); never suppresses
    /// any official `PROSITE_MOTIFS` entry.
    StandaloneCurated = 2,
}

const _: () = assert!(core::mem::size_of::<PrositeOverridePolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PrositeOverridePolicy>>() == 1);

/// Static `.rodata` entry for a curated biological/engineering motif alias (`@walker_a`, `@tev_protease`, etc.).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CuratedMotifEntry {
    pub id: &'static str,
    pub category: MotifCategory,
    pub name: &'static str,
    pub pattern: &'static str,
    pub prosite_accession: Option<&'static str>,
    pub description: &'static str,
}

impl CuratedMotifEntry {
    /// Classifies whether this curated entry deduplicates an official `ExPASy` PROSITE pattern
    /// verbatim or stands alone without suppressing official `PROSITE_MOTIFS` entries.
    #[inline]
    #[must_use]
    pub const fn prosite_override_policy(&self) -> PrositeOverridePolicy {
        if self.prosite_accession.is_some() {
            PrositeOverridePolicy::VerbatimOfficial
        } else {
            PrositeOverridePolicy::StandaloneCurated
        }
    }
}

/// Static `.rodata` entry for an official `ExPASy` `prosite.dat` `TYPE=PATTERN` motif (`@PS00028`, `@ZINC_FINGER_C2H2_1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrositeCatalogEntry {
    pub accession: &'static str,
    pub id: &'static str,
    pub name: &'static str,
    pub pattern: &'static str,
}

/// Resolved named motif returned by [`resolve_named_motif`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResolvedNamedMotif {
    pub handle_id: &'static str,
    pub secondary_id: Option<&'static str>,
    pub name: &'static str,
    pub pattern: &'static str,
    pub category: MotifCategory,
    pub source: MotifCatalogSource,
    pub description: &'static str,
}

impl ResolvedNamedMotif {
    #[inline]
    #[must_use]
    pub fn to_dto(self) -> NamedMotifDto {
        let where_field = if self.category.is_3di() {
            "motif_3di"
        } else {
            "motif"
        };
        NamedMotifDto {
            handle: format!("@{}", self.handle_id),
            id: self.handle_id,
            secondary_id: self.secondary_id,
            name: self.name,
            pattern: self.pattern,
            category: self.category,
            category_label: self.category.label(),
            source: self.source,
            description: self.description,
            where_snippet: format!("{where_field} = '@{}'", self.handle_id),
        }
    }
}

/// Wire DTO for a single catalog motif entry returned over REST or MCP resources.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NamedMotifDto {
    pub handle: String,
    pub id: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_id: Option<&'static str>,
    pub name: &'static str,
    pub pattern: &'static str,
    pub category: MotifCategory,
    pub category_label: &'static str,
    pub source: MotifCatalogSource,
    pub description: &'static str,
    pub where_snippet: String,
}

/// Paginated response for `GET /api/v1/catalog/motifs` and `search_motif_catalog`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MotifCatalogPageDto {
    pub total_matches: usize,
    pub total_curated: usize,
    pub total_prosite: usize,
    pub offset: usize,
    pub limit: usize,
    pub motifs: Vec<NamedMotifDto>,
}

use crate::ascii::{
    cmp_ascii_case_insensitive_upper as cmp_ascii_case_insensitive, contains_ascii_case_insensitive,
};

/// Resolves a named motif handle (e.g. `"@walker_a"`, `"walker_a"`, `"@PS00028"`, `"@ZINC_FINGER_C2H2_1"`,
/// or `"@prosite:PS00028"`) against [`CURATED_MOTIFS`] and [`PROSITE_MOTIFS`].
pub fn resolve_named_motif(raw: &str) -> anyhow::Result<ResolvedNamedMotif> {
    let trimmed = raw.trim().trim_matches('\'').trim_matches('"').trim();
    let without_at = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
    let key = without_at
        .strip_prefix("prosite:")
        .or_else(|| without_at.strip_prefix("PROSITE:"))
        .or_else(|| without_at.strip_prefix("motif:"))
        .or_else(|| without_at.strip_prefix("MOTIF:"))
        .unwrap_or(without_at)
        .trim();

    if key.is_empty() {
        anyhow::bail!(
            "Empty named motif reference '@' (expected e.g. '@walker_a', '@n_glycosylation', or '@PS00028')"
        );
    }

    // 1. Check curated short aliases first
    for entry in &CURATED_MOTIFS {
        if entry.id.eq_ignore_ascii_case(key) {
            return Ok(ResolvedNamedMotif {
                handle_id: entry.id,
                secondary_id: entry.prosite_accession,
                name: entry.name,
                pattern: entry.pattern,
                category: entry.category,
                source: MotifCatalogSource::Curated,
                description: entry.description,
            });
        }
    }

    // 2. O(log N) binary search in PROSITE_MOTIFS by accession (PSxxxxx)
    if let Ok(idx) =
        PROSITE_MOTIFS.binary_search_by(|e| cmp_ascii_case_insensitive(e.accession, key))
    {
        let entry = &PROSITE_MOTIFS[idx];
        return Ok(ResolvedNamedMotif {
            handle_id: entry.accession,
            secondary_id: Some(entry.id),
            name: entry.name,
            pattern: entry.pattern,
            category: MotifCategory::PrositeOfficial,
            source: MotifCatalogSource::Prosite,
            description: entry.name,
        });
    }

    // 3. O(log N) binary search in PROSITE_BY_ID_INDEX by official PROSITE ID (e.g. ASN_GLYCOSYLATION)
    if let Ok(pos) = PROSITE_BY_ID_INDEX.binary_search_by(|&idx| {
        let entry = &PROSITE_MOTIFS[usize::from(idx)];
        cmp_ascii_case_insensitive(entry.id, key)
    }) {
        let entry = &PROSITE_MOTIFS[usize::from(PROSITE_BY_ID_INDEX[pos])];
        return Ok(ResolvedNamedMotif {
            handle_id: entry.id,
            secondary_id: Some(entry.accession),
            name: entry.name,
            pattern: entry.pattern,
            category: MotifCategory::PrositeOfficial,
            source: MotifCatalogSource::Prosite,
            description: entry.name,
        });
    }

    let suggestions = suggest_named_motifs(key, 5);
    if suggestions.is_empty() {
        anyhow::bail!(
            "Unknown named motif '@{key}'. Examples: '@walker_a', '@n_glycosylation', '@zinc_finger_c2h2', '@tev_protease', '@PS00028'"
        );
    }
    let joined = suggestions.join(", ");
    anyhow::bail!("Unknown named motif '@{key}'; did you mean {joined}?")
}

/// Returns up to `max_suggestions` `@<handle>` candidates matching `query` by substring or token overlap.
#[must_use]
pub fn suggest_named_motifs(query: &str, max_suggestions: usize) -> Vec<String> {
    let q_lower = query.trim().trim_start_matches('@').to_ascii_lowercase();
    if q_lower.is_empty() || max_suggestions == 0 {
        return Vec::new();
    }
    let tokens: Vec<&str> = q_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .collect();

    let mut scored: Vec<(i32, String)> = Vec::new();

    for entry in &CURATED_MOTIFS {
        let mut score = 0i32;
        if contains_ascii_case_insensitive(entry.id, &q_lower) {
            score += 100;
        }
        if contains_ascii_case_insensitive(entry.name, &q_lower) {
            score += 60;
        }
        for tok in &tokens {
            if contains_ascii_case_insensitive(entry.id, tok) {
                score += 35;
            } else if contains_ascii_case_insensitive(entry.name, tok)
                || contains_ascii_case_insensitive(entry.description, tok)
            {
                score += 15;
            }
        }
        let dist = bounded_edit_distance(entry.id.as_bytes(), q_lower.as_bytes(), 3);
        if dist <= 3 {
            score += (4 - i32::from(dist)) * 30;
        }
        if score > 0 {
            scored.push((score, format!("@{}", entry.id)));
        }
    }

    for entry in &PROSITE_MOTIFS {
        let mut score = 0i32;
        if contains_ascii_case_insensitive(entry.accession, &q_lower)
            || contains_ascii_case_insensitive(entry.id, &q_lower)
        {
            score += 80;
        }
        for tok in &tokens {
            if contains_ascii_case_insensitive(entry.id, tok) {
                score += 25;
            } else if contains_ascii_case_insensitive(entry.name, tok) {
                score += 10;
            }
        }
        if score > 0 {
            scored.push((score, format!("@{} (@{})", entry.accession, entry.id)));
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_suggestions);
    scored.into_iter().map(|(_, s)| s).collect()
}

fn bounded_edit_distance(a: &[u8], b: &[u8], max_dist: u8) -> u8 {
    if a.len().abs_diff(b.len()) > usize::from(max_dist) {
        return max_dist.saturating_add(1);
    }
    if a.is_empty() {
        return u8::try_from(b.len()).unwrap_or(u8::MAX);
    }
    if b.is_empty() {
        return u8::try_from(a.len()).unwrap_or(u8::MAX);
    }
    let mut prev: Vec<u8> = (0..=b.len())
        .map(|i| u8::try_from(i).unwrap_or(u8::MAX))
        .collect();
    let mut curr = vec![0u8; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = u8::try_from(i + 1).unwrap_or(u8::MAX);
        let mut row_min = curr[0];
        let ca_up = ca.to_ascii_uppercase();
        for (j, &cb) in b.iter().enumerate() {
            let cost = u8::from(ca_up != cb.to_ascii_uppercase());
            let del = prev[j + 1].saturating_add(1);
            let ins = curr[j].saturating_add(1);
            let sub = prev[j].saturating_add(cost);
            let v = del.min(ins).min(sub);
            curr[j + 1] = v;
            row_min = row_min.min(v);
        }
        if row_min > max_dist {
            return max_dist.saturating_add(1);
        }
        core::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Searches the embedded Named Motif Catalog (`CURATED_MOTIFS` + `PROSITE_MOTIFS`) with optional
/// substring query, category filter, source filter, and pagination (`offset`, `limit`).
#[must_use]
pub fn search_motif_catalog(
    query: Option<&str>,
    category: Option<MotifCategory>,
    source: Option<MotifCatalogSource>,
    offset: usize,
    limit: usize,
) -> MotifCatalogPageDto {
    let clamped_limit = limit.clamp(1, 500);
    let q_lower = query.map(str::trim).map_or_else(String::new, |s| {
        s.trim_start_matches('@').to_ascii_lowercase()
    });

    let include_curated = matches!(source, None | Some(MotifCatalogSource::Curated))
        && category != Some(MotifCategory::PrositeOfficial);
    let include_prosite = matches!(source, None | Some(MotifCatalogSource::Prosite))
        && matches!(category, None | Some(MotifCategory::PrositeOfficial));

    let mut matched: Vec<ResolvedNamedMotif> = Vec::new();

    if include_curated {
        for entry in &CURATED_MOTIFS {
            if let Some(cat) = category
                && entry.category != cat
            {
                continue;
            }
            if !q_lower.is_empty()
                && !contains_ascii_case_insensitive(entry.id, &q_lower)
                && !contains_ascii_case_insensitive(entry.name, &q_lower)
                && !contains_ascii_case_insensitive(entry.pattern, &q_lower)
                && !contains_ascii_case_insensitive(entry.description, &q_lower)
                && !entry
                    .prosite_accession
                    .is_some_and(|ac| contains_ascii_case_insensitive(ac, &q_lower))
            {
                continue;
            }
            matched.push(ResolvedNamedMotif {
                handle_id: entry.id,
                secondary_id: entry.prosite_accession,
                name: entry.name,
                pattern: entry.pattern,
                category: entry.category,
                source: MotifCatalogSource::Curated,
                description: entry.description,
            });
        }
    }

    if include_prosite {
        for entry in &PROSITE_MOTIFS {
            if !q_lower.is_empty()
                && !contains_ascii_case_insensitive(entry.accession, &q_lower)
                && !contains_ascii_case_insensitive(entry.id, &q_lower)
                && !contains_ascii_case_insensitive(entry.name, &q_lower)
                && !contains_ascii_case_insensitive(entry.pattern, &q_lower)
            {
                continue;
            }
            matched.push(ResolvedNamedMotif {
                handle_id: entry.accession,
                secondary_id: Some(entry.id),
                name: entry.name,
                pattern: entry.pattern,
                category: MotifCategory::PrositeOfficial,
                source: MotifCatalogSource::Prosite,
                description: entry.name,
            });
        }
    }

    let total_matches = matched.len();
    let motifs = matched
        .into_iter()
        .skip(offset)
        .take(clamped_limit)
        .map(ResolvedNamedMotif::to_dto)
        .collect();

    MotifCatalogPageDto {
        total_matches,
        total_curated: CURATED_MOTIFS.len(),
        total_prosite: PROSITE_MOTIFS.len(),
        offset,
        limit: clamped_limit,
        motifs,
    }
}

/// Maximum number of 1-based [`Span1`] intervals retained per matched motif in [`MatchedCatalogMotifDto`].
pub const MAX_SPANS_PER_MATCHED_MOTIF: usize = 32;

/// Serializable DTO for a single catalog motif matched on a query protein sequence (`INV-MOTIF-SCAN-LAZYLOCK`),
/// parameterized by coordinate space `S` (`Construct` by default, or `MemberSeq` on sequence lookups).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct MatchedCatalogMotifDto<S = Construct> {
    pub handle: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_id: Option<String>,
    pub name: String,
    pub pattern: String,
    pub category: MotifCategory,
    pub category_label: String,
    pub source: MotifCatalogSource,
    pub description: String,
    #[serde(default)]
    pub is_3di: bool,
    #[serde(default)]
    pub high_frequency: bool,
    #[serde(default)]
    pub spans: Vec<Span1<S>>,
}

pub(super) struct CompiledCatalogMotif {
    pub(super) meta: ResolvedNamedMotif,
    pub(super) compiled: PrositePattern,
    high_frequency: bool,
}

/// Curated motif handles classified as high-frequency / unspecific (matching `ScanProsite` `SKIP_FREQUENT`).
/// Every ID in this table MUST exist in [`CURATED_MOTIFS`].
pub const FREQUENT_CURATED_HANDLES: &[&str] = &[
    "n_glycosylation",
    "deamidation_ng",
    "isomerization_dg",
    "cdk_consensus",
    "pka_consensus",
    "sumoylation_psikxe",
    "sh3_pxxp",
    "degron_destruction_box",
    "degron_ken_box",
];

/// High-specificity eukaryotic-only trafficking handles gated to `Eukaryota` on default
/// `lookup_accession` / `WithMotifs` scans (`INV-G4-SLIM-TAXON-GATE`: suppressed on `Bacteria`,
/// `Archaea`, and `Viruses`; retained on `Eukaryota` and `Unknown` taxonomy). Strictly disjoint
/// from [`LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS`]. Every ID MUST exist in [`CURATED_MOTIFS`].
pub const EUKARYOTIC_TRAFFICKING_SLIM_HANDLES: &[&str] = &[
    "kdel",
    "er_dilysine_kkxx",
    "peroxisome_pts1",
    "peroxisome_pts2",
    "prenylation_caax",
    "myristoylation_n_gly",
];

/// Short, low-information, or disorder-dependent `SLiM` handles suppressed in unprompted
/// `lookup_accession` / `WithMotifs` lists (`INV-G4-SLIM-TAXON-GATE`; ELM / `ScanProsite`
/// `SKIP_FREQUENT` sequence-information gating) while remaining 100% active in explicit
/// `WHERE motif = '@...'` DSL queries and 3D-corroborated construct audits
/// (`FREQUENT_CURATED_HANDLES` intentionally unchanged). Strictly disjoint from
/// [`EUKARYOTIC_TRAFFICKING_SLIM_HANDLES`].
pub const LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS: &[&str] = &[
    "serine_hydrolase_gxsxg",
    "his_metal_hx3h",
    "tyr_sorting_yxxphi",
    "nes_crm1",
    "retinoblastoma_lxcxe",
    "nls_monopartite",
    "pdz_class1_cterm",
    "degron_py_nedd4",
];

/// Closed 1-byte taxonomic domain scope for lookup motif gating (`Option<MotifTaxonScope>` is 1 byte;
/// `INV-G4-SLIM-TAXON-GATE`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MotifTaxonScope {
    /// Confirmed `Eukaryota` (NCBI superkingdom `2759`).
    Eukaryota = 1,
    /// Confirmed non-eukaryotic superkingdom (`Bacteria` `2`, `Archaea` `2157`, `Viruses` `10239`).
    NonEukaryota = 2,
    /// Unannotated or unresolved taxonomy (fail-open: retains eukaryotic `SLiMs`).
    #[default]
    Unknown = 3,
}

const _: () = assert!(core::mem::size_of::<Option<MotifTaxonScope>>() == 1);

/// Returns `true` iff `handle_id` is a eukaryotic trafficking `SLiM` gated to `Eukaryota` in lookup.
#[inline]
#[must_use]
pub fn is_eukaryotic_trafficking_slim(handle_id: &str) -> bool {
    EUKARYOTIC_TRAFFICKING_SLIM_HANDLES
        .iter()
        .any(|h| h.eq_ignore_ascii_case(handle_id))
}

/// Returns `true` iff `handle_id` is a degenerate low-specificity motif suppressed in default lookup.
#[inline]
#[must_use]
pub fn is_lookup_suppressed_degenerate_motif(handle_id: &str) -> bool {
    LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS
        .iter()
        .any(|h| h.eq_ignore_ascii_case(handle_id))
}

/// Applies `INV-G4-SLIM-TAXON-GATE` to default `lookup_accession` / `WithMotifs` results:
/// 1. Suppresses eukaryotic trafficking `SLiMs` when `scope == MotifTaxonScope::NonEukaryota`
///    (retaining them on `Eukaryota` and `Unknown`).
/// 2. Suppresses degenerate low-specificity `@serine_hydrolase_gxsxg` from default lookup lists
///    while leaving explicit `WHERE motif = '@...'` DSL queries and `pvault-audit` untouched.
pub fn filter_lookup_motifs_for_taxon<S>(
    motifs: &mut Vec<MatchedCatalogMotifDto<S>>,
    scope: MotifTaxonScope,
) {
    motifs.retain(|m| {
        if is_lookup_suppressed_degenerate_motif(&m.id) {
            return false;
        }
        if scope == MotifTaxonScope::NonEukaryota && is_eukaryotic_trafficking_slim(&m.id) {
            return false;
        }
        true
    });
}

/// Classifies short, unspecific PTM or low-information motifs (matching `ScanProsite` `SKIP_FREQUENT`).
#[must_use]
pub fn is_high_frequency_catalog_motif(
    handle_id: &str,
    secondary_id: Option<&str>,
    category: MotifCategory,
    compiled: &PrositePattern,
) -> bool {
    const FREQUENT_PROSITE_ACCESSIONS: &[&str] = &[
        "PS00001", // ASN_GLYCOSYLATION
        "PS00004", // CAMP_PHOSPHO_SITE
        "PS00005", // PKC_PHOSPHO_SITE
        "PS00006", // CK2_PHOSPHO_SITE
        "PS00007", // TYR_PHOSPHO_SITE_1
        "PS00008", // MYRISTYL
        "PS00009", // AMIDATION
        "PS00013", // PROKAR_LIPOPROTEIN
        "PS00016", // RGD
        "PS00017", // ATP_GTP_A (short P-loop when unanchored is kept non-frequent in curated, check below)
    ];

    if category.is_3di() {
        return false;
    }
    if FREQUENT_CURATED_HANDLES
        .iter()
        .any(|h| h.eq_ignore_ascii_case(handle_id))
    {
        return true;
    }
    if handle_id != "walker_a"
        && (FREQUENT_PROSITE_ACCESSIONS
            .iter()
            .any(|ac| ac.eq_ignore_ascii_case(handle_id))
            || secondary_id.is_some_and(|sec| {
                FREQUENT_PROSITE_ACCESSIONS
                    .iter()
                    .any(|ac| ac.eq_ignore_ascii_case(sec))
            }))
    {
        return true;
    }
    if matches!(category, MotifCategory::ConstructLiability) && compiled.min_len() <= 4 {
        return true;
    }
    matches!(category, MotifCategory::PrositeOfficial)
        && !compiled.anchors().is_anchored()
        && compiled.min_len() <= 4
}

pub(super) static COMPILED_CATALOG_MOTIFS: LazyLock<Vec<CompiledCatalogMotif>> =
    LazyLock::new(|| {
        let mut list = Vec::with_capacity(CURATED_MOTIFS.len() + PROSITE_MOTIFS.len());
        for entry in &CURATED_MOTIFS {
            let meta = ResolvedNamedMotif {
                handle_id: entry.id,
                secondary_id: entry.prosite_accession,
                name: entry.name,
                pattern: entry.pattern,
                category: entry.category,
                source: MotifCatalogSource::Curated,
                description: entry.description,
            };
            let compiled_res = if entry.category.is_3di() {
                PrositePattern::compile_3di(entry.pattern)
            } else {
                PrositePattern::compile(entry.pattern)
            };
            if let Ok(compiled) = compiled_res {
                let high_frequency = is_high_frequency_catalog_motif(
                    meta.handle_id,
                    meta.secondary_id,
                    meta.category,
                    &compiled,
                );
                list.push(CompiledCatalogMotif {
                    meta,
                    compiled,
                    high_frequency,
                });
            }
        }

        for entry in &PROSITE_MOTIFS {
            // Skip official PROSITE entries already represented verbatim by a curated alias with the same accession
            if CURATED_MOTIFS.iter().any(|c| {
                c.prosite_override_policy() == PrositeOverridePolicy::VerbatimOfficial
                    && c.prosite_accession == Some(entry.accession)
            }) {
                continue;
            }
            let meta = ResolvedNamedMotif {
                handle_id: entry.accession,
                secondary_id: Some(entry.id),
                name: entry.name,
                pattern: entry.pattern,
                category: MotifCategory::PrositeOfficial,
                source: MotifCatalogSource::Prosite,
                description: entry.name,
            };
            if let Ok(compiled) = PrositePattern::compile(entry.pattern) {
                let high_frequency = is_high_frequency_catalog_motif(
                    meta.handle_id,
                    meta.secondary_id,
                    meta.category,
                    &compiled,
                );
                list.push(CompiledCatalogMotif {
                    meta,
                    compiled,
                    high_frequency,
                });
            }
        }
        list
    });

/// Stack-allocated L1-resident (`3,332 B`, `0` heap allocations) single-pass residue presence and
/// gapped residue-pair signature over `delta in 0..=31` (`INV-MOTIF-CATALOG-PAIR-SIG-5`).
#[derive(Copy, Clone)]
struct RigidPairConstraint {
    lead_mask32: u32,
    trail_mask32: u32,
    delta: u8,            // 1..=31; 0 = sentinel (empty slot)
    lead_single_code: u8, // 0..26 when lead_mask32 has popcnt == 1, else u8::MAX
}

impl RigidPairConstraint {
    const EMPTY: Self = Self {
        lead_mask32: 0,
        trail_mask32: 0,
        delta: 0,
        lead_single_code: u8::MAX,
    };

    #[inline]
    fn from_masks(lead_mask32: u32, trail_mask32: u32, delta: u8) -> Self {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "lead_mask32 only uses bits 0..26 so trailing_zeros fits in u8"
        )]
        let lead_single_code = if lead_mask32.is_power_of_two() {
            lead_mask32.trailing_zeros() as u8
        } else {
            u8::MAX
        };
        Self {
            lead_mask32,
            trail_mask32,
            delta,
            lead_single_code,
        }
    }
}

struct SequencePairSignature {
    present_mask32: u32,
    gapped_pairs: [[u32; Residue::COUNT]; 32],
}

impl SequencePairSignature {
    #[inline]
    fn from_residues(residues: &[Residue]) -> Self {
        let mut present_mask32 = 0u32;
        let mut gapped_pairs = [[0u32; Residue::COUNT]; 32];
        let n = residues.len();
        for (i, &r) in residues.iter().enumerate() {
            let lead = r.as_usize();
            present_mask32 |= 1u32 << lead;
            let max_d = 31.min(n - 1 - i);
            for d in 1..=max_d {
                gapped_pairs[d][lead] |= 1u32 << residues[i + d].as_u8();
            }
        }
        Self {
            present_mask32,
            gapped_pairs,
        }
    }

    #[inline]
    fn matches_rigid_pair(&self, pair: RigidPairConstraint) -> bool {
        let d = usize::from(pair.delta);
        if d == 0 {
            return true;
        }
        let trail_mask = pair.trail_mask32;
        if usize::from(pair.lead_single_code) < Residue::COUNT {
            return (self.gapped_pairs[d][usize::from(pair.lead_single_code)] & trail_mask) != 0;
        }
        let mut lm = pair.lead_mask32 & self.present_mask32;
        while lm != 0 {
            let r = lm.trailing_zeros() as usize;
            lm &= lm - 1;
            if (self.gapped_pairs[d][r] & trail_mask) != 0 {
                return true;
            }
        }
        false
    }
}

const MAX_BRANCH_PAIR_CONSTRAINTS: usize = 8;

#[derive(Copy, Clone)]
struct BranchPairGate {
    required_single_mask32: u32,
    pair0: RigidPairConstraint,
    pair1: RigidPairConstraint,
    extra_start: u16,
    extra_len: u8,
}

impl BranchPairGate {
    #[inline]
    fn matches(self, sig: &SequencePairSignature, extra_pairs: &[RigidPairConstraint]) -> bool {
        if (sig.present_mask32 & self.required_single_mask32) != self.required_single_mask32 {
            return false;
        }
        if !sig.matches_rigid_pair(self.pair0) || !sig.matches_rigid_pair(self.pair1) {
            return false;
        }
        if self.extra_len > 0 {
            let start = usize::from(self.extra_start);
            let end = start + usize::from(self.extra_len);
            for &p in &extra_pairs[start..end] {
                if !sig.matches_rigid_pair(p) {
                    return false;
                }
            }
        }
        true
    }
}

fn select_diverse_rigid_pairs(
    candidates: &[(u16, u8, u8, usize, usize, u32, u32)],
) -> ([RigidPairConstraint; MAX_BRANCH_PAIR_CONSTRAINTS], usize) {
    let mut selected = [RigidPairConstraint::EMPTY; MAX_BRANCH_PAIR_CONSTRAINTS];
    let mut used_cand = vec![false; candidates.len()];
    let mut covered_pos = 0u64;
    let mut count = 0usize;

    for (idx, &(_, _, delta, i, j, mi, mj)) in candidates.iter().enumerate() {
        if count >= MAX_BRANCH_PAIR_CONSTRAINTS {
            break;
        }
        let pos_bits = (1u64 << i) | (1u64 << j);
        if (covered_pos & pos_bits) != pos_bits {
            selected[count] = RigidPairConstraint::from_masks(mi, mj, delta);
            count += 1;
            used_cand[idx] = true;
            covered_pos |= pos_bits;
        }
    }
    for (idx, &(_, _, delta, _, _, mi, mj)) in candidates.iter().enumerate() {
        if count >= MAX_BRANCH_PAIR_CONSTRAINTS {
            break;
        }
        if !used_cand[idx] {
            selected[count] = RigidPairConstraint::from_masks(mi, mj, delta);
            count += 1;
        }
    }
    (selected, count)
}

/// Extracts provably sound (`0` false-negative) mandatory single-AA presence bits and up to
/// `MAX_BRANCH_PAIR_CONSTRAINTS` (`8`) tightest rigid fixed-distance pairs (`delta in 1..=31`)
/// directly from a compiled [`ShiftOrAutomaton`].
fn extract_branch_pair_gate(
    fwd: &ShiftOrAutomaton,
    extra_pairs: &mut Vec<RigidPairConstraint>,
) -> Option<BranchPairGate> {
    let len = fwd.len.min(64);
    if len == 0 {
        return None;
    }
    let mut pos_mask32 = [0u32; 64];
    let valid_bits = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    for (aa, &char_mask) in fwd.char_masks.iter().enumerate().take(Residue::COUNT) {
        let mut bits = (!char_mask) & valid_bits;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            pos_mask32[p] |= 1u32 << aa;
        }
    }
    // Every leading prefix bit strictly below the highest `start_entry_mask` bit is optional,
    // and every bit in `opt_skips.all_optional_bits()` is optional. All remaining bits are strictly
    // mandatory, and any contiguous run of non-optional bits has exact fixed pairwise distances.
    let highest_start_bit = if fwd.start_entry_mask == 0 {
        0
    } else {
        fwd.start_entry_mask.ilog2()
    };
    let prefix_opt = if highest_start_bit == 0 {
        0u64
    } else {
        (1u64 << highest_start_bit) - 1
    };
    let opt_all = prefix_opt | fwd.opt_skips.all_optional_bits();

    let mut required_single_mask32 = 0u32;
    let mut candidates: Vec<(u16, u8, u8, usize, usize, u32, u32)> = Vec::new();
    let mut p = 0usize;
    while p < len {
        if ((opt_all >> p) & 1) != 0 {
            p += 1;
            continue;
        }
        let run_start = p;
        while p < len && ((opt_all >> p) & 1) == 0 {
            if pos_mask32[p].is_power_of_two() {
                required_single_mask32 |= pos_mask32[p];
            }
            p += 1;
        }
        let run_end = p;
        for i in run_start..run_end {
            let mi = pos_mask32[i];
            let ci = mi.count_ones();
            if ci == 0 || ci > 12 {
                continue;
            }
            for (j, &mj) in pos_mask32
                .iter()
                .enumerate()
                .take(run_end.min(i + 32))
                .skip(i + 1)
            {
                let cj = mj.count_ones();
                if cj == 0 || cj > 12 {
                    continue;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ci, cj <= 12 so ci * cj <= 144 fits in u16; j - i <= 31 fits in u8"
                )]
                let (score, delta) = ((ci * cj) as u16, (j - i) as u8);
                candidates.push((score, u8::from(ci > 1), delta, i, j, mi, mj));
            }
        }
    }

    if candidates.is_empty() {
        return None;
    }
    candidates.sort_unstable_by_key(|&(score, non_single, delta, i, j, _, _)| {
        (score, non_single, delta, i, j)
    });
    let (selected, count) = select_diverse_rigid_pairs(&candidates);
    let extra_start = u16::try_from(extra_pairs.len()).ok()?;
    let extra_len = if count > 2 {
        extra_pairs.extend_from_slice(&selected[2..count]);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "count <= MAX_BRANCH_PAIR_CONSTRAINTS (8), so count - 2 <= 6 fits in u8"
        )]
        {
            (count - 2) as u8
        }
    } else {
        0
    };

    Some(BranchPairGate {
        required_single_mask32,
        pair0: selected[0],
        pair1: selected[1],
        extra_start,
        extra_len,
    })
}

#[inline]
fn branch_passes_terminal_gate(
    branch: &PrositeBranch,
    residues: &[Residue],
    termini: SequenceTermini,
) -> bool {
    if !branch.anchors.is_satisfied_by(termini) || residues.len() < branch.fwd.min_len {
        return false;
    }
    match branch.anchors {
        TerminalAnchorSpec::Unanchored => true,
        TerminalAnchorSpec::NTerminal => {
            (branch.first_entry_mask32 & (1u32 << residues[0].as_u8())) != 0
        }
        TerminalAnchorSpec::CTerminal => {
            (branch.rev_first_entry_mask32 & (1u32 << residues[residues.len() - 1].as_u8())) != 0
        }
        TerminalAnchorSpec::BothTermini => {
            residues.len() <= branch.fwd.len
                && (branch.first_entry_mask32 & (1u32 << residues[0].as_u8())) != 0
                && (branch.rev_first_entry_mask32 & (1u32 << residues[residues.len() - 1].as_u8()))
                    != 0
        }
    }
}

#[derive(Copy, Clone)]
struct SingleBranchPairEntry {
    motif_idx: u16,
    min_len: u16,
    high_frequency: bool,
    gate: BranchPairGate,
}

struct MultiBranchPairEntry {
    motif_idx: u16,
    min_len: u16,
    high_frequency: bool,
    branch_gates: Vec<BranchPairGate>,
    has_anchored_branch: bool,
}

struct CatalogShiftOrBatch {
    multi: MultiBranchShiftOr,
    motif_indices: [u16; MAX_PACKED_SHIFT_OR_BRANCHES],
    high_frequency: bool,
}

fn pack_catalog_shift_or_batches(
    branches: &[(u16, &ShiftOrAutomaton)],
    high_frequency: bool,
    out_batches: &mut Vec<CatalogShiftOrBatch>,
    out_fallback: &mut Vec<u16>,
) {
    let mut cur_autos: Vec<&ShiftOrAutomaton> = Vec::with_capacity(MAX_PACKED_SHIFT_OR_BRANCHES);
    let mut cur_ids = [0u16; MAX_PACKED_SHIFT_OR_BRANCHES];
    let mut cur_bits = 0usize;

    let flush = |cur_autos: &mut Vec<&ShiftOrAutomaton>,
                 cur_ids: &[u16; MAX_PACKED_SHIFT_OR_BRANCHES],
                 out_batches: &mut Vec<CatalogShiftOrBatch>,
                 out_fallback: &mut Vec<u16>| {
        if cur_autos.len() >= 2
            && let Some(multi) = MultiBranchShiftOr::try_from_automata(cur_autos)
        {
            out_batches.push(CatalogShiftOrBatch {
                multi,
                motif_indices: *cur_ids,
                high_frequency,
            });
        } else {
            for &id in &cur_ids[..cur_autos.len()] {
                out_fallback.push(id);
            }
        }
        cur_autos.clear();
    };

    for &(motif_idx, auto) in branches {
        let needed = if cur_autos.is_empty() {
            auto.len
        } else {
            auto.len + 1
        };
        if cur_autos.len() == MAX_PACKED_SHIFT_OR_BRANCHES || cur_bits + needed > 64 {
            flush(&mut cur_autos, &cur_ids, out_batches, out_fallback);
            cur_bits = 0;
        }
        if auto.len > 64 {
            out_fallback.push(motif_idx);
            continue;
        }
        let slot = cur_autos.len();
        cur_ids[slot] = motif_idx;
        cur_autos.push(auto);
        cur_bits += if slot == 0 { auto.len } else { auto.len + 1 };
    }
    if !cur_autos.is_empty() {
        flush(&mut cur_autos, &cur_ids, out_batches, out_fallback);
    }
}

/// 3-bucket process-wide catalog pre-dispatch index (`INV-MOTIF-CATALOG-PAIR-SIG-5`).
///
/// 1. `anchored_only`: purely terminal-anchored motifs gated by `SequenceTermini` + end residue.
/// 2. `single_branch_pair_gated` & `multi_branch_pair_gated`: contiguous 36-byte L2-resident
///    multi-pair gates (`BranchPairGate` + CSR `extra_pairs`, up to 8 diverse rigid fixed-distance
///    pairs + mandatory single-AA `required_single_mask32`) filtering motifs before AVX2 Teddy
///    `find_all_spans`.
/// 3. `anchorless_batches`: remaining motifs without rigid fixed-distance pairs, packed into
///    64-bit `MultiBranchShiftOr` words.
struct CatalogMotifPreIndex {
    anchored_only: Vec<u16>,
    single_branch_pair_gated: Vec<SingleBranchPairEntry>,
    multi_branch_pair_gated: Vec<MultiBranchPairEntry>,
    extra_pairs: Vec<RigidPairConstraint>,
    anchorless_batches: Vec<CatalogShiftOrBatch>,
    anchorless_fallback: Vec<u16>,
    anchorless_mixed_anchored: Vec<u16>,
    motifs_3di: Vec<u16>,
}

impl CatalogMotifPreIndex {
    fn build(items: &[CompiledCatalogMotif]) -> Self {
        let mut anchored_only = Vec::new();
        let mut single_branch_pair_gated = Vec::new();
        let mut multi_branch_pair_gated = Vec::new();
        let mut extra_pairs = Vec::new();
        let mut anchorless_normal: Vec<(u16, &ShiftOrAutomaton)> = Vec::new();
        let mut anchorless_freq: Vec<(u16, &ShiftOrAutomaton)> = Vec::new();
        let mut anchorless_fallback = Vec::new();
        let mut anchorless_mixed_anchored = Vec::new();
        let mut motifs_3di = Vec::new();

        for (raw_idx, item) in items.iter().enumerate() {
            let Ok(idx) = u16::try_from(raw_idx) else {
                break;
            };
            if item.meta.category.is_3di() {
                motifs_3di.push(idx);
                continue;
            }
            let branches = item.compiled.branches();
            if branches.iter().all(|b| b.anchors.is_anchored()) {
                anchored_only.push(idx);
                continue;
            }

            let saved_extra_len = extra_pairs.len();
            let mut branch_gates = Vec::new();
            let mut all_unanchored_gated = true;
            let mut has_anchored_branch = false;
            for b in branches {
                if b.anchors.is_anchored() {
                    has_anchored_branch = true;
                } else if let Some(gate) = extract_branch_pair_gate(&b.fwd, &mut extra_pairs) {
                    branch_gates.push(gate);
                } else {
                    all_unanchored_gated = false;
                    break;
                }
            }

            if all_unanchored_gated && !branch_gates.is_empty() {
                let min_len = item.compiled.composition_bounds().min_len;
                if branches.len() == 1 && !has_anchored_branch {
                    single_branch_pair_gated.push(SingleBranchPairEntry {
                        motif_idx: idx,
                        min_len,
                        high_frequency: item.high_frequency,
                        gate: branch_gates[0],
                    });
                } else {
                    multi_branch_pair_gated.push(MultiBranchPairEntry {
                        motif_idx: idx,
                        min_len,
                        high_frequency: item.high_frequency,
                        branch_gates,
                        has_anchored_branch,
                    });
                }
                continue;
            }
            extra_pairs.truncate(saved_extra_len);

            if has_anchored_branch {
                anchorless_mixed_anchored.push(idx);
            }
            for b in branches {
                if !b.anchors.is_anchored() {
                    if item.high_frequency {
                        anchorless_freq.push((idx, &b.fwd));
                    } else {
                        anchorless_normal.push((idx, &b.fwd));
                    }
                }
            }
        }

        let mut anchorless_batches = Vec::new();
        pack_catalog_shift_or_batches(
            &anchorless_normal,
            false,
            &mut anchorless_batches,
            &mut anchorless_fallback,
        );
        pack_catalog_shift_or_batches(
            &anchorless_freq,
            true,
            &mut anchorless_batches,
            &mut anchorless_fallback,
        );
        anchorless_fallback.sort_unstable();
        anchorless_fallback.dedup();

        Self {
            anchored_only,
            single_branch_pair_gated,
            multi_branch_pair_gated,
            extra_pairs,
            anchorless_batches,
            anchorless_fallback,
            anchorless_mixed_anchored,
            motifs_3di,
        }
    }
}

static CATALOG_PRE_INDEX: LazyLock<CatalogMotifPreIndex> =
    LazyLock::new(|| CatalogMotifPreIndex::build(&COMPILED_CATALOG_MOTIFS));

/// Biophysical exclusion (`INV-MYRISTOYL-SP-EXCLUSION-5`): N-myristoyltransferase (NMT) is
/// strictly cytosolic, so an N-terminal `<M-G-...` match (`@myristoylation_n_gly`, `1..=7`)
/// embedded inside a cleaved `Sec/SPI` signal peptide is biophysically impossible. Evaluated
/// lazily ONLY when `@myristoylation_n_gly` actually matches (`0` overhead on >99% of sequences).
#[inline]
fn is_myristoylation_suppressed_by_sp(slice: crate::types::PolypeptideSlice<'_>) -> bool {
    slice.termini().has_intact_n_term()
        && crate::biophysics::signal_peptide_cleavage_pos(slice).is_some()
}

#[inline]
fn push_matched_catalog_dto<S>(
    slice: crate::types::PolypeptideSlice<'_>,
    item: &CompiledCatalogMotif,
    raw_spans: Vec<super::MotifSpan>,
    is_3di: bool,
    hits: &mut Vec<MatchedCatalogMotifDto<S>>,
) {
    if raw_spans.is_empty() {
        return;
    }
    if !is_3di
        && item.meta.handle_id == "myristoylation_n_gly"
        && is_myristoylation_suppressed_by_sp(slice)
    {
        return;
    }
    let spans: Vec<Span1<S>> = raw_spans
        .into_iter()
        .take(MAX_SPANS_PER_MATCHED_MOTIF)
        .filter_map(|s| {
            Span1::try_new(
                Pos1::from_nonzero(s.start_pos),
                Pos1::from_nonzero(s.end_pos),
            )
        })
        .collect();
    if spans.is_empty() {
        return;
    }
    hits.push(MatchedCatalogMotifDto {
        handle: format!("@{}", item.meta.handle_id),
        id: item.meta.handle_id.to_owned(),
        secondary_id: item.meta.secondary_id.map(str::to_owned),
        name: item.meta.name.to_owned(),
        pattern: item.meta.pattern.to_owned(),
        category: item.meta.category,
        category_label: item.meta.category.label().to_owned(),
        source: item.meta.source,
        description: item.meta.description.to_owned(),
        is_3di,
        high_frequency: item.high_frequency,
        spans,
    });
}

#[inline]
fn sort_matched_catalog_hits<S>(hits: &mut [MatchedCatalogMotifDto<S>]) {
    hits.sort_by(|a, b| {
        a.high_frequency
            .cmp(&b.high_frequency)
            .then_with(|| (a.source as u8).cmp(&(b.source as u8)))
            .then_with(|| {
                let a_start = a.spans.first().map_or(u16::MAX, Span1::start_1based);
                let b_start = b.spans.first().map_or(u16::MAX, Span1::start_1based);
                a_start.cmp(&b_start)
            })
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// Scans a [`crate::types::PolypeptideSlice`] and optional Foldseek `State3Di` structural sequence
/// (`states_3di`) against the entire pre-compiled `1,394`-entry motif catalog (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`,
/// `INV-TERMINUS-QUERY-PRE-POLARITY-3`, `INV-MOTIF-CATALOG-PAIR-SIG-5`), suppressing N/C-terminal
/// anchored catalog motifs (`<...`, `...>`, `^...`, `...$`) when the corresponding biological
/// terminus is not intact in `slice.termini()`.
#[inline]
#[must_use]
pub fn scan_sequence_motifs(
    slice: crate::types::PolypeptideSlice<'_>,
    states_3di: Option<&[State3Di]>,
    include_frequent: bool,
) -> Vec<MatchedCatalogMotifDto<Construct>> {
    scan_sequence_motifs_in(slice, states_3di, include_frequent)
}

struct SequenceScanCtx<'a> {
    slice: crate::types::PolypeptideSlice<'a>,
    comp: AaComposition,
    mass_floor: u32,
    mass_ceil: u32,
    include_frequent: bool,
}

fn scan_catalog_buckets_1_and_2<S>(
    ctx: &SequenceScanCtx<'_>,
    items: &[CompiledCatalogMotif],
    pre: &CatalogMotifPreIndex,
    sig: &SequencePairSignature,
    hits: &mut Vec<MatchedCatalogMotifDto<S>>,
) {
    let residues = ctx.slice.residues();
    let termini = ctx.slice.termini();

    for &idx in &pre.anchored_only {
        let item = &items[usize::from(idx)];
        if (!ctx.include_frequent && item.high_frequency)
            || !item
                .compiled
                .composition_bounds()
                .is_satisfied_by_with_mass(&ctx.comp, ctx.mass_floor, ctx.mass_ceil)
        {
            continue;
        }
        if item
            .compiled
            .branches()
            .iter()
            .any(|b| branch_passes_terminal_gate(b, residues, termini))
        {
            push_matched_catalog_dto(
                ctx.slice,
                item,
                item.compiled.find_all_spans(ctx.slice),
                false,
                hits,
            );
        }
    }

    let seq_len = residues.len();
    for entry in &pre.single_branch_pair_gated {
        if (!ctx.include_frequent && entry.high_frequency)
            || seq_len < usize::from(entry.min_len)
            || !entry.gate.matches(sig, &pre.extra_pairs)
        {
            continue;
        }
        let item = &items[usize::from(entry.motif_idx)];
        if item
            .compiled
            .composition_bounds()
            .is_satisfied_by_with_mass(&ctx.comp, ctx.mass_floor, ctx.mass_ceil)
        {
            push_matched_catalog_dto(
                ctx.slice,
                item,
                item.compiled.find_all_spans(ctx.slice),
                false,
                hits,
            );
        }
    }

    for entry in &pre.multi_branch_pair_gated {
        if (!ctx.include_frequent && entry.high_frequency) || seq_len < usize::from(entry.min_len) {
            continue;
        }
        let any_unanchored = entry
            .branch_gates
            .iter()
            .any(|&gate| gate.matches(sig, &pre.extra_pairs));
        let item = &items[usize::from(entry.motif_idx)];
        let any_branch_cand = any_unanchored
            || (entry.has_anchored_branch
                && item.compiled.branches().iter().any(|b| {
                    b.anchors.is_anchored() && branch_passes_terminal_gate(b, residues, termini)
                }));
        if any_branch_cand
            && item
                .compiled
                .composition_bounds()
                .is_satisfied_by_with_mass(&ctx.comp, ctx.mass_floor, ctx.mass_ceil)
        {
            push_matched_catalog_dto(
                ctx.slice,
                item,
                item.compiled.find_all_spans(ctx.slice),
                false,
                hits,
            );
        }
    }
}

fn scan_catalog_bucket_3<S>(
    ctx: &SequenceScanCtx<'_>,
    items: &[CompiledCatalogMotif],
    pre: &CatalogMotifPreIndex,
    hits: &mut Vec<MatchedCatalogMotifDto<S>>,
) {
    let residues = ctx.slice.residues();
    let termini = ctx.slice.termini();
    let mut triggered = [0u64; 32]; // 2,048 bits on stack (>= 1,395 catalog entries)

    let mark = |triggered: &mut [u64; 32], idx: usize| {
        if let Some(word) = triggered.get_mut(idx >> 6) {
            *word |= 1u64 << (idx & 63);
        }
    };

    for batch in &pre.anchorless_batches {
        if !ctx.include_frequent && batch.high_frequency {
            continue;
        }
        let mut hit_mask = batch.multi.matched_branch_mask(residues);
        while hit_mask != 0 {
            let slot = hit_mask.trailing_zeros() as usize;
            hit_mask &= hit_mask - 1;
            mark(&mut triggered, usize::from(batch.motif_indices[slot]));
        }
    }
    for &idx in &pre.anchorless_fallback {
        let item = &items[usize::from(idx)];
        if (ctx.include_frequent || !item.high_frequency)
            && item
                .compiled
                .composition_bounds()
                .is_satisfied_by_with_mass(&ctx.comp, ctx.mass_floor, ctx.mass_ceil)
        {
            mark(&mut triggered, usize::from(idx));
        }
    }
    for &idx in &pre.anchorless_mixed_anchored {
        let item = &items[usize::from(idx)];
        if (ctx.include_frequent || !item.high_frequency)
            && item
                .compiled
                .composition_bounds()
                .is_satisfied_by_with_mass(&ctx.comp, ctx.mass_floor, ctx.mass_ceil)
            && item.compiled.branches().iter().any(|b| {
                b.anchors.is_anchored() && branch_passes_terminal_gate(b, residues, termini)
            })
        {
            mark(&mut triggered, usize::from(idx));
        }
    }

    for (word_idx, &word) in triggered.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let motif_idx = (word_idx << 6) | bit;
            if let Some(item) = items.get(motif_idx)
                && (ctx.include_frequent || !item.high_frequency)
                && item
                    .compiled
                    .composition_bounds()
                    .is_satisfied_by_with_mass(&ctx.comp, ctx.mass_floor, ctx.mass_ceil)
            {
                push_matched_catalog_dto(
                    ctx.slice,
                    item,
                    item.compiled.find_all_spans(ctx.slice),
                    false,
                    hits,
                );
            }
        }
    }
}

/// Frame-generic variant of [`scan_sequence_motifs`] emitting [`MatchedCatalogMotifDto<S>`].
#[must_use]
pub fn scan_sequence_motifs_in<S>(
    slice: crate::types::PolypeptideSlice<'_>,
    states_3di: Option<&[State3Di]>,
    include_frequent: bool,
) -> Vec<MatchedCatalogMotifDto<S>> {
    let residues = slice.residues();
    if residues.is_empty() && states_3di.is_none_or(<[State3Di]>::is_empty) {
        return Vec::new();
    }
    let items = &*COMPILED_CATALOG_MOTIFS;
    let pre = &*CATALOG_PRE_INDEX;
    let mut hits = Vec::new();

    if !residues.is_empty() {
        let comp = AaComposition::from_residues(residues);
        let (mass_floor, mass_ceil) = comp.residue_mass_tenths_bounds();
        let sig = SequencePairSignature::from_residues(residues);
        let ctx = SequenceScanCtx {
            slice,
            comp,
            mass_floor,
            mass_ceil,
            include_frequent,
        };
        scan_catalog_buckets_1_and_2(&ctx, items, pre, &sig, &mut hits);
        scan_catalog_bucket_3(&ctx, items, pre, &mut hits);
    }

    if let Some(s3d) = states_3di
        && !s3d.is_empty()
    {
        for &idx in &pre.motifs_3di {
            let item = &items[usize::from(idx)];
            if (!include_frequent && item.high_frequency) || s3d.len() < item.compiled.min_len() {
                continue;
            }
            push_matched_catalog_dto(
                slice,
                item,
                item.compiled.find_all_spans_3di(s3d),
                true,
                &mut hits,
            );
        }
    }

    sort_matched_catalog_hits(&mut hits);
    hits
}

#[cfg(test)]
pub(super) fn scan_sequence_motifs_unindexed_oracle(
    slice: crate::types::PolypeptideSlice<'_>,
    states_3di: Option<&[State3Di]>,
    include_frequent: bool,
) -> Vec<MatchedCatalogMotifDto<Construct>> {
    let residues = slice.residues();
    if residues.is_empty() && states_3di.is_none_or(<[State3Di]>::is_empty) {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for item in COMPILED_CATALOG_MOTIFS.iter() {
        if !include_frequent && item.high_frequency {
            continue;
        }
        let is_3di = item.meta.category.is_3di();
        let raw_spans = if is_3di {
            let Some(s3d) = states_3di else {
                continue;
            };
            if s3d.len() < item.compiled.min_len() {
                continue;
            }
            item.compiled.find_all_spans_3di(s3d)
        } else {
            if residues.len() < item.compiled.min_len() {
                continue;
            }
            item.compiled.find_all_spans(slice)
        };
        push_matched_catalog_dto(slice, item, raw_spans, is_3di, &mut hits);
    }
    sort_matched_catalog_hits(&mut hits);
    hits
}

/// Closed typed registry of curated construct-engineering liability and internal protease motifs,
/// decoupled from generic `ScanProsite` 4-mer frequency suppression.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuratedLiabilityMotifId {
    NLinkedGlycosylation = 1,
    IntegrinRgd = 2,
    FreeDithiolCx2c = 3,
    PolyHisRun = 4,
    PolyProStall = 5,
    PolyGlnAggregation = 6,
    HydrophobicPatch6 = 7,
    NTermPyroGln = 8,
    CTermLysClipping = 9,
    TevProtease = 10,
    Hrv3cPrescission = 11,
    ThrombinSite = 12,
    FactorXaSite = 13,
    EnterokinaseSite = 14,
    SortaseLpxtg = 15,
    Caspase3Devd = 16,
}

const _: () = assert!(core::mem::size_of::<Option<CuratedLiabilityMotifId>>() == 1);

impl CuratedLiabilityMotifId {
    pub const ALL: [Self; 16] = [
        Self::NLinkedGlycosylation,
        Self::IntegrinRgd,
        Self::FreeDithiolCx2c,
        Self::PolyHisRun,
        Self::PolyProStall,
        Self::PolyGlnAggregation,
        Self::HydrophobicPatch6,
        Self::NTermPyroGln,
        Self::CTermLysClipping,
        Self::TevProtease,
        Self::Hrv3cPrescission,
        Self::ThrombinSite,
        Self::FactorXaSite,
        Self::EnterokinaseSite,
        Self::SortaseLpxtg,
        Self::Caspase3Devd,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NLinkedGlycosylation => "n_glycosylation",
            Self::IntegrinRgd => "integrin_rgd",
            Self::FreeDithiolCx2c => "free_dithiol_cx2c",
            Self::PolyHisRun => "poly_his_run",
            Self::PolyProStall => "poly_pro_stall",
            Self::PolyGlnAggregation => "poly_gln_aggregation",
            Self::HydrophobicPatch6 => "hydrophobic_patch_6",
            Self::NTermPyroGln => "n_term_pyro_gln",
            Self::CTermLysClipping => "c_term_lys_clipping",
            Self::TevProtease => "tev_protease",
            Self::Hrv3cPrescission => "hrv3c_prescission",
            Self::ThrombinSite => "thrombin_site",
            Self::FactorXaSite => "factor_xa_site",
            Self::EnterokinaseSite => "enterokinase_site",
            Self::SortaseLpxtg => "sortase_lpxtg",
            Self::Caspase3Devd => "caspase3_devd",
        }
    }

    /// Returns `true` iff this liability applies strictly to secretory/extracellular compartments
    /// (suppressed in `Cytosolic` constructs lacking signal peptides or TM helices).
    #[inline]
    #[must_use]
    pub const fn is_secretory_compartment_only(self) -> bool {
        matches!(
            self,
            Self::NLinkedGlycosylation | Self::IntegrinRgd | Self::CTermLysClipping
        )
    }

    /// Returns `true` iff this liability motif reflects strictly eukaryotic ER/Golgi/ECM biology
    /// (OST N-glycosylation, mammalian carboxypeptidase B C-term Lys clipping, metazoan RGD
    /// integrin binding) and must be suppressed under prokaryotic *E. coli* expression (`INV-W7-9`).
    #[inline]
    #[must_use]
    pub const fn is_eukaryotic_host_only(self) -> bool {
        matches!(
            self,
            Self::NLinkedGlycosylation | Self::IntegrinRgd | Self::CTermLysClipping
        )
    }
}

/// Matched curated construct liability entry returned by [`scan_curated_construct_liability_motifs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CuratedLiabilityMotifHit {
    pub motif_id: CuratedLiabilityMotifId,
    pub name: &'static str,
    pub spans: Vec<ConstructSpan1>,
}

struct CompiledLiabilityMotif {
    motif_id: CuratedLiabilityMotifId,
    name: &'static str,
    compiled: PrositePattern,
}

static COMPILED_LIABILITY_MOTIFS: LazyLock<Vec<CompiledLiabilityMotif>> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(CuratedLiabilityMotifId::ALL.len());
    for motif_id in CuratedLiabilityMotifId::ALL {
        let Some(entry) = CURATED_MOTIFS.iter().find(|e| e.id == motif_id.as_str()) else {
            continue;
        };
        if let Ok(compiled) = PrositePattern::compile(entry.pattern) {
            out.push(CompiledLiabilityMotif {
                motif_id,
                name: entry.name,
                compiled,
            });
        }
    }
    out
});

struct LiabilityPreIndex {
    unanchored_batches: Vec<CatalogShiftOrBatch>,
    fallback_indices: Vec<u16>,
    anchored_indices: Vec<u16>,
}

static LIABILITY_PRE_INDEX: LazyLock<LiabilityPreIndex> = LazyLock::new(|| {
    let mut unanchored: Vec<(u16, &ShiftOrAutomaton)> = Vec::new();
    let mut fallback_indices = Vec::new();
    let mut anchored_indices = Vec::new();
    for (raw_idx, item) in COMPILED_LIABILITY_MOTIFS.iter().enumerate() {
        let Ok(idx) = u16::try_from(raw_idx) else {
            break;
        };
        let branches = item.compiled.branches();
        if branches.iter().any(|b| b.anchors.is_anchored()) {
            anchored_indices.push(idx);
        }
        for b in branches {
            if !b.anchors.is_anchored() {
                unanchored.push((idx, &b.fwd));
            }
        }
    }
    let mut unanchored_batches = Vec::new();
    pack_catalog_shift_or_batches(
        &unanchored,
        false,
        &mut unanchored_batches,
        &mut fallback_indices,
    );
    fallback_indices.sort_unstable();
    fallback_indices.dedup();
    LiabilityPreIndex {
        unanchored_batches,
        fallback_indices,
        anchored_indices,
    }
});

/// Scans `slice` against all closed [`CuratedLiabilityMotifId`] patterns without 4-mer frequency
/// suppression (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-MOTIF-CATALOG-PAIR-SIG-5`), gating
/// N/C-anchored physical end-group liabilities (`NTermPyroGln`, `CTermLysClipping`) on `slice.termini()`.
#[must_use]
pub fn scan_curated_construct_liability_motifs(
    slice: crate::types::PolypeptideSlice<'_>,
) -> Vec<CuratedLiabilityMotifHit> {
    let residues = slice.residues();
    if residues.is_empty() {
        return Vec::new();
    }
    let items = &*COMPILED_LIABILITY_MOTIFS;
    let pre = &*LIABILITY_PRE_INDEX;
    let termini = slice.termini();
    let comp = AaComposition::from_residues(residues);
    let (mass_floor, mass_ceil) = comp.residue_mass_tenths_bounds();
    let mut triggered_mask = 0u64;

    for batch in &pre.unanchored_batches {
        let mut hit_mask = batch.multi.matched_branch_mask(residues);
        while hit_mask != 0 {
            let slot = hit_mask.trailing_zeros() as usize;
            hit_mask &= hit_mask - 1;
            let idx = usize::from(batch.motif_indices[slot]);
            if idx < 64 {
                triggered_mask |= 1u64 << idx;
            }
        }
    }
    for &idx in &pre.fallback_indices {
        let u = usize::from(idx);
        if u < 64 {
            triggered_mask |= 1u64 << u;
        }
    }
    for &idx in &pre.anchored_indices {
        let u = usize::from(idx);
        let item = &items[u];
        if u < 64
            && item.compiled.branches().iter().any(|b| {
                b.anchors.is_anchored() && branch_passes_terminal_gate(b, residues, termini)
            })
        {
            triggered_mask |= 1u64 << u;
        }
    }

    let mut hits = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        if idx < 64 && ((triggered_mask >> idx) & 1) == 0 {
            continue;
        }
        if !item
            .compiled
            .composition_bounds()
            .is_satisfied_by_with_mass(&comp, mass_floor, mass_ceil)
        {
            continue;
        }
        let raw_spans = item.compiled.find_all_spans(slice);
        if raw_spans.is_empty() {
            continue;
        }
        let spans: Vec<ConstructSpan1> = raw_spans
            .into_iter()
            .take(MAX_SPANS_PER_MATCHED_MOTIF)
            .filter_map(|s| {
                Span1::try_new(
                    Pos1::from_nonzero(s.start_pos),
                    Pos1::from_nonzero(s.end_pos),
                )
            })
            .collect();
        if spans.is_empty() {
            continue;
        }
        hits.push(CuratedLiabilityMotifHit {
            motif_id: item.motif_id,
            name: item.name,
            spans,
        });
    }
    hits
}

#[cfg(test)]
pub(super) fn scan_curated_liability_unindexed_oracle(
    slice: crate::types::PolypeptideSlice<'_>,
) -> Vec<CuratedLiabilityMotifHit> {
    let residues = slice.residues();
    if residues.is_empty() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for item in COMPILED_LIABILITY_MOTIFS.iter() {
        if residues.len() < item.compiled.min_len() {
            continue;
        }
        let raw_spans = item.compiled.find_all_spans(slice);
        if raw_spans.is_empty() {
            continue;
        }
        let spans: Vec<ConstructSpan1> = raw_spans
            .into_iter()
            .take(MAX_SPANS_PER_MATCHED_MOTIF)
            .filter_map(|s| {
                Span1::try_new(
                    Pos1::from_nonzero(s.start_pos),
                    Pos1::from_nonzero(s.end_pos),
                )
            })
            .collect();
        if spans.is_empty() {
            continue;
        }
        hits.push(CuratedLiabilityMotifHit {
            motif_id: item.motif_id,
            name: item.name,
            spans,
        });
    }
    hits
}

/// Closed typed registry of high-specificity terminal trafficking, lipidation, and nuclear sorting
/// motifs tracked when auto-cropping excises N- or C-terminal tails.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExcisedFunctionalMotifId {
    MyristoylationNGly = 1,
    PrenylationCaax = 2,
    PeroxisomePts1 = 3,
    PeroxisomePts2 = 4,
    ErRetentionKdel = 5,
    ErDilysineKkxx = 6,
    NlsMonopartite = 7,
    BipartiteNls = 8,
    NesCrm1 = 9,
}

const _: () = assert!(core::mem::size_of::<Option<ExcisedFunctionalMotifId>>() == 1);

impl ExcisedFunctionalMotifId {
    pub const ALL: [Self; 9] = [
        Self::MyristoylationNGly,
        Self::PrenylationCaax,
        Self::PeroxisomePts1,
        Self::PeroxisomePts2,
        Self::ErRetentionKdel,
        Self::ErDilysineKkxx,
        Self::NlsMonopartite,
        Self::BipartiteNls,
        Self::NesCrm1,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MyristoylationNGly => "myristoylation_n_gly",
            Self::PrenylationCaax => "prenylation_caax",
            Self::PeroxisomePts1 => "peroxisomal_pts1",
            Self::PeroxisomePts2 => "peroxisomal_pts2",
            Self::ErRetentionKdel => "er_retention_kdel",
            Self::ErDilysineKkxx => "er_dilysine_kkxx",
            Self::NlsMonopartite => "nls_monopartite",
            Self::BipartiteNls => "bipartite_nls",
            Self::NesCrm1 => "nuclear_export_nes",
        }
    }

    /// Parses a wire `motif_id` string back into its canonical [`ExcisedFunctionalMotifId`].
    #[inline]
    #[must_use]
    pub fn from_id_str(motif_id: &str) -> Option<Self> {
        match motif_id {
            "myristoylation_n_gly" => Some(Self::MyristoylationNGly),
            "prenylation_caax" => Some(Self::PrenylationCaax),
            "peroxisomal_pts1" => Some(Self::PeroxisomePts1),
            "peroxisomal_pts2" => Some(Self::PeroxisomePts2),
            "er_retention_kdel" => Some(Self::ErRetentionKdel),
            "er_dilysine_kkxx" => Some(Self::ErDilysineKkxx),
            "nls_monopartite" => Some(Self::NlsMonopartite),
            "bipartite_nls" => Some(Self::BipartiteNls),
            "nuclear_export_nes" => Some(Self::NesCrm1),
            _ => None,
        }
    }

    /// Returns `true` iff this motif is a eukaryotic nuclear import/export signal (`NLS`/`CRM1 NES`)
    /// that is biologically absent in prokaryotes (`INV-CROP-PROKARYOTIC-NUCLEAR-MOTIF-1`).
    #[inline]
    #[must_use]
    pub const fn is_eukaryotic_nuclear(self) -> bool {
        matches!(
            self,
            Self::NlsMonopartite | Self::BipartiteNls | Self::NesCrm1
        )
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MyristoylationNGly => "N-Terminal Glycine Myristoylation",
            Self::PrenylationCaax => "C-Terminal CAAX Prenylation Box",
            Self::PeroxisomePts1 => "Peroxisomal Targeting Signal 1 (PTS1)",
            Self::PeroxisomePts2 => "Peroxisomal Targeting Signal 2 (PTS2)",
            Self::ErRetentionKdel => "ER Luminal Retention Signal (KDEL/HDEL)",
            Self::ErDilysineKkxx => "ER Membrane COPI Dilysine (KKxx$)",
            Self::NlsMonopartite => "Classical Monopartite Nuclear Localization (NLS)",
            Self::BipartiteNls => "Classical Bipartite Nuclear Localization (NLS)",
            Self::NesCrm1 => "CRM1 Leucine-Rich Nuclear Export (NES)",
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn pattern(self) -> &'static str {
        match self {
            Self::MyristoylationNGly => "<M-G-{EDRKHPFYW}-x(2)-[STAGCN]-{P}",
            Self::PrenylationCaax => "C-{DENQ}-[LIVM]-x>",
            Self::PeroxisomePts1 => "[SAPC]-[RKH]-[LMFI]$",
            Self::PeroxisomePts2 => "<x(0,26)-[RK]-[LVI]-x(5)-[HQ]-[LAF]",
            Self::ErRetentionKdel => "[KRHQSA]-[DENQ]-E-L>",
            Self::ErDilysineKkxx => "K-K-x(2)$|K-x-K-x(2)$",
            Self::NlsMonopartite => "K-[KR]-x-[KR]",
            Self::BipartiteNls => "[KR]{2}-x(10,12)-[KR]{3,5}",
            Self::NesCrm1 => "[LIVFM]-x(2,3)-[LIVFM]-x(2,3)-[LIVFM]-x-[LIVFM]",
        }
    }
}

/// Matched terminal signaling motif excised by `crop_span`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExcisedFunctionalMotifHit {
    pub motif_id: ExcisedFunctionalMotifId,
    pub name: &'static str,
    pub span: ConstructSpan1,
}

struct CompiledFunctionalMotif {
    motif_id: ExcisedFunctionalMotifId,
    compiled: PrositePattern,
}

static COMPILED_FUNCTIONAL_MOTIFS: LazyLock<Vec<CompiledFunctionalMotif>> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(ExcisedFunctionalMotifId::ALL.len());
    for motif_id in ExcisedFunctionalMotifId::ALL {
        if let Ok(compiled) = PrositePattern::compile(motif_id.pattern()) {
            out.push(CompiledFunctionalMotif { motif_id, compiled });
        }
    }
    out
});

/// Scans `slice` for high-specificity terminal functional signaling motifs overlapping the N- or
/// C-terminal overhangs excised when cropping to `crop_span`
/// (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
#[must_use]
pub fn scan_excised_terminal_functional_motifs(
    slice: crate::types::PolypeptideSlice<'_>,
    crop_span: ConstructSpan1,
) -> Vec<ExcisedFunctionalMotifHit> {
    let residues = slice.residues();
    let Ok(len_u16) = u16::try_from(residues.len()) else {
        return Vec::new();
    };
    let crop_start_1based = crop_span.start_1based();
    let crop_end_1based = crop_span.end_1based();
    if len_u16 == 0 || (crop_start_1based == 1 && crop_end_1based >= len_u16) {
        return Vec::new();
    }
    let comp = AaComposition::from_residues(residues);
    let mut out = Vec::new();
    for item in COMPILED_FUNCTIONAL_MOTIFS.iter() {
        if residues.len() < item.compiled.min_len()
            || !item.compiled.composition_bounds().is_satisfied_by(&comp)
        {
            continue;
        }
        for raw_span in item.compiled.find_all_spans(slice) {
            let Some(span) = Span1::try_new(
                Pos1::from_nonzero(raw_span.start_pos),
                Pos1::from_nonzero(raw_span.end_pos),
            ) else {
                continue;
            };
            let excised_n = crop_start_1based > 1 && span.start_1based() < crop_start_1based;
            let excised_c = crop_end_1based < len_u16 && span.end_1based() > crop_end_1based;
            if excised_n || excised_c {
                out.push(ExcisedFunctionalMotifHit {
                    motif_id: item.motif_id,
                    name: item.motif_id.label(),
                    span,
                });
            }
        }
    }
    out.sort_by_key(|h| (h.span, h.motif_id as u8));
    out
}

/// Marks 0-based active-site and metal-coordinating positions on a wild-type reference/centroid sequence
/// (`mask.len() >= residues.len()`) matched by tightly constrained tokens (`popcnt <= 2`) of curated
/// [`MotifCategory::Catalytic`] and [`MotifCategory::CofactorMetal`] signatures (`INV-WAVE4-CLADE-LOG-ODDS-TOLERANCE-3`).
pub fn mark_catalytic_and_cofactor_conserved_residues(residues: &[Residue], mask: &mut [bool]) {
    if residues.is_empty() || mask.len() < residues.len() {
        return;
    }
    let comp = AaComposition::from_residues(residues);
    for item in COMPILED_CATALOG_MOTIFS.iter().take(CURATED_MOTIFS.len()) {
        if !matches!(
            item.meta.category,
            MotifCategory::Catalytic | MotifCategory::CofactorMetal
        ) || item.meta.handle_id == "his_metal_hx3h"
        {
            continue;
        }
        if residues.len() < item.compiled.min_len()
            || !item.compiled.composition_bounds().is_satisfied_by(&comp)
        {
            continue;
        }
        for span in item.compiled.find_all_distinct_spans(residues) {
            item.compiled.mark_constrained_match_positions(
                residues,
                span.start_pos.get(),
                span.end_pos.get(),
                2,
                mask,
            );
        }
    }
}

#[cfg(test)]
mod lane_g_lookup_slim_tests {
    use super::*;
    use crate::types::{Member, PolypeptideSlice, Residue};

    #[test]
    fn lane_g_lookup_slim_taxon_gate_and_gxsxg_isolation() {
        // 0. Disjointness invariant: EUKARYOTIC_TRAFFICKING_SLIM_HANDLES ∩ LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS == ∅.
        for h in EUKARYOTIC_TRAFFICKING_SLIM_HANDLES {
            assert!(
                !LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS.contains(h),
                "handle '{h}' must not appear in both EUKARYOTIC_TRAFFICKING_SLIM_HANDLES and LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS"
            );
        }

        // 1. FREQUENT_CURATED_HANDLES must NOT include serine_hydrolase_gxsxg so pvault-audit INV-B3 stays intact.
        assert!(
            !FREQUENT_CURATED_HANDLES.contains(&"serine_hydrolase_gxsxg"),
            "serine_hydrolase_gxsxg must stay outside FREQUENT_CURATED_HANDLES"
        );
        // Explicit PROSITE compilation for WHERE motif = '@serine_hydrolase_gxsxg' and '@his_metal_hx3h' remains functional.
        let pat = PrositePattern::compile("@serine_hydrolase_gxsxg").expect("compile gxsxg");
        let pat_hx3h = PrositePattern::compile("@his_metal_hx3h").expect("compile hx3h");
        // Probe matches: myristoylation_n_gly (N-term MGAAAS), nls_monopartite (KKKR),
        // serine_hydrolase_gxsxg (GVSGG), his_metal_hx3h (HAAAH), nes_crm1 (LVMLVMLVML),
        // tyr_sorting_yxxphi (YAAL), retinoblastoma_lxcxe (LFCAE), degron_py_nedd4 (PPAY),
        // and kdel (C-term KDEL).
        let seq: Vec<Residue> = "MGAAASKKKRAAAGVSGGAHAAAHLVMLVMLVMLAAAAYAALALFCAEAPPAYAKDEL"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let slice = PolypeptideSlice::full_length(&seq);
        assert!(pat.is_match(slice));
        assert!(pat_hx3h.is_match(slice));

        let raw = scan_sequence_motifs_in::<Member>(slice, None, true);
        for req in [
            "myristoylation_n_gly",
            "kdel",
            "nls_monopartite",
            "nes_crm1",
            "tyr_sorting_yxxphi",
            "retinoblastoma_lxcxe",
            "degron_py_nedd4",
            "his_metal_hx3h",
            "serine_hydrolase_gxsxg",
        ] {
            assert!(
                raw.iter().any(|m| m.id == req),
                "synthetic probe must match '{req}' prior to lookup filtering"
            );
        }

        // 2. NonEukaryota suppresses eukaryotic trafficking SLiMs AND all degenerate/IDR-dependent motifs.
        let mut non_euk = raw.clone();
        filter_lookup_motifs_for_taxon(&mut non_euk, MotifTaxonScope::NonEukaryota);
        for suppressed in [
            "myristoylation_n_gly",
            "kdel",
            "nls_monopartite",
            "nes_crm1",
            "tyr_sorting_yxxphi",
            "retinoblastoma_lxcxe",
            "degron_py_nedd4",
            "his_metal_hx3h",
            "serine_hydrolase_gxsxg",
        ] {
            assert!(
                !non_euk.iter().any(|m| m.id == suppressed),
                "NonEukaryota lookup must suppress '{suppressed}'"
            );
        }

        // 3. Eukaryota and Unknown retain high-specificity eukaryotic trafficking motifs (`kdel`,
        //    `myristoylation_n_gly`) while suppressing all degenerate/IDR-dependent motifs (`B3`+`B4`).
        for scope in [MotifTaxonScope::Eukaryota, MotifTaxonScope::Unknown] {
            let mut kept = raw.clone();
            filter_lookup_motifs_for_taxon(&mut kept, scope);
            for retained in ["kdel", "myristoylation_n_gly"] {
                assert!(
                    kept.iter().any(|m| m.id == retained),
                    "{scope:?} lookup must retain high-specificity eukaryotic motif '{retained}'"
                );
            }
            for deg in LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS {
                assert!(
                    !kept.iter().any(|m| m.id == *deg),
                    "{scope:?} default lookup must suppress degenerate/IDR motif '{deg}'"
                );
            }
        }
    }
}
